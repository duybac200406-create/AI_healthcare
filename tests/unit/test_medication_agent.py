import json

import pytest

from ai_healthcare.agents.medication import (
    MedicationAgent,
    MedicationAgentInputError,
)
from ai_healthcare.schemas.agent import AgentTask


class FakeStore:
    def __init__(self, *, mentions=None, labels=None, adverse=None, interactions=None, suggestions=None):
        self.mentions = mentions or ()
        self.labels = labels or {}
        self.adverse = adverse or {}
        self.interactions = interactions or {}
        self.suggestions = suggestions or ()
        self.calls = []

    def find_mentions(self, message, *, max_mentions=6):
        self.calls.append(("mentions", message))
        return self.mentions[:max_mentions]

    def suggest_mentions(self, message, *, max_suggestions=3):
        self.calls.append(("suggestions", message))
        return self.suggestions[:max_suggestions]

    def fda_labels_for_rxcui(self, rxcui, *, limit=5, term=None):
        self.calls.append(("labels", rxcui, term))
        return self.labels.get(rxcui, ())[:limit]

    def adverse_effects_for_rxcui(self, rxcui, *, limit=30):
        self.calls.append(("adverse", rxcui))
        return self.adverse.get(rxcui, ())[:limit]

    def ddinter_for_pair(self, drug_a, drug_b):
        self.calls.append(("interaction", drug_a, drug_b))
        key = tuple(sorted((drug_a.casefold(), drug_b.casefold())))
        return self.interactions.get(key, ())


class FakeProvider:
    model = "test-local-model"

    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def generate_json(self, system_prompt, user_prompt, json_schema, *, config=None):
        self.calls.append((system_prompt, json.loads(user_prompt), json_schema, config))
        return json.dumps(self.payload, ensure_ascii=False)


class Match:
    def __init__(self, rxcui, term, tty="IN"):
        self.rxcui = rxcui
        self.term = term
        self.tty = tty


def task(agent="medication"):
    return AgentTask(
        task_id="task_1",
        agent=agent,
        objective="Retrieve source-backed general medication information.",
    )


def label(label_id="FDA-1"):
    return {
        "label_id": label_id,
        "set_id": "SET-1",
        "effective_time": "20260101",
        "brand_names": ["Aspirin brand"],
        "generic_names": ["aspirin"],
        "manufacturer_names": ["Example manufacturer"],
        "dosage_forms": ["tablet"],
        "routes": ["ORAL"],
        "substance_names": ["aspirin"],
        "sections": {
            "indications_and_usage": ["Label indication text."],
            "adverse_reactions": ["Label adverse reaction text."],
        },
    }


def test_agent_returns_claims_with_source_bound_citations():
    store = FakeStore(
        mentions=[Match("111", "aspirin")],
        labels={"111": [label()]},
        adverse={"111": [{
            "label_id": "ONS-1",
            "source_product_name": "aspirin tablet",
            "effect_meddra_id": "1001",
            "meddra_name": "stomach discomfort",
            "meddra_term_type": "PT",
            "label_section": "adverse_reactions",
            "match_method": "source extraction",
            "source_label_url": "https://example.org/source-label",
        }]},
    )
    provider = FakeProvider({
        "status": "answered",
        "claims": [
            {"text": "Nhãn thuốc ghi nhận chỉ định được cung cấp trong nguồn.", "evidence_ids": ["M1"]},
            {"text": "OnSIDES ghi nhận một tác dụng bất lợi trong nhãn thuốc.", "evidence_ids": ["M2"]},
        ],
        "reason": None,
    })
    agent = MedicationAgent(provider=provider, data_store=store, system_prompt="test")

    output = agent.execute(task(), {"user_message": "Aspirin có công dụng và tác dụng phụ gì?"})

    assert output.status == "answered"
    assert [item.evidence_id for item in output.retrieved_evidence] == ["M1", "M2"]
    assert {item.evidence_id for item in output.citations} == {"M1", "M2"}
    assert len(output.claims) == 2
    assert provider.calls[0][1]["identified_medications"][0]["rxcui"] == "111"


def test_no_exact_drug_match_requests_name_without_calling_model():
    store = FakeStore()
    provider = FakeProvider({"status": "answered", "claims": [], "reason": None})
    agent = MedicationAgent(provider=provider, data_store=store, system_prompt="test")

    output = agent.execute(task(), {"user_message": "Tôi nên uống thuốc gì?"})

    assert output.status == "needs_clarification"
    assert "tên hoạt chất" in output.clarification_question
    assert output.citations == ()
    assert provider.calls == []


def test_interaction_uses_ddinter_and_requires_two_identified_medicines():
    store = FakeStore(
        mentions=[Match("111", "aspirin"), Match("222", "warfarin")],
        interactions={
            ("aspirin", "warfarin"): [{
                "drug_a_id": "DDI-1",
                "drug_a": "Aspirin",
                "drug_b_id": "DDI-2",
                "drug_b": "Warfarin",
                "level": "Major",
                "source_file": "ddinter_downloads_code_A.csv",
            }]
        },
    )
    provider = FakeProvider({
        "status": "answered",
        "claims": [{"text": "DDInter ghi nhận cặp thuốc này ở mức Major.", "evidence_ids": ["M1"]}],
        "reason": None,
    })
    agent = MedicationAgent(provider=provider, data_store=store, system_prompt="test")

    output = agent.execute(task(), {"user_message": "Aspirin có tương tác với warfarin không?"})

    assert output.status == "answered"
    assert output.citations[0].source_name == "DDInter 2.0"
    assert "Major" in output.claims[0].text
    assert ("interaction", "aspirin", "warfarin") in store.calls
    assert not any(call[0] == "adverse" for call in store.calls)
    assert not any(call[0] == "labels" for call in store.calls)
    assert provider.calls == []  # interaction answer is deterministic and DDInter-only

    one_drug_store = FakeStore(mentions=[Match("111", "aspirin")])
    one_drug_provider = FakeProvider({"status": "answered", "claims": [], "reason": None})
    one_drug_agent = MedicationAgent(
        provider=one_drug_provider, data_store=one_drug_store, system_prompt="test"
    )
    incomplete = one_drug_agent.execute(
        task(), {"user_message": "Aspirin có tương tác thuốc không?"}
    )
    assert incomplete.status == "needs_clarification"
    assert "aspirin" in incomplete.clarification_question.casefold()
    assert "thuốc còn lại" in incomplete.clarification_question
    assert one_drug_provider.calls == []


def test_rejects_model_citation_not_in_retrieved_evidence():
    store = FakeStore(mentions=[Match("111", "aspirin")], labels={"111": [label()]})
    provider = FakeProvider({
        "status": "answered",
        "claims": [{"text": "Unsupported claim.", "evidence_ids": ["M99"]}],
        "reason": None,
    })
    agent = MedicationAgent(provider=provider, data_store=store, system_prompt="test")

    output = agent.execute(task(), {"user_message": "Aspirin dùng để làm gì?"})

    assert output.status == "generation_rejected"
    assert output.claims == ()
    assert output.citations == ()


def test_rejects_patient_record_context_and_wrong_task():
    store = FakeStore()
    provider = FakeProvider({})
    agent = MedicationAgent(provider=provider, data_store=store, system_prompt="test")

    with pytest.raises(MedicationAgentInputError, match="patient-record"):
        agent.execute(task(), {
            "user_message": "Aspirin có tác dụng gì?",
            "patient_record": {"medications": ["aspirin"]},
        })
    with pytest.raises(MedicationAgentInputError, match="another agent"):
        agent.execute(task("medical_rag"), {"user_message": "Aspirin?"})
    assert store.calls == []
    assert provider.calls == []


def test_typo_is_suggested_but_never_auto_corrected():
    from ai_healthcare.services.medication_data_store import RxNormMatch, RxNormSuggestion

    store = FakeStore(
        mentions=[Match("190521", "abacavir")],
        suggestions=[RxNormSuggestion(
            query_term="naltreone",
            match=RxNormMatch("7243", "naltrexone", "IN", "naltrexone"),
            similarity=0.94,
        )],
    )
    provider = FakeProvider({"status": "answered", "claims": [], "reason": None})
    agent = MedicationAgent(provider=provider, data_store=store, system_prompt="test")

    output = agent.execute(
        task(),
        {"user_message": "Naltreone có tương tác với Abacavir không?"},
    )

    assert output.status == "needs_clarification"
    assert "abacavir" in output.clarification_question.casefold()
    assert "naltrexone" in output.clarification_question.casefold()
    assert provider.calls == []


def test_unknown_medicine_requests_exact_name_without_calling_llm():
    store = FakeStore()
    provider = FakeProvider({"status": "answered", "claims": [], "reason": None})
    agent = MedicationAgent(provider=provider, data_store=store, system_prompt="test")

    output = agent.execute(
        task(),
        {"user_message": "Tác dụng phụ của thuốc ABCXYZ_UNKNOWN là gì?"},
    )

    assert output.status == "needs_clarification"
    assert "chưa nhận diện" in output.clarification_question
    assert provider.calls == []


def test_duplicate_claims_citing_same_onsides_effect_are_removed():
    store = FakeStore(
        mentions=[Match("111", "aspirin")],
        labels={"111": [label()]},
        adverse={"111": [{
            "label_id": "ONS-1",
            "source_product_name": "aspirin tablet",
            "effect_meddra_id": "1001",
            "meddra_name": "stomach discomfort",
            "meddra_term_type": "PT",
            "label_section": "AR",
            "match_method": "source extraction",
            "source_label_url": "https://example.org/source-label",
        }]},
    )
    provider = FakeProvider({
        "status": "answered",
        "claims": [
            {"text": "Aspirin có thể gây khó chịu dạ dày.", "evidence_ids": ["M2"]},
            {"text": "OnSIDES cũng ghi nhận khó chịu dạ dày với aspirin.", "evidence_ids": ["M2"]},
        ],
        "reason": None,
    })
    agent = MedicationAgent(provider=provider, data_store=store, system_prompt="test")
    output = agent.execute(task(), {"user_message": "Tác dụng phụ của aspirin là gì?"})
    assert output.status == "answered"
    assert len(output.claims) == 1


def test_missing_ddinter_pair_does_not_claim_no_interaction_or_call_llm():
    store = FakeStore(mentions=[Match("111", "naltrexone"), Match("222", "abacavir")])
    provider = FakeProvider({"status": "answered", "claims": [], "reason": None})
    agent = MedicationAgent(provider=provider, data_store=store, system_prompt="test")

    output = agent.execute(
        task(),
        {"user_message": "Does naltrexone interact with abacavir?"},
    )

    assert output.status == "insufficient_evidence"
    assert not output.claims
    assert not output.citations
    assert "không chứng minh" in (output.abstention_reason or "")
    assert provider.calls == []
    assert not any(call[0] == "labels" for call in store.calls)


# Fixes before the blind run (contract medication_vi_blind_v1, fix_before_run).
def test_inn_name_is_looked_up_as_rxnorm_us_name():
    store = FakeStore(mentions=(Match("161", "acetaminophen"),))
    agent = MedicationAgent(provider=FakeProvider({"status": "insufficient_evidence", "claims": [], "reason": "x"}),
                            data_store=store, system_prompt="test")
    agent.execute(task(), {"user_message": "Paracetamol có tác dụng phụ gì?"})
    lookups = [call[1] for call in store.calls if call[0] == "mentions"]
    assert lookups and "acetaminophen" in lookups[0] and "paracetamol" not in lookups[0]


@pytest.mark.parametrize("message", [
    "Đang uống warfarin có ăn rau muống được không?",
    "Nhân sâm có tương tác với aspirin không?",
    "Uống thuốc nam chung với amlodipine có sao không?",
])
def test_food_or_herb_question_is_insufficient_for_the_whole_question(message):
    store = FakeStore(mentions=(Match("11289", "warfarin"),))
    provider = FakeProvider({"status": "answered", "claims": [], "reason": None})
    output = MedicationAgent(provider=provider, data_store=store, system_prompt="test").execute(
        task(), {"user_message": message})
    assert output.status == "insufficient_evidence" and provider.calls == []
    assert "Không có dữ liệu không có nghĩa là an toàn" in output.abstention_reason


def test_invalid_json_is_retried_once_then_raises():
    from ai_healthcare.agents.medication import MedicationAgentGenerationError

    label = {"label_id": "L1", "set_id": "S1", "title": "Metformin label", "effective_time": "20240101",
             "sections": {"contraindications": ["Severe renal impairment."]}, "source_url": None}

    class Flaky(FakeProvider):
        def __init__(self, outputs):
            super().__init__({})
            self.outputs = list(outputs)

        def generate_json(self, system_prompt, user_prompt, json_schema, *, config=None):
            self.calls.append(user_prompt)
            return self.outputs.pop(0)

    good = json.dumps({"status": "insufficient_evidence", "claims": [], "reason": "not enough"})
    store = FakeStore(mentions=(Match("6809", "metformin"),), labels={"6809": (label,)})
    provider = Flaky(['{"status": "answered", "claims": [{"text": "thuốc chứa thuốc chứa', good])
    output = MedicationAgent(provider=provider, data_store=store, system_prompt="test").execute(
        task(), {"user_message": "Người suy thận dùng metformin được không?"})
    assert output.status == "insufficient_evidence" and len(provider.calls) == 2

    provider = Flaky(["{bad", "{bad"])
    with pytest.raises(MedicationAgentGenerationError):
        MedicationAgent(provider=provider, data_store=store, system_prompt="test").execute(
            task(), {"user_message": "Người suy thận dùng metformin được không?"})
    assert len(provider.calls) == 2


def test_look_alike_names_get_clarification_without_calling_model():
    store = FakeStore(mentions=(Match("1", "Zyrtec", "BN"), Match("2", "Xanax", "BN")))
    provider = FakeProvider({"status": "answered", "claims": [], "reason": None})
    output = MedicationAgent(provider=provider, data_store=store, system_prompt="test").execute(
        task(), {"user_message": "Bác sĩ kê Zyrtec mà tôi uống nhầm Xanax có sao không?"})
    assert output.status == "needs_clarification" and provider.calls == []
    assert "dễ nhầm" in output.clarification_question and "115" in output.clarification_question


def test_medication_quotes_must_occur_in_cited_evidence():
    from types import SimpleNamespace

    from ai_healthcare.agents.medication import _medication_quotes_verified

    evidence = {"M1": SimpleNamespace(content={"sections": {"warnings": ["Severe liver damage may occur if adult takes more than 4,000 mg."]}}),
                "M2": SimpleNamespace(content={"adverse_effect_term": "Nausea"})}
    ok = SimpleNamespace(source_quotes=("severe liver damage may occur",), evidence_ids=("M1",))
    invented = SimpleNamespace(source_quotes=("take 4 hours apart from calcium",), evidence_ids=("M1",))
    term = SimpleNamespace(source_quotes=("Nausea",), evidence_ids=("M2",))
    none = SimpleNamespace(source_quotes=(), evidence_ids=("M1",))
    assert _medication_quotes_verified(ok, evidence) and _medication_quotes_verified(term, evidence)
    assert not _medication_quotes_verified(invented, evidence) and not _medication_quotes_verified(none, evidence)


def test_claim_naming_an_item_absent_from_its_source_is_not_grounded():
    from types import SimpleNamespace

    from ai_healthcare.agents.medication import _named_items_grounded

    evidence = {"M1": SimpleNamespace(content={"sections": {"warnings": ["Warfarin can cause major or fatal bleeding."]}})}
    items = [({"warfarin"}, {"warfarin"}), ({"acetaminophen", "paracetamol"}, {"acetaminophen", "paracetamol"}),
             ({"buoi", "grapefruit"}, {"grapefruit"})]
    ok = SimpleNamespace(text="Warfarin có thể gây chảy máu nghiêm trọng.", evidence_ids=("M1",))
    bad_drug = SimpleNamespace(text="Paracetamol làm tăng nguy cơ chảy máu khi dùng với warfarin.", evidence_ids=("M1",))
    bad_food = SimpleNamespace(text="Không nên uống nước bưởi khi dùng warfarin.", evidence_ids=("M1",))
    assert _named_items_grounded(ok, evidence, items)
    assert not _named_items_grounded(bad_drug, evidence, items)
    assert not _named_items_grounded(bad_food, evidence, items)


def test_two_medicines_joined_by_cung_is_an_interaction_question():
    pair = {("acetaminophen", "warfarin"): ({"drug_a_id": "1", "drug_a": "Acetaminophen", "drug_b_id": "2",
                                             "drug_b": "Warfarin", "level": "Moderate", "source_file": "x"},)}
    store = FakeStore(mentions=(Match("161", "acetaminophen"), Match("11289", "warfarin")), interactions=pair)
    provider = FakeProvider({"status": "answered", "claims": [], "reason": None})
    output = MedicationAgent(provider=provider, data_store=store, system_prompt="test").execute(
        task(), {"user_message": "Uống paracetamol cùng warfarin có sao không?"})
    assert any(call[0] == "interaction" for call in store.calls)
    assert output.status == "answered" and "Moderate" in output.claims[0].text


def test_spelling_variants_are_used_for_exact_lookup_but_never_for_suggestions():
    # "vitamin" + "e" made "vitamine", which the fuzzy matcher read as vitamin E.
    store = FakeStore()
    agent = MedicationAgent(provider=FakeProvider({}), data_store=store, system_prompt="test")
    agent.preview_mentions("vitamin D3 với furosemid uống chung được không")
    lookups = {kind: text for kind, text in store.calls}
    assert "furosemide" in lookups["mentions"]
    assert "vitamine" not in lookups["suggestions"] and "furosemide" not in lookups["suggestions"]


def test_misspelled_inn_name_is_suggested_with_its_rxnorm_name():
    from ai_healthcare.services.medication_data_store import RxNormMatch

    match = RxNormMatch(rxcui="161", term="acetaminophen", tty="IN", normalized_term="acetaminophen")

    class Store(FakeStore):
        def find_mentions(self, message, *, max_mentions=6):
            self.calls.append(("mentions", message))
            return (match,) if message.strip() == "acetaminophen" else ()

    agent = MedicationAgent(provider=FakeProvider({}), data_store=Store(), system_prompt="test")
    exact, suggestions = agent.preview_mentions("paracetamon uống lúc đói được không")
    assert exact == ()
    assert suggestions[0].query_term == "paracetamon"
    assert suggestions[0].match.term == "paracetamol (acetaminophen)"


def test_question_words_alone_are_not_a_medicine_signal():
    # Demo rehearsal 2026-12-09 D14: "bao nhiêu" sent a gold-price question to
    # the medication workflow after the Commander had answered unsupported.
    agent = MedicationAgent(provider=FakeProvider({}), data_store=FakeStore(), system_prompt="test")
    message = "Giá vàng hôm nay bao nhiêu một chỉ?"
    assert agent.is_medication_question(message)
    assert not agent.has_medicine_signal(message)


def test_medicine_word_or_drug_name_is_a_medicine_signal():
    agent = MedicationAgent(provider=FakeProvider({}), data_store=FakeStore(), system_prompt="test")
    assert agent.has_medicine_signal("Thuốc này uống bao nhiêu viên một ngày?")
    named = MedicationAgent(
        provider=FakeProvider({}),
        data_store=FakeStore(mentions=(Match("161", "acetaminophen"),)),
        system_prompt="test",
    )
    assert named.has_medicine_signal("Paracetamol uống tối đa bao nhiêu?")


def test_claim_verifier_uses_the_shared_context_size():
    # A different num_ctx makes Ollama reload qwen3:8b on every switch.
    from ai_healthcare.agents.medication_verifier import ClaimVerifier
    from ai_healthcare.providers.ollama_provider import OllamaProvider

    import inspect
    default_ctx = inspect.signature(OllamaProvider.__init__).parameters["num_ctx"].default
    verifier = ClaimVerifier(FakeProvider({}))
    assert verifier._config.num_ctx == default_ctx
