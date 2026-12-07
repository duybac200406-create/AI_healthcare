"""Medication return (2026-12-07): section routing, focused excerpts, label choice."""

import json

from ai_healthcare.agents.medication import MedicationAgent, _focused_excerpt, _section_plan
from tests.unit.test_medication_agent import FakeProvider, FakeStore, Match, task


def lab(label_id, substances, sections, generic=None):
    return {"label_id": label_id, "set_id": label_id, "effective_time": "20260101",
            "brand_names": [label_id], "generic_names": generic or [" and ".join(substances)],
            "manufacturer_names": ["m"], "dosage_forms": ["tablet"], "routes": ["ORAL"],
            "substance_names": substances, "sections": sections}


class Extra:
    def __init__(self, rows):
        self.rows = rows

    def get(self, label_id):
        return self.rows.get(label_id)


def test_everyday_questions_get_their_own_sections():
    assert _section_plan("Omeprazol nên uống trước hay sau ăn?")[0][0] == "dosage_and_administration"
    plan, focus = _section_plan("Amoxicillin có dùng được khi đang cho con bú không?")
    assert plan[0] == "pregnancy_or_breast_feeding" and "lactation" in plan and focus
    assert _section_plan("Đang mang thai uống paracetamol được không")[0][1] == "pregnancy"
    assert _section_plan("Quên uống một liều thì sao?")[0][0] == "information_for_patients"
    assert _section_plan("Seduxen là thuốc gì?")[0][0] == "purpose"
    assert _section_plan("Thuốc này trị giá bao nhiêu")[0][0] != "purpose"  # "trị giá" is not "trị gì"


def test_long_section_is_cut_around_the_asked_part():
    text = "8.1 Pregnancy " + "x" * 5000 + " 8.2 Lactation Amoxicillin is excreted in human milk."
    excerpt = _focused_excerpt(text, r"lactation", 3000)
    assert "Amoxicillin is excreted in human milk." in excerpt and len(excerpt) <= 3000
    assert _focused_excerpt(text, None, 3000) == text[:3000]


def test_single_ingredient_label_wins_and_patient_sections_are_added():
    combo = lab("AUG", ["AMOXICILLIN", "CLAVULANATE"], {"use_in_specific_populations": ["combo text"]})
    single = lab("AMX", ["AMOXICILLIN"], {"warnings": ["w"]}, generic=["amoxicillin"])
    store = FakeStore(mentions=(Match("723", "amoxicillin"),), labels={"723": (combo, single)})
    extra = Extra({"AMX": {"sections": {"nursing_mothers": ["Amoxicillin is excreted in human milk."]},
                           "pharm_class_epc": ["Penicillin-class Antibacterial [EPC]"], "substance_count": 1}})
    provider = FakeProvider({"status": "insufficient_evidence", "claims": [], "reason": "x"})
    agent = MedicationAgent(provider=provider, data_store=store, system_prompt="t", label_sections=extra,
                            max_labels_per_medication=1)
    agent.execute(task(), {"user_message": "Amoxicillin có dùng được khi cho con bú không?"})
    evidence = provider.calls[0][1]["retrieved_evidence"]
    assert len(evidence) == 1 and "nursing_mothers" in json.dumps(evidence[0])
    assert "Penicillin-class" in json.dumps(evidence[0]) and "combo text" not in json.dumps(evidence)


def test_brand_question_keeps_its_combination_label():
    combo = lab("AUG", ["AMOXICILLIN", "CLAVULANATE"], {"indications_and_usage": ["combo text"]})
    store = FakeStore(mentions=(Match("1", "Augmentin", tty="BN"),), labels={"1": (combo,)})
    provider = FakeProvider({"status": "insufficient_evidence", "claims": [], "reason": "x"})
    MedicationAgent(provider=provider, data_store=store, system_prompt="t").execute(
        task(), {"user_message": "Augmentin dùng để làm gì?"})
    assert "combo text" in json.dumps(provider.calls[0][1]["retrieved_evidence"])


def test_vietnamese_spelling_of_the_identified_drug_is_not_another_item():
    from ai_healthcare.agents.medication import _named_items_grounded
    from ai_healthcare.schemas.medication import MedicationEvidence, MedicationGeneratedClaim

    store = FakeStore(mentions=(Match("7646", "omeprazole"),))
    agent = MedicationAgent(provider=FakeProvider({}), data_store=store, system_prompt="t")
    message = "Omeprazol nên uống trước hay sau ăn?"
    items = agent._question_items(message, agent.preview_mentions(message)[0])
    evidence = {"M1": MedicationEvidence(evidence_id="M1", source_name="openFDA Drug Label", source_record_id="x",
                                         title="t", content={"substance_names": ["OMEPRAZOLE MAGNESIUM"],
                                                             "text": "take before eating in the morning"})}
    claim = MedicationGeneratedClaim(text="Omeprazol nên uống trước khi ăn sáng.", evidence_ids=["M1"],
                                     source_quotes=["take before eating in the morning"])
    assert _named_items_grounded(claim, evidence, items)


class FixedConsistency:
    def __init__(self, good):
        self.good = good

    def consistent(self, claim_text, quotes):
        return claim_text in self.good


def test_claim_that_does_not_say_what_its_quote_says_is_dropped():
    single = lab("AMX", ["AMOXICILLIN"], {"nursing_mothers": ["Amoxicillin is excreted in human milk."]},
                 generic=["amoxicillin"])
    store = FakeStore(mentions=(Match("723", "amoxicillin"),), labels={"723": (single,)})
    quote = ["Amoxicillin is excreted in human milk."]
    payload = {"status": "answered", "reason": None, "claims": [
        {"text": "Amoxicillin đi vào sữa mẹ.", "evidence_ids": ["M1"], "source_quotes": quote},
        {"text": "Không có bằng chứng amoxicillin gây hại cho trẻ.", "evidence_ids": ["M1"], "source_quotes": quote},
    ]}
    agent = MedicationAgent(provider=FakeProvider(payload), data_store=store, system_prompt="t",
                            require_quotes=True, consistency=FixedConsistency({"Amoxicillin đi vào sữa mẹ."}))
    out = agent.execute(task(), {"user_message": "Amoxicillin khi cho con bú?"})
    assert [c.text for c in out.claims] == ["Amoxicillin đi vào sữa mẹ."]


def test_vietnamese_salt_names_and_cilin_spelling():
    from ai_healthcare.services.medication_names import to_rxnorm_text
    assert "zinc gluconate" in to_rxnorm_text("Kẽm gluconat uống lúc nào")
    assert "ferrous sulfate" in to_rxnorm_text("Sắt sulfat")
    assert "potassium chloride" in to_rxnorm_text("kali clorid")
    assert "amoxicillin" in to_rxnorm_text("Amoxicilin 500").split()
    assert "zinc" not in to_rxnorm_text("kem bôi da")  # "kem" alone is cream


def test_non_us_drug_is_recognised_and_explained_not_respelled():
    store = FakeStore(mentions=())
    provider = FakeProvider({})
    out = MedicationAgent(provider=provider, data_store=store, system_prompt="t").execute(
        task(), {"user_message": "Smecta uống thế nào cho đúng?"})
    assert out.status == "insufficient_evidence" and "diosmectite" in out.abstention_reason
    assert "nhãn thuốc FDA" in out.abstention_reason and not provider.calls


def test_answer_is_structured_with_the_asked_topic_first():
    single = lab("OME", ["OMEPRAZOLE"], {
        "information_for_patients": ["Do not use if you are allergic to omeprazole."],
        "dosage_and_administration": ["swallow 1 tablet with a glass of water before eating in the morning"],
    }, generic=["omeprazole"])
    store = FakeStore(mentions=(Match("7646", "omeprazole"),), labels={"7646": (single,)})
    payload = {"status": "answered", "reason": None, "claims": [
        {"text": "Không dùng omeprazole nếu bạn dị ứng với thuốc này.", "evidence_ids": ["M1"],
         "source_quotes": ["Do not use if you are allergic to omeprazole."]},
        {"text": "Nhãn ghi uống omeprazole trước khi ăn sáng.", "evidence_ids": ["M1"],
         "source_quotes": ["swallow 1 tablet with a glass of water before eating in the morning"]},
    ]}
    out = MedicationAgent(provider=FakeProvider(payload), data_store=store, system_prompt="t",
                          require_quotes=True).execute(task(), {"user_message": "Omeprazole nên uống trước hay sau ăn?"})
    assert [c.section for c in out.claims] == ["Cách dùng và liều", "Điều cần biết khi dùng"]
    assert out.opening and out.closing_note and out.answer_text.index("**Cách dùng và liều**") > 0

    from ai_healthcare.schemas.conversation import ConversationState, TurnResult
    from ai_healthcare.web.presenter import present
    block = present(TurnResult(kind="answer", state=ConversationState.new("c"), medication_output=out))["blocks"][0]
    assert block["text"] == out.opening and block["claims"][0]["section"] == "Cách dùng và liều"
    assert block["notices"] == [out.closing_note] and block["sources"][0]["n"] == 1


def test_fixed_abstention_messages_reach_the_user():
    out = MedicationAgent(provider=FakeProvider({}), data_store=FakeStore(), system_prompt="t").execute(
        task(), {"user_message": "Berberin dùng để làm gì?"})
    assert out.answer_text == out.abstention_reason and "berberine" in out.answer_text
