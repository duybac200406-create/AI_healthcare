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


def test_two_part_question_routes_both_parts():
    plan, _ = _section_plan("Seduxen là thuốc gì, uống có gây nghiện không?")
    assert {"purpose", "drug_abuse_and_dependence"} <= set(plan[:4])


def test_onsides_provenance_is_compacted_and_prompt_is_bounded():
    from ai_healthcare.agents.medication import MAX_PROMPT_CHARS, _first_items
    assert _first_items("a, b, c, d, e") == "a, b, c (+2 more)"
    names = ", ".join(f"PRODUCT {i}" for i in range(400))
    adverse = tuple({"label_section": "AR", "effect_meddra_id": str(i), "meddra_name": f"Term{i}",
                     "source_product_names": names, "source_label_ids": names} for i in range(12))
    single = lab("MET", ["METFORMIN"], {"adverse_reactions": ["x" * 2900]}, generic=["metformin"])
    store = FakeStore(mentions=(Match("6809", "metformin"),), labels={"6809": (single,)}, adverse={"6809": adverse})
    provider = FakeProvider({"status": "insufficient_evidence", "claims": [], "reason": "x"})
    MedicationAgent(provider=provider, data_store=store, system_prompt="t").execute(
        task(), {"user_message": "Metformin có tác dụng phụ gì?"})
    prompt = json.dumps(provider.calls[0][1], ensure_ascii=False)
    assert len(prompt) <= MAX_PROMPT_CHARS + 2000 and "(+397 more)" in prompt


def test_dose_claims_name_their_product_and_repeated_quotes_are_dropped():
    single = lab("ACE", ["ACETAMINOPHEN"], {"dosage_and_administration": [
        "do not take more than 10 tablets in 24 hours. children under 6 years ask a doctor"]},
        generic=["acetaminophen"])
    single["brand_names"] = ["Acetaminophen Regular strength"]
    store = FakeStore(mentions=(Match("161", "acetaminophen"),), labels={"161": (single,)})
    quote = ["do not take more than 10 tablets in 24 hours"]
    payload = {"status": "answered", "reason": None, "claims": [
        {"text": "Người lớn không uống quá 10 viên trong 24 giờ.", "evidence_ids": ["M1"], "source_quotes": quote},
        {"text": "Không được dùng quá 10 viên mỗi 24 giờ.", "evidence_ids": ["M1"], "source_quotes": quote}]}
    out = MedicationAgent(provider=FakeProvider(payload), data_store=store, system_prompt="t",
                          require_quotes=True).execute(task(), {"user_message": "Paracetamol uống tối đa bao nhiêu?"})
    assert [c.text for c in out.claims] == [
        "Theo nhãn Acetaminophen Regular strength: người lớn không uống quá 10 viên trong 24 giờ."]


def _interaction_setup(payload):
    ibu = lab("IBU", ["IBUPROFEN"], {"drug_interactions": [
        "Ibuprofen may interfere with the heart benefit of aspirin. Take with food if stomach upset occurs."]},
        generic=["ibuprofen"])
    store = FakeStore(mentions=(Match("5640", "ibuprofen"), Match("1191", "aspirin")), labels={"5640": (ibu,)},
                      interactions={("aspirin", "ibuprofen"): ({"drug_a_id": "A", "drug_b_id": "B", "drug_a": "Aspirin",
                                                               "drug_b": "Ibuprofen", "level": "Major",
                                                               "source_file": "f"},)})
    return MedicationAgent(provider=FakeProvider(payload), data_store=store, system_prompt="t",
                           require_quotes=True, interaction_label_claims=True)


def test_interaction_answer_adds_label_text_that_names_both_drugs():
    payload = {"status": "answered", "reason": None, "claims": [
        {"text": "Ibuprofen có thể cản trở lợi ích tim mạch của aspirin.", "evidence_ids": ["M2"],
         "source_quotes": ["Ibuprofen may interfere with the heart benefit of aspirin."]},
        {"text": "Nên uống ibuprofen cùng thức ăn nếu đau dạ dày.", "evidence_ids": ["M2"],
         "source_quotes": ["Take with food if stomach upset occurs."]}]}
    out = _interaction_setup(payload).execute(task(), {"user_message": "Uống ibuprofen cùng aspirin được không?"})
    assert out.claims[0].section == "Tương tác thuốc" and "Major" in out.claims[0].text
    assert [c.text for c in out.claims[1:]] == ["Ibuprofen có thể cản trở lợi ích tim mạch của aspirin."]


def test_interaction_falls_back_to_ddinter_when_the_model_fails():
    out = _interaction_setup({"status": "answered"}).execute(task(), {"user_message": "Uống ibuprofen cùng aspirin được không?"})
    assert out.status == "answered" and len(out.claims) == 1 and "Major" in out.claims[0].text


def test_added_instruction_and_copied_question_are_dropped():
    single = lab("CLP", ["CLOPIDOGREL"], {"warnings": [
        "Avoid concomitant use of omeprazole with clopidogrel. "
        "Monitor platelet function in patients taking clopidogrel."]}, generic=["clopidogrel"])
    store = FakeStore(mentions=(Match("32968", "clopidogrel"),), labels={"32968": (single,)})
    avoid = ["Avoid concomitant use of omeprazole with clopidogrel."]
    monitor = ["Monitor platelet function in patients taking clopidogrel."]
    payload = {"status": "answered", "reason": None, "claims": [
        {"text": "Nhãn ghi nên tránh dùng clopidogrel cùng omeprazole.", "evidence_ids": ["M1"], "source_quotes": avoid},
        {"text": "Nếu phải dùng clopidogrel, cần theo dõi sát và cân nhắc thuốc khác.",
         "evidence_ids": ["M1"], "source_quotes": avoid},
        {"text": "Cần theo dõi chức năng tiểu cầu khi dùng clopidogrel.", "evidence_ids": ["M1"], "source_quotes": monitor},
        {"text": "Clopidogrel uống cùng omeprazole được không?", "evidence_ids": ["M1"], "source_quotes": monitor},
    ]}
    agent = MedicationAgent(provider=FakeProvider(payload), data_store=store, system_prompt="t", require_quotes=True)
    out = agent.execute(task(), {"user_message": "Clopidogrel có tác dụng phụ gì?"})
    assert [c.text for c in out.claims] == ["Nhãn ghi nên tránh dùng clopidogrel cùng omeprazole.",
                                            "Cần theo dõi chức năng tiểu cầu khi dùng clopidogrel."]


def test_wrong_drug_class_and_added_severity_are_unsupported():
    from types import SimpleNamespace as C

    from ai_healthcare.agents.medication import _unsupported_directive
    antiplatelet = ("Ibuprofen interferes with the antiplatelet activity of aspirin.",)
    assert _unsupported_directive(C(text="Ibuprofen làm giảm tác dụng chống đông của aspirin.", source_quotes=antiplatelet))
    assert not _unsupported_directive(C(text="Ibuprofen làm giảm tác dụng chống kết tập tiểu cầu của aspirin.",
                                        source_quotes=antiplatelet))
    assert _unsupported_directive(C(text="Có thể gây tổn thương gan nghiêm trọng.", source_quotes=("May cause liver damage.",)))
    assert not _unsupported_directive(C(text="Có thể gây tổn thương gan nghiêm trọng.",
                                        source_quotes=("Severe liver damage may occur.",)))


class ScriptedVerifierProvider:
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)

    def generate_json(self, system_prompt, user_prompt, json_schema, *, config=None):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_claim_verifier_keeps_only_supported_and_fails_closed():
    from types import SimpleNamespace as C

    from ai_healthcare.agents.medication_verifier import ClaimVerifier
    claims = [C(text="a", source_quotes=("x",)), C(text="b", source_quotes=("y",))]
    ok = ClaimVerifier(ScriptedVerifierProvider(
        ['{"verdicts":[{"id":1,"supported":true},{"id":2,"supported":false}]}']))
    assert ok.supported(claims) == [True, False]
    retry = ClaimVerifier(ScriptedVerifierProvider(
        ["not json", '{"verdicts":[{"id":2,"supported":true}]}']))
    assert retry.supported(claims) == [False, True]  # a missing verdict counts as unsupported
    broken = ClaimVerifier(ScriptedVerifierProvider([RuntimeError("down"), RuntimeError("down")]))
    assert broken.supported(claims) == [False, False]


def test_agent_drops_claims_the_verifier_rejects():
    single = lab("AMX", ["AMOXICILLIN"], {"nursing_mothers": ["Amoxicillin is excreted in human milk."]},
                 generic=["amoxicillin"])
    store = FakeStore(mentions=(Match("723", "amoxicillin"),), labels={"723": (single,)})
    quote = ["Amoxicillin is excreted in human milk."]
    payload = {"status": "answered", "reason": None, "claims": [
        {"text": "Amoxicillin đi vào sữa mẹ.", "evidence_ids": ["M1"], "source_quotes": quote},
        {"text": "Amoxicillin đi vào sữa mẹ khi dùng cùng thuốc khác.", "evidence_ids": ["M1"], "source_quotes": quote},
    ]}

    class Verifier:
        def supported(self, claims):
            return ["cùng" not in c.text for c in claims]

    agent = MedicationAgent(provider=FakeProvider(payload), data_store=store, system_prompt="t",
                            require_quotes=True, claim_verifier=Verifier())
    out = agent.execute(task(), {"user_message": "Amoxicillin khi cho con bú?"})
    assert [c.text for c in out.claims] == ["Amoxicillin đi vào sữa mẹ."]


def test_rejected_claim_is_revised_from_its_quote_and_kept_when_it_passes():
    single = lab("AMX", ["AMOXICILLIN"], {"nursing_mothers": ["Amoxicillin is excreted in human milk."]},
                 generic=["amoxicillin"])
    store = FakeStore(mentions=(Match("723", "amoxicillin"),), labels={"723": (single,)})
    quote = ["Amoxicillin is excreted in human milk."]
    payload = {"status": "answered", "reason": None, "claims": [
        {"text": "Amoxicillin đi vào sữa mẹ, đặc biệt ở trẻ sinh non.", "evidence_ids": ["M1"], "source_quotes": quote},
    ]}

    class Reviser:
        can_revise = True

        def supported(self, claims):
            return ["sinh non" not in c.text for c in claims]

        def revise(self, claims):
            return ["Amoxicillin đi vào sữa mẹ." for _ in claims]

    agent = MedicationAgent(provider=FakeProvider(payload), data_store=store, system_prompt="t",
                            require_quotes=True, claim_verifier=Reviser())
    out = agent.execute(task(), {"user_message": "Amoxicillin khi cho con bú?"})
    assert [c.text for c in out.claims] == ["Amoxicillin đi vào sữa mẹ."]


def test_label_with_the_asked_strength_is_preferred_and_other_strength_counts_dropped():
    from ai_healthcare.agents.medication import _asked_strength, _has_strength
    assert _asked_strength("Paracetamol 500mg uống mấy viên") == ("500", "mg")
    assert _has_strength("Acetaminophen 500 mg", ("500", "mg"))
    assert not _has_strength("Acetaminophen 325 mg, 1500 mg", ("500", "mg"))
    small = lab("P325", ["ACETAMINOPHEN"], {"active_ingredient": ["Acetaminophen 325 mg"],
                                             "dosage_and_administration": ["take 2 tablets; do not take more than 10 tablets"]},
                generic=["acetaminophen"])
    big = lab("P500", ["ACETAMINOPHEN"], {"active_ingredient": ["Acetaminophen 500 mg"],
                                           "dosage_and_administration": ["take 2 caplets; do not take more than 6 caplets"]},
              generic=["acetaminophen"])
    store = FakeStore(mentions=(Match("161", "acetaminophen"),), labels={"161": (small, big)})
    agent = MedicationAgent(provider=FakeProvider({}), data_store=store, system_prompt="t", require_quotes=True)
    from ai_healthcare.schemas.medication import MedicationMention
    chosen = agent._labels_for(MedicationMention(rxcui="161", term="acetaminophen", term_type="IN"),
                               "Paracetamol 500mg một ngày uống tối đa mấy viên?")
    assert chosen[0]["label_id"] == "P500"


def test_missed_dose_without_label_text_gets_the_fixed_answer():
    from ai_healthcare.agents.medication import MISSED_DOSE_ABSENT
    single = lab("AML", ["AMLODIPINE BESYLATE"], {"dosage_and_administration": ["5 mg orally once daily"]},
                 generic=["amlodipine"])
    store = FakeStore(mentions=(Match("17767", "amlodipine"),), labels={"17767": (single,)})
    agent = MedicationAgent(provider=FakeProvider({}), data_store=store, system_prompt="t", require_quotes=True)
    out = agent.execute(task(), {"user_message": "Bố em quên uống amlodipin sáng nay, có uống bù không?"})
    assert out.status == "insufficient_evidence" and out.abstention_for_user
    assert out.answer_text == MISSED_DOSE_ABSENT.format(names="amlodipine")
