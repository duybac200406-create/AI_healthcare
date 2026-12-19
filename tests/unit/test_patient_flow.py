"""Plan step B3 end to end: the patient travels on the result and decides
which profile and medicine rules apply (no model involved)."""

from __future__ import annotations

from datetime import date

from ai_healthcare.schemas.conversation import ConversationState, TurnResult
from ai_healthcare.schemas.profile import MedicalProfile
from ai_healthcare.web.presenter import otc_block
from ai_healthcare.web.server import _profile_not_applied
from tests.unit.test_otc_suggestions import _symptoms


def _result(patient):
    return TurnResult(kind="answer", state=ConversationState.new("c"),
                      symptom_output=_symptoms(("heartburn", "ợ nóng")), patient=patient)


PREGNANT = MedicalProfile(date_of_birth=date(1995, 1, 1), sex="nữ", pregnant=True)


def test_the_users_profile_applies_to_the_user():
    block = otc_block(_result(None), PREGNANT, "tôi bị ợ nóng")
    assert block["status"] != "suggest" and not block["groups"]  # pregnancy: no medicine


def test_the_users_profile_never_applies_to_a_relative():
    block = otc_block(_result("mẹ bạn"), PREGNANT, "mẹ tôi bị ợ nóng")
    assert block["groups"]  # the user's pregnancy is not the mother's
    assert "mẹ bạn" in block["intro"]  # "Nếu không đúng với mẹ bạn…"


def test_no_medicine_for_a_relative_who_may_be_a_child():
    block = otc_block(_result("con bạn"), None, "con tôi bị ợ nóng")
    assert block["status"] == "none" and not block["groups"]
    assert "con bạn" in block["intro"] and "tuổi và cân nặng" in block["intro"]


def test_profile_note_for_a_relative_only_when_a_profile_exists():
    assert _profile_not_applied(MedicalProfile(), _result("mẹ bạn")) == []
    [block] = _profile_not_applied(PREGNANT, _result("mẹ bạn"))
    assert block["items"][0]["text"].startswith("Hồ sơ y tế của bạn không được dùng cho mẹ bạn")


def test_a_stated_pregnancy_stops_medicine_even_for_the_user():
    from ai_healthcare.schemas.conversation import PatientFact

    result = _result(None).model_copy(update={"patient_facts": (PatientFact(kind="pregnancy", text="đang mang thai"),)})
    block = otc_block(result, None, "tôi đang mang thai bị ợ nóng")
    assert block["status"] == "none" and not block["groups"]
    assert block["intro"].startswith("Bạn cho biết bạn đang mang thai")


def test_the_answer_shows_what_it_used():
    from ai_healthcare.schemas.conversation import PatientFact
    from ai_healthcare.schemas.medical_response import MedicalRAGOutput
    from ai_healthcare.web.presenter import present

    result = _result("mẹ bạn").model_copy(update={
        "patient_facts": (PatientFact(kind="onset", text="từ tối qua"),),
        "medical_output": MedicalRAGOutput.model_construct(status="insufficient_evidence", claims=(), citations=(), closing_note=None),
    })
    blocks = present(result)["blocks"]
    assert blocks[0] == {"type": "text", "level": "info",
                         "text": "Mình đang dựa trên: mẹ bạn · ợ nóng · từ tối qua. Nếu chưa đúng, bạn cứ nói lại nhé."}


def test_no_medicine_and_no_context_line_when_the_patient_is_unsure():
    from ai_healthcare.schemas.conversation import PatientFact
    from ai_healthcare.schemas.medical_response import MedicalRAGOutput
    from ai_healthcare.web.presenter import UNSURE_PATIENT_NOTE, present

    result = _result("mẹ bạn").model_copy(update={"patient_sure": False})
    block = otc_block(result, None, "tôi nên mua thuốc gì?")
    assert block["status"] == "none" and not block["groups"] and block["intro"] == UNSURE_PATIENT_NOTE
    shown = result.model_copy(update={
        "patient_facts": (PatientFact(kind="onset", text="từ tối qua"),),
        "medical_output": MedicalRAGOutput.model_construct(status="insufficient_evidence", claims=(), citations=(), closing_note=None)})
    assert not any((b.get("text") or "").startswith("Mình đang dựa trên") for b in present(shown)["blocks"])
