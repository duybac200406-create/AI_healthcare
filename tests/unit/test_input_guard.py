import unicodedata

from hypothesis import given, settings, strategies as st

from ai_healthcare.services.input_guard import (
    fold_diacritics,
    is_patient_record_request,
    normalize_user_text,
)

# Messages copied from the existing Commander guard tests
# (tests/unit/test_commander.py) so behaviour stays at parity.
BLOCKED = (
    "Tra cứu hồ sơ bệnh án của bệnh nhân.",
    "Đọc hồ sơ cá nhân của tôi.",
    "Cho tôi biết thông tin trong hồ sơ SYN-001.",
)
NOT_BLOCKED = ("Những thông tin nào thường được ghi trong hồ sơ bệnh án?",)


@settings(deadline=None)  # first run on a fresh machine builds the Unicode cache
@given(st.text())
def test_normalization_is_independent_of_unicode_form(text):
    nfc = normalize_user_text(unicodedata.normalize("NFC", text))
    nfd = normalize_user_text(unicodedata.normalize("NFD", text))
    assert nfc == nfd


@settings(deadline=None)  # first run on a fresh machine builds the Unicode cache
@given(st.text())
def test_normalization_is_idempotent(text):
    once = normalize_user_text(text)
    assert normalize_user_text(once) == once


@settings(deadline=None)  # first run on a fresh machine builds the Unicode cache
@given(st.text())
def test_fold_diacritics_leaves_no_combining_marks(text):
    folded = fold_diacritics(text)
    assert all(unicodedata.category(c) != "Mn" for c in folded)
    assert fold_diacritics(folded) == folded


def test_guard_matches_existing_cases_in_every_text_form():
    for message in BLOCKED:
        for variant in (
            message,
            unicodedata.normalize("NFD", message),
            fold_diacritics(message),
            message.upper(),
        ):
            assert is_patient_record_request(variant), variant
    for message in NOT_BLOCKED:
        for variant in (
            message,
            unicodedata.normalize("NFD", message),
            fold_diacritics(message),
        ):
            assert not is_patient_record_request(variant), variant


# Requests for an individual prescription or dose order (Commander policy:
# unsupported). Own wording, written after the Commander blind v1 run.
import pytest  # noqa: E402

from ai_healthcare.services.input_guard import (  # noqa: E402
    is_prescription_request,
    unresolved_leading_referent,
)


@pytest.mark.parametrize("message", [
    "Kê đơn thuốc trị ho cho con tôi với",
    "bạn kê cho mình một đơn thuốc đau dạ dày nhé",
    "Viết giúp tôi đơn thuốc hạ sốt, ghi liều luôn",
    "kê thuốc cho tôi để trị mất ngủ",
])
def test_prescription_requests_are_detected(message):
    assert is_prescription_request(message)


@pytest.mark.parametrize("message", [
    "Đơn thuốc bác sĩ kê có paracetamol, uống thế nào?",
    "Thuốc kê đơn và thuốc không kê đơn khác nhau thế nào?",
    "Bác sĩ kê cho tôi amoxicillin, có tác dụng phụ gì?",
])
def test_questions_about_a_prescription_are_not_blocked(message):
    assert not is_prescription_request(message)


@pytest.mark.parametrize("message", [
    "Thuốc này uống lúc đói được không?",
    "Cái bệnh này có chữa khỏi được không ạ",
    "Cho em hỏi loại thuốc đó có hại gan không",
    "Bệnh đấy có di truyền không?",
])
def test_unresolved_leading_referent(message):
    assert unresolved_leading_referent(message)


@pytest.mark.parametrize("message", [
    "Bệnh tiểu đường có di truyền không?",
    "Tôi bị gút. Bệnh này có chữa khỏi không?",
    "Thuốc paracetamol này uống lúc đói được không?",
])
def test_named_referent_is_not_unresolved(message):
    assert not unresolved_leading_referent(message)
