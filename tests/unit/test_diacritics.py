import pytest

from ai_healthcare.orchestration.diacritics import has_vietnamese_diacritics, is_unaccented_vietnamese


@pytest.mark.parametrize("text", [
    "benh viem gan co lay khong",
    "toi bi dau dau va sot cao 2 ngay nay",
    "hen suyen",
    "Lam sao de biet minh bi cao huyet ap?",
    "uong thuoc gi cho do ho vay",
    "ko ngu dc thi phai lam j",
])
def test_detects_unaccented_vietnamese(text):
    assert is_unaccented_vietnamese(text)


@pytest.mark.parametrize("text", [
    "Bệnh viêm gan có lây không?",
    "toi bị đau đầu",  # one accented word is enough to pass
    "What are the symptoms of asthma?",
    "How is high blood pressure treated in older adults",
    "GERD",
    "",
    "123 456",
])
def test_does_not_flag_accented_english_or_empty(text):
    assert not is_unaccented_vietnamese(text)


def test_d_with_stroke_counts_as_diacritic():
    assert has_vietnamese_diacritics("đi") and not has_vietnamese_diacritics("di")
