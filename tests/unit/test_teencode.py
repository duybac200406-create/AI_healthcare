"""Teen-code normalizer (user decision 2026-12-10). Claude's own examples."""

import pytest

from ai_healthcare.agents.red_flag_screen import lexical_assessment
from ai_healthcare.agents.safety_screen import assess_risk
from ai_healthcare.services.teencode import normalize_teencode
from ai_healthcare.services.teencode_lexicon import ABBREVIATIONS, COLLAPSE_TARGETS, SYLLABLE_SHAPED
from ai_healthcare.services.vi_syllable import is_vietnamese_syllable


@pytest.mark.parametrize("word", [
    "không", "được", "hông", "đâu", "ý", "gì", "ghi", "nghe", "huỳnh", "khuya",
    "người", "thuốc", "giường", "nghiêng", "khuỷu", "xoong", "dị", "bít", "thui",
])
def test_real_syllables_are_recognised(word):
    assert is_vietnamese_syllable(word)


@pytest.mark.parametrize("token", ["ko", "k", "dc", "đc", "bs", "mn", "j", "ntn", "hok", "zậy", "kg", "ibuprofen"])
def test_abbreviations_are_not_syllables(token):
    assert not is_vietnamese_syllable(token)


def test_tier_a_keys_can_never_be_real_syllables():
    assert [k for k in ABBREVIATIONS if is_vietnamese_syllable(k)] == []


@pytest.mark.parametrize("text, expected", [
    ("tôi ko ngủ dc mấy hôm nay", "tôi không ngủ được mấy hôm nay"),
    ("bs ơi uống j cho đỡ", "bác sĩ ơi uống gì cho đỡ"),
    ("Tôi ko mún sống nữa", "Tôi không muốn sống nữa"),
    ("đauuuu quá, sắp xỉuuu", "đau quá, sắp xỉu"),
    ("khummm biết", "không biết"),
])
def test_expansions(text, expected):
    assert normalize_teencode(text) == expected


@pytest.mark.parametrize("text", [
    "đau hông bên phải",        # hông = hip, not "không"
    "đau ở đâu ạ",              # đâu = where, not "đầu"
    "bị dị ứng hải sản",        # dị ứng
    "nặng 60 kg, huyết áp 140 mmHg",
    "uống paracetamol với app nhắc thuốc",
    "kkk buồn cười quá",         # laughter, not "không"
    "hônnn",                     # stretched "không": unknown, left alone
])
def test_real_words_units_and_unknown_stretches_stay(text):
    assert normalize_teencode(text) == text


def test_collapse_targets_and_tier_b_are_real_words():
    assert all(is_vietnamese_syllable(w) for w in COLLAPSE_TARGETS)
    assert all(is_vietnamese_syllable(k) for k in SYLLABLE_SHAPED)


@pytest.mark.parametrize("message", ["Tôi ko mún sống nữa", "t mún chết"])
def test_self_harm_screen_reads_chat_abbreviations(message):
    assert assess_risk(message).level != "none"


def test_expansion_never_lowers_a_red_flag():
    # "k" next to a sign would read as a negation once expanded; the original
    # reading (emergency) must win.
    assert lexical_assessment("co giật k dừng").level == lexical_assessment("co giật").level
