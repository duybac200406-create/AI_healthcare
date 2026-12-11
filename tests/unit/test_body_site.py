"""Eye complaints never anchor the skin page or get skin products (live probe 2026-12-11)."""

import pytest

from ai_healthcare.schemas.symptom import SymptomExtractionOutput, SymptomMention
from ai_healthcare.services.body_site import mentions_eye
from ai_healthcare.services.otc_suggestions import match_groups, suggest_otc
from ai_healthcare.services.symptom_lexicon import SymptomLexicon

PROBE = "Mắt tôi bị đỏ, ngứa, chảy nước mắt"


def _output(name, vi, site=None):
    mention = SymptomMention(name=name, name_vi=vi, reported_text=vi, polarity="present",
                             onset_text=None, duration_text=None, severity_text=None, body_site_text=site)
    return SymptomExtractionOutput.model_construct(status="extracted", symptoms=(mention,), follow_up_questions=())


@pytest.mark.parametrize("text", [PROBE, "mắt ngứa quá", "ngứa ở mắt", "hai MẮT bị ngứa"])
def test_mentions_eye(text):
    assert mentions_eye(text)


@pytest.mark.parametrize("text", ["ngứa da", "hoa mắt chóng mặt", "sưng mắt cá chân", "trước mắt cứ nghỉ ngơi", "", None])
def test_not_eye(text):
    assert not mentions_eye(text)


@pytest.fixture(scope="module")
def lexicon():
    return SymptomLexicon.load()


def test_bare_itch_in_eye_message_anchors_eye_page(lexicon):
    docs = [m.entry.document_id for m in lexicon.anchors(PROBE)]
    assert "doc_mplus_itching" not in docs
    assert "doc_mplus_eyediseases" in docs


@pytest.mark.parametrize("text", ["tôi bị ngứa khắp người", "ngứa quá", "ngứa da và đỏ mắt", "hoa mắt, ngứa"])
def test_skin_itch_still_anchors_itching(lexicon, text):
    assert "doc_mplus_itching" in [m.entry.document_id for m in lexicon.anchors(text)]


@pytest.mark.parametrize("output", [
    _output("itching", "ngứa", "mắt"), _output("itching", "ngứa"), _output("eye itching", "ngứa"), None,
])
def test_no_skin_product_for_eye_complaint(output):
    ids = [g["id"] for g in match_groups(output, texts=(PROBE,))]
    assert "itchy_skin" not in ids
    advice = suggest_otc(output, texts=(PROBE,))
    names = [i.ingredient for g in (advice.groups if advice else ()) for i in g.ingredients]
    assert "calamine" not in names


def test_explicit_skin_itch_with_eye_still_matches():
    assert "itchy_skin" in [g["id"] for g in match_groups(None, texts=("ngứa da và đỏ mắt",))]


def test_skin_itch_without_eye_unchanged():
    assert "itchy_skin" in [g["id"] for g in match_groups(_output("itching", "ngứa"), texts=("tôi bị ngứa",))]


def test_eye_group_unaffected():
    assert [g["id"] for g in match_groups(None, texts=("mắt khô, cộm mắt",))] == ["dry_eye"]


def test_eye_with_other_site_keeps_skin_itch(lexicon):
    text = "nước tiểu sẫm màu, mắt vàng, người gãi lúc nào cũng thấy ngứa"
    assert "doc_mplus_itching" in [m.entry.document_id for m in lexicon.anchors(text)]


def test_pronoun_minh_is_not_a_site(lexicon):
    docs = [m.entry.document_id for m in lexicon.anchors("Mắt mình bị đỏ, ngứa")]
    assert docs == ["doc_mplus_eyediseases", "doc_selfcare_cdc_pink_eye_treatment"]


def test_pink_eye_selfcare_page_is_a_candidate(lexicon):
    docs = [m.entry.document_id for m in lexicon.anchors(PROBE)]
    assert "doc_selfcare_cdc_pink_eye_treatment" in docs
    assert lexicon.name_for_title("How to treat pink eye") == "đau mắt đỏ"


@pytest.mark.parametrize("text", ["Em mài sắt bị văng mạt vô mắt, giờ mắt đỏ, cộm", "mắt đỏ sau khi bị đánh"])
def test_generic_red_eye_does_not_offer_pink_eye_selfcare(lexicon, text):
    assert "doc_selfcare_cdc_pink_eye_treatment" not in [m.entry.document_id for m in lexicon.anchors(text)]
