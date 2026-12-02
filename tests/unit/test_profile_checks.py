"""Add-only deterministic profile warnings (contract: docs/architecture/profile_and_auth_contract_v1.md §4)."""

from datetime import date, timedelta
from types import SimpleNamespace

from ai_healthcare.schemas.medication import MedicationAgentOutput, MedicationMention
from ai_healthcare.schemas.profile import MedicalProfile, ProfileItem
from ai_healthcare.web.profile_checks import profile_warnings


class FakeStore:
    def __init__(self, *, brands=None, interactions=None, sections=None):
        self.brands = brands or {}
        self.interactions = interactions or {}
        self.sections = sections or {}

    def ingredients_for_brand(self, name):
        return self.brands.get(name.casefold(), ())

    def ddinter_for_pair(self, a, b):
        return self.interactions.get(frozenset((a.casefold(), b.casefold())), ())

    def fda_labels_for_rxcui(self, rxcui, *, limit=5, term=None):
        sections = self.sections.get(term.casefold() if term else "", {})
        return ({"title": f"FDA label — {term}", "sections": sections},) if sections else ()


def med_turn(*terms, status="answered"):
    mentions = tuple(MedicationMention(rxcui=str(i + 1), term=t, term_type="IN") for i, t in enumerate(terms))
    output = MedicationAgentOutput.model_construct(status=status, medication_mentions=mentions,
                                                   generation_model="m")
    return SimpleNamespace(medication_output=output, symptom_output=None, red_flag_output=None)


def symptom_turn(*names):
    symptoms = tuple(SimpleNamespace(name=n, name_vi=None, polarity="present") for n in names)
    return SimpleNamespace(medication_output=None, red_flag_output=None,
                           symptom_output=SimpleNamespace(symptoms=symptoms))


def texts(blocks):
    return [item["text"] for block in blocks for item in block["items"]]


def resolved(term):
    return ProfileItem(text=term, term=term, rxcui="9")


# ------------------------------------------------------------- allergies
def test_allergy_to_an_ingredient_of_a_brand_is_flagged():
    store = FakeStore(brands={"augmentin": ("amoxicillin", "clavulanate")})
    blocks = profile_warnings(MedicalProfile(allergies=(resolved("amoxicillin"),)), med_turn("Augmentin"), store)
    assert any("dị ứng" in t and "amoxicillin" in t for t in texts(blocks))


def test_allergy_to_the_same_class_is_flagged():
    profile = MedicalProfile(allergies=(resolved("penicillin"),))
    assert any("nhóm penicillin" in t for t in texts(profile_warnings(profile, med_turn("amoxicillin"), FakeStore())))
    nsaid = MedicalProfile(allergies=(resolved("aspirin"),))
    assert any("NSAID" in t for t in texts(profile_warnings(nsaid, med_turn("ibuprofen"), FakeStore())))


def test_penicillin_allergy_and_cephalosporin_gives_a_cross_reactivity_note():
    profile = MedicalProfile(allergies=(resolved("penicillin"),))
    assert any("chéo" in t for t in texts(profile_warnings(profile, med_turn("cephalexin"), FakeStore())))


def test_unrelated_allergy_adds_nothing():
    profile = MedicalProfile(allergies=(resolved("penicillin"),))
    assert profile_warnings(profile, med_turn("metformin"), FakeStore()) == []


# ----------------------------------------------------------- interactions
def test_ddinter_interaction_with_a_current_medicine_is_flagged_with_its_level():
    store = FakeStore(interactions={frozenset(("ibuprofen", "warfarin")): ({"level": "Major"}, {"level": "Moderate"})})
    profile = MedicalProfile(current_medications=(resolved("warfarin"),))
    found = texts(profile_warnings(profile, med_turn("ibuprofen"), store))
    assert any("warfarin" in t and "Major" in t for t in found)


def test_missing_ddinter_row_adds_nothing():
    profile = MedicalProfile(current_medications=(resolved("warfarin"),))
    assert profile_warnings(profile, med_turn("paracetamol"), FakeStore()) == []


# ------------------------------------------------- pregnancy, lactation, age
def test_pregnancy_section_on_the_label_is_flagged_with_its_wording():
    store = FakeStore(sections={"ibuprofen": {"pregnancy": "Avoid use in the third trimester of pregnancy."}})
    profile = MedicalProfile(sex="nữ", pregnant=True)
    blocks = profile_warnings(profile, med_turn("ibuprofen"), store)
    assert any("mang thai" in t for t in texts(blocks))
    assert any("third trimester" in (i.get("source") or "") for b in blocks for i in b["items"])


def test_breastfeeding_and_age_sections():
    store = FakeStore(sections={"x": {"nursing_mothers": "Caution.", "pediatric_use": "Not studied.",
                                      "geriatric_use": "Start low."}})
    nursing = MedicalProfile(sex="nữ", breastfeeding=True)
    assert any("cho con bú" in t for t in texts(profile_warnings(nursing, med_turn("x"), store)))
    child = MedicalProfile(date_of_birth=date.today() - timedelta(days=365 * 8))
    assert any("trẻ em" in t for t in texts(profile_warnings(child, med_turn("x"), store)))
    old = MedicalProfile(date_of_birth=date.today() - timedelta(days=365 * 70))
    assert any("cao tuổi" in t for t in texts(profile_warnings(old, med_turn("x"), store)))
    adult = MedicalProfile(date_of_birth=date.today() - timedelta(days=365 * 30))
    assert profile_warnings(adult, med_turn("x"), store) == []


def test_unconfirmed_medicine_clarification_gets_no_medication_checks():
    profile = MedicalProfile(allergies=(resolved("amoxicillin"),))
    assert profile_warnings(profile, med_turn("amoxicillin", status="needs_clarification"), FakeStore()) == []


# ---------------------------------------------------------------- symptoms
def test_pregnancy_adds_obstetric_warning_signs_to_a_symptom_turn():
    profile = MedicalProfile(sex="nữ", pregnant=True)
    found = texts(profile_warnings(profile, symptom_turn("abdominal pain"), None))
    assert any("mang thai" in t and "115" in t for t in found)


def test_infant_under_three_months_with_fever_gets_an_emergency_note():
    infant = MedicalProfile(date_of_birth=date.today() - timedelta(days=40))
    blocks = profile_warnings(infant, symptom_turn("fever"), None)
    assert blocks[0]["items"][0]["level"] == "emergency" and "115" in blocks[0]["items"][0]["text"]
    assert profile_warnings(infant, symptom_turn("cough"), None) == []
    older = MedicalProfile(date_of_birth=date.today() - timedelta(days=200))
    assert profile_warnings(older, symptom_turn("fever"), None) == []


def test_empty_profile_and_non_matching_turns_add_nothing():
    assert profile_warnings(MedicalProfile(), med_turn("ibuprofen"), FakeStore()) == []
    plain = SimpleNamespace(medication_output=None, symptom_output=None, red_flag_output=None)
    assert profile_warnings(MedicalProfile(sex="nữ", pregnant=True), plain, FakeStore()) == []


def test_vietnamese_single_l_spelling_and_named_ingredient_in_the_class_warning():
    store = FakeStore(brands={"augmentin": ("amoxicillin", "clavulanate")})
    profile = MedicalProfile(allergies=(ProfileItem(text="penicilin"),))
    found = texts(profile_warnings(profile, med_turn("Augmentin"), store))
    assert any("chứa amoxicillin (nhóm penicillin)" in t for t in found)
