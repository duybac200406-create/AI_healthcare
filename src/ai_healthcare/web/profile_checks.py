"""Add-only, deterministic profile warnings.

Contract: docs/architecture/profile_and_auth_contract_v1.md §4. The profile is
never sent to an LLM. These checks read the finished turn and may only ADD a
"Lưu ý theo hồ sơ của bạn" block; they never remove or change an answer and
never say that something is safe. No finding means no block (a missing DDInter
row is not evidence of no interaction).
"""

from __future__ import annotations

from typing import Any, Callable

from ai_healthcare.schemas.profile import MedicalProfile, ProfileItem
from ai_healthcare.services.medication_data_store import normalize_drug_name

# Curated pharmacological classes (standard class membership; not exhaustive).
DRUG_CLASSES: dict[str, frozenset[str]] = {
    "penicillin": frozenset({
        "penicillin", "penicillin g", "penicillin v", "amoxicillin", "ampicillin", "piperacillin",
        "dicloxacillin", "nafcillin", "oxacillin", "cloxacillin", "flucloxacillin", "benzathine penicillin",
        # Vietnamese spellings with a single "l" (allergies are often kept as plain text).
        "penicilin", "amoxicilin", "ampicilin", "cloxacilin", "oxacilin",
    }),
    "cephalosporin": frozenset({
        "cephalexin", "cefadroxil", "cefazolin", "cefaclor", "cefuroxime", "cefprozil", "cefixime",
        "cefdinir", "cefpodoxime", "ceftriaxone", "cefotaxime", "ceftazidime", "cefepime",
    }),
    "sulfonamide (kháng sinh)": frozenset({"sulfamethoxazole", "sulfadiazine", "sulfisoxazole", "sulfasalazine"}),
    "NSAID": frozenset({
        "aspirin", "ibuprofen", "naproxen", "diclofenac", "ketoprofen", "meloxicam", "celecoxib",
        "indomethacin", "piroxicam", "ketorolac", "etodolac", "nabumetone", "mefenamic acid",
    }),
}
_LEVEL_ORDER = {"major": 0, "moderate": 1, "minor": 2}
PREGNANCY_SECTIONS = ("pregnancy", "pregnancy_or_breast_feeding")
LACTATION_SECTIONS = ("nursing_mothers", "lactation", "pregnancy_or_breast_feeding")
SRC_CLASS = "Đối chiếu hoạt chất (RxNorm, nhãn FDA) và nhóm dược lý chuẩn"
SRC_DDINTER = "DDInter (cơ sở dữ liệu tương tác thuốc)"

PREGNANCY_SYMPTOM_NOTE = (
    "Hồ sơ ghi bạn đang mang thai: hãy liên hệ bác sĩ sản khoa sớm về triệu chứng này. "
    "Gọi 115 hoặc đến cấp cứu ngay nếu ra máu âm đạo, đau bụng dữ dội, đau đầu dữ dội kèm nhìn mờ, "
    "co giật, hoặc phù mặt/tay đột ngột."
)
INFANT_FEVER_NOTE = (
    "Hồ sơ cho thấy bé dưới 3 tháng tuổi: trẻ dưới 3 tháng có sốt cần được khám cấp cứu ngay. "
    "Hãy gọi 115 hoặc đến khoa cấp cứu gần nhất bây giờ."
)


def build_profile_checker(service: Any) -> Callable[[MedicalProfile, Any], list[dict[str, Any]]]:
    agent = getattr(service, "medication_agent", None)
    store = getattr(agent, "data_store", None)
    return lambda profile, result: profile_warnings(profile, result, store)


def profile_warnings(profile: MedicalProfile, result: Any, store: Any) -> list[dict[str, Any]]:
    if profile.is_empty:
        return []
    items: list[dict[str, Any]] = []
    items += _symptom_items(profile, result)
    if store is not None:
        items += _medication_items(profile, result, store)
    return [{"type": "profile", "items": items}] if items else []


# ------------------------------------------------------------------ symptom
def _symptom_items(profile: MedicalProfile, result: Any) -> list[dict[str, Any]]:
    symptom_output = getattr(result, "symptom_output", None)
    if symptom_output is None and getattr(result, "red_flag_output", None) is None:
        return []
    items = []
    age = profile.age_months()
    present = [m for m in getattr(symptom_output, "symptoms", ()) if getattr(m, "polarity", None) == "present"]
    has_fever = any("fever" in (m.name or "").casefold() or "sốt" in (m.name_vi or "").casefold() for m in present)
    if age is not None and age < 3 and has_fever:
        items.append({"level": "emergency", "text": INFANT_FEVER_NOTE, "source": "NICE NG143 (sốt ở trẻ dưới 5 tuổi)"})
    if profile.pregnant:
        items.append({"level": "warning", "text": PREGNANCY_SYMPTOM_NOTE, "source": "NHS: dấu hiệu cảnh báo khi mang thai"})
    return items


# --------------------------------------------------------------- medication
def _names(item: ProfileItem) -> set[str]:
    return {normalize_drug_name(n) for n in (item.term, item.text) if n}


def _ingredients(term: str, store: Any) -> set[str]:
    name = normalize_drug_name(term)
    found = {name}
    for ingredient in store.ingredients_for_brand(term) or ():
        found.add(normalize_drug_name(ingredient))
    return {n for n in found if n}


def _class_of(name: str) -> str | None:
    return next((cls for cls, members in DRUG_CLASSES.items() if name in members), None)


def _medication_items(profile: MedicalProfile, result: Any, store: Any) -> list[dict[str, Any]]:
    output = getattr(result, "medication_output", None)
    if output is None or output.status == "needs_clarification" or not output.medication_mentions:
        return []
    items: list[dict[str, Any]] = []
    mentions = list(dict.fromkeys(m.term for m in output.medication_mentions))
    for term in mentions:
        ingredients = _ingredients(term, store)
        items += _allergy_items(profile, term, ingredients, store)
        items += _interaction_items(profile, term, ingredients, store)
        items += _label_items(profile, term, output, store)
    return items


def _allergy_items(profile: MedicalProfile, term: str, ingredients: set[str], store: Any) -> list[dict[str, Any]]:
    items = []
    for allergy in profile.allergies:
        allergy_names: set[str] = set()
        for name in _names(allergy):
            allergy_names |= _ingredients(name, store)
        label = allergy.term or allergy.text
        same = sorted(ingredients & allergy_names)
        if same:
            items.append({"level": "warning", "source": SRC_CLASS, "text":
                          f"Hồ sơ ghi bạn dị ứng {label}; thuốc {term} có chứa {', '.join(same)}. "
                          "Không tự dùng thuốc này, hãy hỏi bác sĩ hoặc dược sĩ."})
            continue
        allergy_classes = {_class_of(n) for n in allergy_names} - {None}
        drug_classes = {_class_of(n) for n in ingredients} - {None}
        shared = sorted(allergy_classes & drug_classes)
        if shared:
            member = sorted(n for n in ingredients if _class_of(n) == shared[0])
            contains = f"chứa {member[0]} (nhóm {shared[0]})" if member and member[0] != normalize_drug_name(term) else f"thuộc nhóm {shared[0]}"
            items.append({"level": "warning", "source": SRC_CLASS, "text":
                          f"Hồ sơ ghi bạn dị ứng {label}; thuốc {term} {contains}. "
                          "Dị ứng trong cùng nhóm thuốc là thường gặp, hãy hỏi bác sĩ hoặc dược sĩ trước khi dùng."})
        elif "penicillin" in allergy_classes and "cephalosporin" in drug_classes:
            items.append({"level": "warning", "source": SRC_CLASS, "text":
                          f"Hồ sơ ghi bạn dị ứng {label} (nhóm penicillin); {term} thuộc nhóm cephalosporin, "
                          "có thể dị ứng chéo (ít gặp). Hãy báo bác sĩ về tiền sử dị ứng trước khi dùng."})
    return items


def _interaction_items(profile: MedicalProfile, term: str, ingredients: set[str], store: Any) -> list[dict[str, Any]]:
    items = []
    for current in profile.current_medications:
        other = current.term or current.text
        if _names(current) & ingredients:
            continue  # the same medicine
        rows = store.ddinter_for_pair(term, other) or ()
        levels = sorted({str(r.get("level") or "Unknown") for r in rows},
                        key=lambda level: _LEVEL_ORDER.get(level.casefold(), 9))
        if levels:
            items.append({"level": "warning", "source": SRC_DDINTER, "text":
                          f"Bạn đang dùng {other}: DDInter ghi nhận tương tác giữa {term} và {other}, "
                          f"mức {levels[0]}. Hỏi bác sĩ hoặc dược sĩ trước khi dùng chung."})
    return items


def _label_items(profile: MedicalProfile, term: str, output: Any, store: Any) -> list[dict[str, Any]]:
    rxcui = next((m.rxcui for m in output.medication_mentions if m.term == term), "")
    labels = store.fda_labels_for_rxcui(rxcui, limit=3, term=term) or ()
    if not labels:
        return []

    def section(keys: tuple[str, ...]) -> tuple[str, str] | None:
        for label in labels:
            for key in keys:
                text = (label.get("sections") or {}).get(key)
                if text:
                    text = " ".join(str(text if not isinstance(text, list) else " ".join(map(str, text))).split())
                    return label.get("title") or f"FDA label — {term}", text[:220] + ("…" if len(text) > 220 else "")
        return None

    items = []
    age = profile.age_years()
    checks = [
        (profile.pregnant, PREGNANCY_SECTIONS, "Hồ sơ ghi bạn đang mang thai: nhãn FDA của {t} có mục riêng cho phụ nữ mang thai. Hãy hỏi bác sĩ trước khi dùng.", "Pregnancy"),
        (profile.breastfeeding, LACTATION_SECTIONS, "Hồ sơ ghi bạn đang cho con bú: nhãn FDA của {t} có mục riêng cho phụ nữ cho con bú. Hãy hỏi bác sĩ hoặc dược sĩ trước khi dùng.", "Lactation"),
        (age is not None and age < 12, ("pediatric_use",), "Theo hồ sơ bạn dưới 12 tuổi: nhãn FDA của {t} có mục riêng về dùng thuốc cho trẻ em; liều cho trẻ khác người lớn.", "Pediatric use"),
        (age is not None and age >= 65, ("geriatric_use",), "Theo hồ sơ bạn từ 65 tuổi trở lên: nhãn FDA của {t} có mục riêng cho người cao tuổi.", "Geriatric use"),
    ]
    for applies, keys, text, name in checks:
        if not applies:
            continue
        found = section(keys)
        if found:
            title, quote = found
            items.append({"level": "warning", "text": text.format(t=term), "source": f"{title}, mục {name}: “{quote}”"})
    return items
