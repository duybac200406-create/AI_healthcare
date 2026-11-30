"""Drug-name bridges and the food/herb guard for the Medication Agent.

Contract: data/evaluation/medication_vi_blind_contract_v1.json (fix_before_run).

* RxNorm uses US names (USAN: acetaminophen, albuterol, aspirin), Vietnamese
  users and doctors use international names (INN: paracetamol, salbutamol),
  and DDInter mixes both (acetaminophen, but acetylsalicylic acid, salbutamol).
  ``SYNONYM_GROUPS`` lists standard INN/USAN/common-name equivalents; the first
  name of each group is the RxNorm form.
* The local sources (RxNorm, FDA labels, DDInter) have no data on Vietnamese
  foods, herbs or traditional medicine, so a question naming one gets
  insufficient_evidence for the whole question instead of a half answer about
  the Western drug only (user decision 2026-12-01).
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from ai_healthcare.services.medication_data_store import normalize_drug_name

# First name = RxNorm (US) form. Standard INN/USAN and common-name pairs.
SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("acetaminophen", "paracetamol"),
    ("aspirin", "acetylsalicylic acid"),
    ("albuterol", "salbutamol"),
    ("epinephrine", "adrenaline"),
    ("norepinephrine", "noradrenaline"),
    ("glyburide", "glibenclamide"),
    ("meperidine", "pethidine"),
    ("furosemide", "frusemide"),
    ("lidocaine", "lignocaine"),
    ("cyclosporine", "ciclosporin"),
    ("rifampin", "rifampicin"),
    ("acyclovir", "aciclovir"),
    ("valacyclovir", "valaciclovir"),
    ("cephalexin", "cefalexin"),
    ("cholecalciferol", "colecalciferol"),
    ("metamizole", "dipyrone"),
    ("amoxicillin", "amoxycillin"),
    ("nitroglycerin", "glyceryl trinitrate"),
    ("isoproterenol", "isoprenaline"),
    ("chlorpheniramine", "chlorphenamine"),
    ("dicyclomine", "dicycloverine"),
    ("scopolamine", "hyoscine"),
    ("phenobarbital", "phenobarbitone"),
    ("estradiol", "oestradiol"),
    ("sulfamethoxazole", "sulphamethoxazole"),
    ("levothyroxine", "thyroxine"),
)


@lru_cache(maxsize=1)
def _groups() -> dict[str, tuple[str, ...]]:
    table: dict[str, tuple[str, ...]] = {}
    for group in SYNONYM_GROUPS:
        normalized = tuple(normalize_drug_name(name) for name in group)
        for name in normalized:
            table[name] = normalized
    return table


def name_variants(name: str) -> tuple[str, ...]:
    """The normalized name and its synonyms (RxNorm form first)."""
    key = normalize_drug_name(name)
    group = _groups().get(key)
    if group is None:
        return (key,) if key else ()
    return group


def to_rxnorm_text(message: str) -> str:
    """Normalized message with INN names replaced by the RxNorm (US) names."""
    text = f" {normalize_drug_name(message)} "
    for group in SYNONYM_GROUPS:
        us = normalize_drug_name(group[0])
        for other in group[1:]:
            text = text.replace(f" {normalize_drug_name(other)} ", f" {us} ")
    return text.strip()


# Foods, drinks, herbs and traditional medicine that RxNorm/FDA/DDInter do not
# cover in this project. Matched with diacritics (folding would turn "tỏi" into
# "toi" = "I"). English names cover mixed-language questions.
FOOD_HERB_TERMS: tuple[str, ...] = (
    # Vietnamese foods and drinks
    "rau muống", "rau cải", "cải xanh", "cải bó xôi", "bông cải", "súp lơ", "bưởi", "nước bưởi",
    "nước ép", "trà xanh", "chè xanh", "trà", "cà phê", "sữa", "mướp đắng", "khổ qua", "đu đủ",
    "chuối", "cam", "đậu nành", "giá đỗ", "tỏi", "gừng", "nghệ", "mật ong", "thực phẩm", "thức ăn",
    # herbs and traditional medicine
    "diếp cá", "xuyên tâm liên", "nhân sâm", "hồng sâm", "sâm", "cam thảo", "đương quy", "hà thủ ô",
    "atiso", "actiso", "linh chi", "đinh lăng", "cà gai leo", "kim tiền thảo", "tía tô", "lô hội",
    "nha đam", "ngải cứu", "lá vối", "thuốc nam", "thuốc bắc", "đông y", "thảo dược", "dược liệu",
    "thuốc lá cây", "lá thuốc", "thực phẩm chức năng",
    # English
    "grapefruit", "ginseng", "ginkgo", "garlic", "ginger", "turmeric", "green tea", "st john's wort",
    "herbal", "herb", "food",
)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


@lru_cache(maxsize=1)
def _food_pattern() -> re.Pattern[str]:
    terms = sorted({_nfc(t) for t in FOOD_HERB_TERMS}, key=len, reverse=True)
    return re.compile(r"(?<![\w])(" + "|".join(re.escape(t) for t in terms) + r")(?![\w])")


def food_herb_terms(message: str) -> tuple[str, ...]:
    """Food/herb terms named in the message (with diacritics, word-bounded)."""
    if not isinstance(message, str):
        return ()
    return tuple(dict.fromkeys(m.group(1) for m in _food_pattern().finditer(_nfc(message))))
