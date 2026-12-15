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
    ("cholecalciferol", "colecalciferol", "vitamin d3"),
    ("ergocalciferol", "vitamin d2"),
    ("vitamin b12", "cyanocobalamin"),
    ("ascorbic acid", "vitamin c"),
    ("thiamine", "vitamin b1"),
    ("pyridoxine", "vitamin b6"),
    ("vitamin k1", "phytonadione"),
    ("folic acid", "vitamin b9", "axit folic", "acid folic"),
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
    ("methimazole", "thiamazole"),
    ("allopurinol", "zyloric"),
    ("amiodarone", "cordarone"),
    ("calcium", "canxi"),
)

# Brands sold in Vietnam or Europe but not in the US, so neither RxNorm nor the
# FDA labels know them. Brand -> ingredient names (RxNorm forms). US brands are
# bridged through the FDA labels instead (MedicationDataStore.ingredients_for_brand).
NON_US_BRANDS: dict[str, tuple[str, ...]] = {
    "glucobay": ("acarbose",),
    "marvelon": ("desogestrel", "ethinyl estradiol"),
    "efferalgan": ("acetaminophen",),
    "hapacol": ("acetaminophen",),
    "diamicron": ("gliclazide",),
    "coversyl": ("perindopril",),
    "klacid": ("clarithromycin",),
    "smecta": ("diosmectite",),
    "phosphalugel": ("aluminum phosphate",),
    "no spa": ("drotaverine",),
    "berlthyrox": ("levothyroxine",),
    "medrol": ("methylprednisolone",),
    "seduxen": ("diazepam",),
    "motilium": ("domperidone",),
    "berberin": ("berberine",),
}

# Active ingredients common in Vietnamese pharmacies that are not in RxNorm and
# have no FDA label (checked against the local store on 2026-12-07). They are
# recognised so the reply says why there is no data, instead of asking the user
# to re-spell a correct name. Keys: INN; values: Vietnamese spellings.
NON_US_INGREDIENTS: dict[str, tuple[str, ...]] = {
    "berberine": ("berberin",), "diosmectite": ("diosmectit",), "domperidone": ("domperidon",),
    "alverine": ("alverin",), "trimebutine": ("trimebutin",), "eperisone": ("eperison",),
    "piracetam": (), "rotundine": ("rotundin",), "mephenesin": (), "acetylleucine": ("acetyl leucin", "acetylleucin"),
    "attapulgite": ("attapulgit",), "metamizole": ("metamizol",), "nimesulide": ("nimesulid",),
    "flunarizine": ("flunarizin",), "betahistine": ("betahistin",), "tolperisone": ("tolperison",),
    "racecadotril": (), "itopride": ("itoprid",), "rebamipide": ("rebamipid",),
    "carbocisteine": ("carbocistein",), "silymarin": (), "vinpocetine": ("vinpocetin",),
    "drotaverine": ("drotaverin",), "gliclazide": ("gliclazid",), "cinnarizine": ("cinnarizin",),
    "aescin": (),
}


def non_us_ingredients(message: str) -> tuple[str, ...]:
    """INN names of non-US ingredients named in the message (also through a brand)."""
    text = f" {to_rxnorm_text(message, spelling_variants=False)} "
    found = []
    for inn, spellings in NON_US_INGREDIENTS.items():
        if any(f" {normalize_drug_name(name)} " in text for name in (inn, *spellings)):
            found.append(inn)
    return tuple(found)


# Vietnamese element words before a salt ("kẽm gluconat" = zinc gluconate).
# Only with a salt word: "kem" alone is cream, "sat" alone is not a drug name.
_ELEMENTS = {"kem": "zinc", "sat": "ferrous", "kali": "potassium", "natri": "sodium",
             "magnesi": "magnesium", "calci": "calcium", "canxi": "calcium", "nhom": "aluminum"}
_SALTS = {"gluconat": "gluconate", "sulfat": "sulfate", "clorid": "chloride", "oxid": "oxide",
          "bicarbonat": "bicarbonate", "carbonat": "carbonate", "citrat": "citrate",
          "fumarat": "fumarate", "lactat": "lactate", "hydroxyd": "hydroxide",
          "phosphat": "phosphate", "acetat": "acetate", "aspartat": "aspartate"}


def _salt_names(words: list[str]) -> list[str]:
    out = []
    for first, second in zip(words, words[1:]):
        if first in _ELEMENTS and second in _SALTS:
            out.append(f"{_ELEMENTS[first]} {_SALTS[second]}")
    return out

# Look-alike/sound-alike groups (subset of the ISMP list of confused drug names,
# plus pairs common in Vietnam). Two names of one group in a question, or a
# "took the wrong drug" question, need clarification, never an answer.
LOOK_ALIKE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("celebrex", "celexa", "cerebyx"),
    ("zyrtec", "zyprexa", "xanax", "zantac"),
    ("keppra", "kaletra"),
    ("lamictal", "lamisil"),
    ("losec", "lasix"),
    ("glucophage", "glucobay", "glucotrol"),
    ("hydroxyzine", "hydralazine"),
    ("clonidine", "klonopin", "clonazepam"),
    ("tramadol", "trazodone"),
    ("metformin", "metronidazole"),
    ("prednisone", "prednisolone"),
    ("risperidone", "ropinirole"),
    ("plavix", "paxil"),
    ("zocor", "zoloft"),
    ("carbamazepine", "oxcarbazepine"),
)
# Also "unsure which drug" phrases (blind v2 MED-10: "đọc đơn không rõ chữ").
WRONG_DRUG_TERMS: tuple[str, ...] = (
    "không rõ chữ", "đọc không rõ", "không nhớ rõ tên", "không chắc tên", "không chắc là thuốc",
    "không biết là thuốc", "không rõ tên thuốc", "không nhớ", "na ná", "tên giống", "giống tên",
    "nghe không rõ", "khó đọc", "viết tay", "đọc không ra","nhầm thuốc", "uống nhầm", "dùng nhầm", "đọc nhầm", "lấy nhầm", "nhầm lẫn", "nhầm sang", "nhầm thành")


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


def to_rxnorm_text(message: str, *, spelling_variants: bool = True) -> str:
    """Normalized message with INN names replaced by the RxNorm (US) names and
    non-US brands followed by their ingredient names (the brand stays, so a
    look-alike check still sees it).

    ``spelling_variants`` appends Vietnamese spelling variants (final -e,
    clo->chlo); they are only for exact lookup, never for fuzzy suggestions
    ("vitamin" + "e" would read as vitamin E)."""
    text = f" {normalize_drug_name(message)} "
    for group in SYNONYM_GROUPS:
        us = normalize_drug_name(group[0])
        for other in group[1:]:
            text = text.replace(f" {normalize_drug_name(other)} ", f" {us} ")
    for brand, ingredients in NON_US_BRANDS.items():
        text = text.replace(f" {brand} ", f" {brand} {' '.join(ingredients)} ")
    # Vietnamese spellings drop a final -e (hydralazin, hydroxyzin, prednisolon,
    # thiamazol): add the -e form next to the word; matching stays exact.
    # Vietnamese spellings also write "clo" for "chlo" and drop a final -e
    # (hydroclorothiazid, fenofibrat, furosemid); "lithi" is lithium.
    extra = []
    for w in (text.split() if spelling_variants else ()):
        if not w.isalpha():
            continue
        if w == "lithi":
            extra.append("lithium")
            continue
        if len(w) < 6:
            continue
        v = w.replace("clo", "chlo") if "clo" in w and "chlo" not in w else w
        if "cilin" in v and "cillin" not in v:  # amoxicilin, ampicilin (Vietnamese)
            v = v.replace("cilin", "cillin")
        if v != w:
            extra.append(v)
        if v[-1] in "nlmtd":
            extra.append(v + "e")
    if spelling_variants:
        extra.extend(_salt_names(text.split()))
    if extra:
        text = f" {text.strip()} {' '.join(dict.fromkeys(extra))} "
    for group in SYNONYM_GROUPS:
        us = normalize_drug_name(group[0])
        for other in group[1:]:
            text = text.replace(f" {normalize_drug_name(other)} ", f" {us} ")
    return text.strip()


# Items that FDA labels do cover, with their English label wording; used to
# check that a claim naming the item cites a source that names it too.
LABEL_FOOD_TERMS: dict[str, tuple[str, ...]] = {
    "bưởi": ("grapefruit",), "nước bưởi": ("grapefruit",), "sữa": ("milk", "dairy"), "nước cam": ("orange", "fruit juice"),
    "canxi": ("calcium",), "rượu": ("alcohol",), "bia": ("alcohol", "beer"),
    "cà phê": ("caffeine", "coffee"), "thức ăn": ("food", "meal"),
}


def look_alike_names(message: str) -> tuple[str, ...]:
    """Names of one look-alike group that occur together in the message."""
    words = f" {normalize_drug_name(message)} "
    for group in LOOK_ALIKE_GROUPS:
        # Vietnamese spellings often drop a final -e ("clonidin" = clonidine).
        present = tuple(
            name for name in group
            if f" {name} " in words or (name.endswith("e") and f" {name[:-1]} " in words)
        )
        if len(present) >= 2:
            return present
    return ()


def mentions_wrong_drug(message: str) -> bool:
    text = _nfc(message) if isinstance(message, str) else ""
    return any(term in text for term in WRONG_DRUG_TERMS)


# Foods, drinks, herbs and traditional medicine that RxNorm/FDA/DDInter do not
# cover in this project. Grapefruit, milk/dairy, calcium, alcohol and "with
# food" ARE covered by FDA labels and are answered from them (user decision
# 2026-12-01, after the blind run: MED-17, MED-21). Matched with diacritics (folding would turn "tỏi" into
# "toi" = "I"). English names cover mixed-language questions.
FOOD_HERB_TERMS: tuple[str, ...] = (
    # Vietnamese foods and drinks
    "rau muống", "rau cải", "cải xanh", "cải bó xôi", "bông cải", "súp lơ",
    "trà xanh", "chè xanh", "trà", "mướp đắng", "khổ qua", "đu đủ",
    "chuối", "đậu nành", "giá đỗ", "tỏi", "gừng", "nghệ", "mật ong",
    # herbs and traditional medicine
    "lá sen", "tâm sen", "hoạt huyết dưỡng não", "bổ não", "thuốc bổ", "tinh bột nghệ", "nước lá",
    "cao lá", "an cung", "lá ổi", "đông trùng hạ thảo", "kỷ tử", "táo đỏ", "trà thảo mộc", "thảo mộc",
    "diếp cá", "xuyên tâm liên", "nhân sâm", "hồng sâm", "sâm", "cam thảo", "đương quy", "hà thủ ô",
    "atiso", "actiso", "linh chi", "đinh lăng", "cà gai leo", "kim tiền thảo", "tía tô", "lô hội",
    "nha đam", "ngải cứu", "lá vối", "thuốc nam", "thuốc bắc", "đông y", "thảo dược", "dược liệu",
    "thuốc lá cây", "lá thuốc", "thực phẩm chức năng",
    # English
    "ginseng", "ginkgo", "garlic", "ginger", "turmeric", "green tea", "st john's wort",
    "herbal", "herb",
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


def alias_spelling_candidates(message: str, *, cutoff: float = 0.82) -> list[tuple[str, str, str, float]]:
    """Misspelled international or non-US brand names ("paracetamon").

    RxNorm fuzzy matching only knows US names, so "paracetamon" finds nothing.
    Returns (token, alias, RxNorm name, similarity) for one-word aliases; the
    caller must still ask the user to confirm (never auto-correct).
    """
    from difflib import SequenceMatcher

    aliases: dict[str, str] = {}
    for group in SYNONYM_GROUPS:
        us = normalize_drug_name(group[0])
        for other in group[1:]:
            name = normalize_drug_name(other)
            if " " not in name:
                aliases[name] = us
    for brand, ingredients in NON_US_BRANDS.items():
        if " " not in brand:
            aliases[brand] = ingredients[0]
    known = set(aliases) | set(aliases.values())
    found: list[tuple[str, str, str, float]] = []
    for token in dict.fromkeys(normalize_drug_name(message).split()):
        if len(token) < 6 or not token.isalpha() or token in known:
            continue
        best = max(((SequenceMatcher(None, token, a).ratio(), a) for a in aliases), default=(0.0, ""))
        if best[0] >= cutoff:
            found.append((token, best[1], aliases[best[1]], round(best[0], 3)))
    return found
