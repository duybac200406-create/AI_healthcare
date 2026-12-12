"""Tier 3 (OTC ingredients) and tier 4 (when to see a doctor) of the symptom
management flow. Deterministic: no LLM, no doses, no brands.

Data: data/otc_reference/otc_symptom_groups_v3.json (FDA final OTC monographs
intersected with the Thông tư 07/2017/TT-BYT reference list; see its
legal_status). v3 adds disease names ("bị cảm") mapped to the symptom groups
that a cited page lists for that disease, used only when no symptom matches. Rules, all add-only and conservative:

* no suggestion at all after an emergency or urgent red flag (tier 0);
* no suggestion for a profile under 12 years, pregnant or breastfeeding:
  the user is sent to a pharmacist or doctor instead;
* an ingredient is withheld when the profile lists an allergy to it or a
  chronic condition its FDA labeling says to ask a doctor about first;
* without a profile, the eligibility conditions are stated instead;
* every block carries the mandatory notice.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

DEFAULT_TABLE_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "otc_reference" / "otc_symptom_groups_v3.json"
)
MIN_AGE_YEARS = 12
NEGATIONS = frozenset({"không", "chưa", "hết", "chẳng", "ko"})
NEGATION_WINDOW = 2
_WORD = re.compile(r"\w+", re.UNICODE)
_CLAUSE_BREAK = re.compile(r"[.,;:!?\n()]")

ELIGIBILITY_UNKNOWN = (
    "Các gợi ý dưới đây chỉ dành cho người lớn và trẻ từ 12 tuổi, không mang thai, không cho con bú. "
    "Nếu không đúng với bạn, hãy hỏi dược sĩ hoặc bác sĩ trước."
)
CHILD_NOTE = (
    "Hồ sơ cho thấy người dùng dưới 12 tuổi: mình không gợi ý thuốc cho trẻ em. "
    "Hãy hỏi dược sĩ hoặc bác sĩ để có loại thuốc và liều phù hợp với tuổi và cân nặng của bé."
)
PREGNANCY_NOTE = (
    "Hồ sơ ghi bạn đang mang thai hoặc cho con bú: mình không gợi ý thuốc. "
    "Hãy hỏi bác sĩ hoặc dược sĩ trước khi dùng bất kỳ thuốc nào."
)
SELF_CARE_ONLY = "Với triệu chứng này, mình không có hoạt chất không kê đơn nào đủ căn cứ để gợi ý; hãy ưu tiên các biện pháp tự chăm sóc."


@dataclass(frozen=True)
class OtcIngredient:
    name_vi: str
    ingredient: str
    route: str
    note: str | None
    max_days: int | None
    fda: str
    tt07: str


@dataclass(frozen=True)
class OtcGroupAdvice:
    group_id: str
    label_vi: str
    ingredients: tuple[OtcIngredient, ...]
    withheld: tuple[str, ...]  # "<name_vi>: <reason>" for profile-based exclusions
    self_care_only: bool
    see_doctor_if: tuple[str, ...]
    see_doctor_source: str


@dataclass(frozen=True)
class OtcAdvice:
    status: str  # "suggest" | "child" | "pregnancy"
    groups: tuple[OtcGroupAdvice, ...] = ()
    eligibility_note: str | None = None
    notice: str = ""
    sources: tuple[str, ...] = field(default=())
    # Set when a disease name ("bị cảm"), not a symptom, selected the groups.
    condition_lead: str | None = None
    condition_notes: tuple[str, ...] = ()
    condition_source: str | None = None


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


@lru_cache(maxsize=4)
def load_table(path: str | None = None) -> dict[str, Any]:
    return json.loads(Path(path or DEFAULT_TABLE_PATH).read_text(encoding="utf-8"))


def _mentions_phrase(text: str, phrase: str) -> bool:
    """Whole-word match outside a negation ("không ho") within the same clause."""
    words_phrase = _WORD.findall(_norm(phrase))
    if not words_phrase:
        return False
    for clause in _CLAUSE_BREAK.split(_norm(text)):
        words = _WORD.findall(clause)
        n = len(words_phrase)
        for i in range(len(words) - n + 1):
            if words[i:i + n] == words_phrase:
                before = words[max(0, i - NEGATION_WINDOW):i]
                if not NEGATIONS.intersection(before):
                    return True
    return False


# Skin products must never be offered for an eye complaint (live probe
# 2026-12-11: "Mắt tôi bị đỏ, ngứa, chảy nước mắt" got calamine). When the
# user's words name the eye and no other body site, or a present symptom is
# placed in the eye, a group
# whose products are all for the skin matches only through an explicit
# Vietnamese skin phrase in the user's own words; generic phrases and English
# symptom names ("itching") no longer count.
GENERIC_SKIN_PHRASES = frozenset({"ngứa ngáy"})


def _skin_only(group: dict) -> bool:
    routes = [a["route"] for a in group["allowed"]]
    return bool(routes) and all(r.startswith("dùng ngoài") for r in routes)


def _eye_context(present: list, texts: Iterable[str]) -> bool:
    from ai_healthcare.services.body_site import eye_only, mentions_eye

    for m in present:
        vi = " ".join(x for x in (getattr(m, "name_vi", None), getattr(m, "reported_text", None),
                                  getattr(m, "body_site_text", None)) if x)
        if mentions_eye(vi) or re.search(r"\beyes?\b", _norm(getattr(m, "name", "") or "")):
            return True
    return any(eye_only(t) for t in texts)


def match_groups(symptom_output: Any = None, texts: Iterable[str] = (), table: dict | None = None) -> list[dict]:
    """Groups whose keywords match a present symptom (EN name or VI text), or
    the user's own words when no symptom output is available."""
    table = table or load_table()
    texts = tuple(texts)
    present = [
        m for m in getattr(symptom_output, "symptoms", ()) or ()
        if getattr(m, "polarity", None) == "present"
    ]
    eye = _eye_context(present, texts)
    found: list[dict] = []
    for group in table["groups"]:
        if eye and _skin_only(group):
            explicit = [k for k in group["match"]["vi"] if k not in GENERIC_SKIN_PHRASES]
            if any(_mentions_phrase(t, k) for t in texts for k in explicit):
                found.append(group)
            continue
        en = [_norm(k) for k in group["match"]["en"]]
        vi = group["match"]["vi"]
        hit = False
        for m in present:
            name = _norm(getattr(m, "name", "") or "")
            if any(re.search(rf"\b{re.escape(k)}\b", name) for k in en):
                hit = True
            vi_text = " ".join(x for x in (getattr(m, "name_vi", None), getattr(m, "reported_text", None)) if x)
            if any(_mentions_phrase(vi_text, k) for k in vi):
                hit = True
        if not present:
            hit = any(_mentions_phrase(t, k) for t in texts for k in vi)
        if hit:
            found.append(group)
    return found


def match_condition(texts: Iterable[str], table: dict | None = None) -> dict | None:
    """The first disease entry whose name is in the user's words: whole words,
    not negated ("không bị cảm"), and not followed by a word that turns it
    into another meaning ("cảm thấy", "cảm nắng", "cảm cúm")."""
    table = table or load_table()
    for condition in table.get("conditions", ()):
        stop = {_norm(w) for w in condition.get("not_followed_by", ())}
        for text in texts:
            for clause in _CLAUSE_BREAK.split(_norm(text)):
                words = _WORD.findall(clause)
                for phrase in condition["match_vi"]:
                    target = _WORD.findall(_norm(phrase))
                    n = len(target)
                    for i in range(len(words) - n + 1):
                        if words[i:i + n] != target:
                            continue
                        if NEGATIONS.intersection(words[max(0, i - NEGATION_WINDOW):i]):
                            continue
                        if i + n < len(words) and words[i + n] in stop:
                            continue
                        return condition
    return None


TREATMENT_PHRASES = (
    "thuốc", "uống gì", "bôi gì", "xịt gì", "nhỏ gì", "dùng gì", "sát trùng", "chữa", "điều trị",
    "làm sao", "làm gì", "làm thế nào", "cách nào", "nên làm", "cho đỡ", "cho khỏi",
)


def asks_for_treatment(text: str) -> bool:
    """The user asks what to do or what to take (teen-code expanded first)."""
    from ai_healthcare.services.teencode import normalize_teencode

    expanded = _norm(normalize_teencode(text or ""))
    return any(_mentions_phrase(expanded, phrase) for phrase in TREATMENT_PHRASES)


def _profile_conditions(profile: Any, table: dict) -> set[str]:
    words = table.get("condition_words_vi", {})
    conditions = [_norm(c) for c in getattr(profile, "chronic_conditions", ()) or ()]
    keys = set()
    for key, phrases in words.items():
        if any(_mentions_phrase(c, p) for c in conditions for p in phrases):
            keys.add(key)
    return keys


def _allergic_to(profile: Any, item: dict) -> bool:
    names = {_norm(item["ingredient"]), _norm(item["name_vi"])}
    for allergy in getattr(profile, "allergies", ()) or ():
        text = _norm(" ".join(x for x in (allergy.text, allergy.term) if x))
        if any(n and n in text for n in names) or any(_norm(w) in names for w in _WORD.findall(text)):
            return True
    return False


def suggest_otc(
    symptom_output: Any = None,
    *,
    texts: Iterable[str] = (),
    profile: Any = None,
    red_flag: Any = None,
    table: dict | None = None,
    condition_texts: Iterable[str] = (),
) -> OtcAdvice | None:
    """Return OTC advice for the matched complaint groups, or None.

    ``condition_texts``: the user's own words, searched for a disease name
    ("bị cảm") only when no symptom group matched."""
    if red_flag is not None:
        return None  # tier 0 stops the flow: no drug suggestions after a red flag
    table = table or load_table()
    groups = match_groups(symptom_output, texts, table)
    condition = None
    if not groups:
        condition = match_condition((*texts, *condition_texts), table)
        if condition is not None:
            by_id = {g["id"]: g for g in table["groups"]}
            groups = [by_id[gid] for gid in condition["groups"]]
    if not groups:
        return None
    notice = table["mandatory_notice_vi"]
    if profile is not None:
        age = profile.age_years() if hasattr(profile, "age_years") else None
        if age is not None and age < MIN_AGE_YEARS:
            return OtcAdvice(status="child", eligibility_note=CHILD_NOTE, notice=notice)
        if getattr(profile, "pregnant", False) or getattr(profile, "breastfeeding", False):
            return OtcAdvice(status="pregnancy", eligibility_note=PREGNANCY_NOTE, notice=notice)
    conditions = _profile_conditions(profile, table) if profile is not None else set()
    advice: list[OtcGroupAdvice] = []
    used_sources: list[str] = []
    for group in groups:
        kept: list[OtcIngredient] = []
        withheld: list[str] = []
        for item in group["allowed"]:
            if profile is not None and _allergic_to(profile, item):
                withheld.append(f"{item['name_vi']}: hồ sơ ghi bạn dị ứng")
                continue
            blocking = [c for c in item.get("ask_doctor_if", []) if c["condition"] in conditions]
            if blocking:
                withheld.append(f"{item['name_vi']}: {blocking[0]['text_vi']}")
                continue
            kept.append(OtcIngredient(
                name_vi=item["name_vi"], ingredient=item["ingredient"], route=item["route"],
                note=item.get("note_vi"), max_days=item.get("max_self_care_days"),
                fda=item["fda"], tt07=item["tt07"],
            ))
            used_sources.append(item["fda"].split(" ")[0].split(".")[0])
        advice.append(OtcGroupAdvice(
            group_id=group["id"], label_vi=", ".join(group["complaints_vi"][:2]),
            ingredients=tuple(kept), withheld=tuple(withheld),
            self_care_only=not group["allowed"],
            see_doctor_if=tuple(group["see_doctor_if_vi"]),
            see_doctor_source=group["see_doctor_source"],
        ))
    has_profile_basics = profile is not None and getattr(profile, "date_of_birth", None) is not None
    return OtcAdvice(
        status="suggest",
        groups=tuple(advice),
        eligibility_note=None if has_profile_basics else ELIGIBILITY_UNKNOWN,
        notice=notice,
        sources=tuple(dict.fromkeys(used_sources)),
        condition_lead=condition["lead_vi"] if condition else None,
        condition_notes=tuple(condition["notes_vi"]) if condition else (),
        condition_source=condition["source"] if condition else None,
    )


def ingredient_text(item: OtcIngredient) -> str:
    """One ingredient line. The day limit is added only when the note does not
    already state it ("Không dùng quá 3 ngày" was shown twice, 2026-12-12)."""
    parts = [f"{item.name_vi} ({item.route})."]
    if item.note:
        parts.append(item.note)
    if item.max_days and f"quá {item.max_days} ngày" not in (item.note or ""):
        parts.append(f"Không tự dùng quá {item.max_days} ngày.")
    return " ".join(parts)


def render_text(advice: OtcAdvice) -> str:
    """Plain Vietnamese text (bullets start with '- ')."""
    lines: list[str] = []
    if advice.status != "suggest":
        return f"{advice.eligibility_note}\n{advice.notice}"
    if advice.condition_lead:
        lines.append(advice.condition_lead)
        lines += [f"- {n}" for n in advice.condition_notes]
    if advice.eligibility_note:
        lines.append(advice.eligibility_note)
    for g in advice.groups:
        lines.append(f"Cho triệu chứng {g.label_vi}:")
        if g.self_care_only:
            lines.append(SELF_CARE_ONLY)
        for i in g.ingredients:
            lines.append(f"- {ingredient_text(i)}")
        for w in g.withheld:
            lines.append(f"- Không gợi ý {w}")
        lines.append("Nên đi khám nếu:")
        lines += [f"- {s}" for s in g.see_doctor_if]
    lines.append(advice.notice)
    return "\n".join(lines)
