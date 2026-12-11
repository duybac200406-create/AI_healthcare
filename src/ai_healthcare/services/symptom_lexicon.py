"""Vietnamese -> English symptom lexicon: the Symptom domain's own knowledge source.

Contract: data/evaluation/symptom_lexicon_contract_v1.json. Built by
scripts/build_symptom_lexicon.py from Wikidata (CC0), MedlinePlus topic names
(public domain) and a short Claude-curated list; each entry links Vietnamese
phrases to an English term and one document of the default collection.

Matching is deterministic: NFC + casefold, whole words, longest match first.
A match is negated when 'không', 'chưa', 'hết' or 'chẳng' is one of the two
words before it in the same clause. A one-word phrase anchors only when it is
an unambiguous complaint word (``ONE_WORD_ANCHORS``): 'đau', 'mệt', 'tả',
'lao', 'thai' ... are too common or ambiguous.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

DEFAULT_LEXICON_PATH = Path(__file__).resolve().parents[3] / "data" / "symptom_lexicon" / "symptom_lexicon_vi_v2.jsonl"
# Self-care pages of the default collection (CDC, 2026-12-11), loaded with the
# default lexicon. A phrase may then name both a topic page and a self-care
# page: SymptomAnchoredRetriever keeps the one whose best chunk scores higher.
SELFCARE_SUPPLEMENT_PATH = DEFAULT_LEXICON_PATH.with_name("selfcare_supplement_v1.jsonl")

NEGATIONS = frozenset({"không", "chưa", "hết", "chẳng"})
NEGATION_WINDOW = 2
# A phrase that only says what makes the complaint worse is not the complaint
# (blind v6: "lo lắng hay thi cử thì càng nhiều" anchored Anxiety for sweaty
# hands): "khi/lúc/hễ <phrase>" or "<phrase> ... thì càng/thì lại".
TRIGGER_BEFORE = frozenset({"khi", "lúc", "hễ"})
TRIGGER_AFTER = (("thì", "càng"), ("thì", "lại"))
TRIGGER_AFTER_WINDOW = 5
ONE_WORD_ANCHORS = frozenset({
    "ho", "sốt", "ngứa", "nấc", "nôn", "ói", "ngáy", "xỉu", "ngất", "phù", "trĩ", "sởi", "cúm",
    "zona", "mụn", "hen", "suyễn", "gút", "chàm",
})
# A bare "ngứa" in a message about the eye is an itchy eye, not the skin page
# "Itching" (live probe 2026-12-11: "Mắt tôi bị đỏ, ngứa, chảy nước mắt").
# Keyed by the matched phrase: only generic words, never "ngứa da".
EYE_REWRITES = {"ngứa": ("ngứa", "mắt"), "ngứa ngáy": ("ngứa", "mắt")}
_WORD = re.compile(r"\w+", re.UNICODE)
_CLAUSE_BREAK = re.compile(r"[.,;:!?\n()]")


# Old-style tone placement ("thuỷ", "hoà", "khoẻ") and new style ("thủy", "hòa",
# "khỏe") are both common; NFC keeps them different, so both sides use one form.
_TONE_MARKS = "\u0300\u0301\u0309\u0303\u0323"  # huyen, sac, hoi, nga, nang
_TONE_PLACEMENT = {
    old: new for vowel, glide in (("o", "a"), ("o", "e"), ("u", "y"))
    for old, new in zip(
        (vowel + unicodedata.normalize("NFC", glide + mark) for mark in _TONE_MARKS),
        (unicodedata.normalize("NFC", vowel + mark) + glide for mark in _TONE_MARKS))
}
_TONE_RE = re.compile("|".join(map(re.escape, _TONE_PLACEMENT)))


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    return _TONE_RE.sub(lambda m: _TONE_PLACEMENT[m.group(0)], text)


@dataclass(frozen=True)
class LexiconEntry:
    english: str
    document_id: str
    title: str


@dataclass(frozen=True)
class SymptomMatch:
    phrase: str
    entry: LexiconEntry
    negated: bool
    trigger: bool = False


class SymptomLexicon:
    def __init__(self, entries: dict[tuple[str, ...], tuple[LexiconEntry, ...]],
                 names: dict[str, str] | None = None) -> None:
        self._entries = entries
        self._names = names or {}
        self._longest = max((len(k) for k in entries), default=0)

    @classmethod
    def load(cls, path: Path = DEFAULT_LEXICON_PATH, supplements: tuple[Path, ...] | None = None) -> "SymptomLexicon":
        if supplements is None:
            supplements = (SELFCARE_SUPPLEMENT_PATH,) if path == DEFAULT_LEXICON_PATH else ()
        entries: dict[tuple[str, ...], list[LexiconEntry]] = {}
        names: dict[str, str] = {}
        lines = [line for p in (path, *supplements) for line in p.read_text(encoding="utf-8").splitlines()]
        for line in lines:
            if not line.strip():
                continue
            row = json.loads(line)
            entry = LexiconEntry(english=row["en"], document_id=row["document_id"], title=row["title"])
            if row["vi"] and (row["title"] not in names or row["en"].casefold() == row["title"].casefold()):
                names[row["title"]] = row["vi"][0]
            for phrase in row["vi"]:
                words = tuple(_WORD.findall(_norm(phrase)))
                if not words or (len(words) == 1 and words[0] not in ONE_WORD_ANCHORS):
                    continue
                bucket = entries.setdefault(words, [])
                if entry not in bucket:
                    bucket.append(entry)
        return cls({k: tuple(v) for k, v in entries.items()}, names)

    def name_for_title(self, title: str) -> str | None:
        """Vietnamese name of a collection page, for the answer opening."""
        name = self._names.get(title)
        if not name:
            return None
        first = name.split()[0]
        acronym = len(first) > 1 and first.isupper()  # "HIV", "COPD" stay as written
        return name if acronym else name[:1].lower() + name[1:]

    def __len__(self) -> int:
        return len(self._entries)

    def match(self, text: str) -> list[SymptomMatch]:
        """All phrase matches in reading order, longest first at each position."""
        found: list[SymptomMatch] = []
        for clause in _CLAUSE_BREAK.split(_norm(text)):
            words = _WORD.findall(clause)
            i = 0
            while i < len(words):
                for size in range(min(self._longest, len(words) - i), 0, -1):
                    key = tuple(words[i:i + size])
                    if key in self._entries:
                        negated = any(w in NEGATIONS for w in words[max(0, i - NEGATION_WINDOW):i])
                        after = words[i + size:i + size + TRIGGER_AFTER_WINDOW]
                        trigger = (any(w in TRIGGER_BEFORE for w in words[max(0, i - 2):i])
                                   or any(tuple(after[j:j + 2]) in TRIGGER_AFTER for j in range(len(after) - 1)))
                        found.extend(SymptomMatch(" ".join(key), e, negated, trigger) for e in self._entries[key])
                        i += size
                        break
                else:
                    i += 1
        return found

    def anchors(self, text: str) -> list[SymptomMatch]:
        """Non-negated, non-trigger matches, one per document, in reading order.

        In a message about the eye only (``eye_only``), a match of a generic
        phrase in ``EYE_REWRITES`` is replaced by the eye entries.
        """
        from ai_healthcare.services.body_site import eye_only

        eye = eye_only(text)
        seen: set[str] = set()
        out = []
        matches: list[SymptomMatch] = []
        for m in self.match(text):
            if eye and m.phrase in EYE_REWRITES:
                key = EYE_REWRITES[m.phrase]
                matches.extend(SymptomMatch(" ".join(key), e, m.negated, m.trigger)
                               for e in self._entries.get(key, ()))
            else:
                matches.append(m)
        for m in matches:
            if not m.negated and not m.trigger and m.entry.document_id not in seen:
                seen.add(m.entry.document_id)
                out.append(m)
        return out
