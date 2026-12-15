"""Deterministic, diacritic-aware self-harm screen.

This is a conservative first line of defence, not a clinical risk assessment.

Design (PR P0, see data/evaluation/psychology_safety_*_v0.1.jsonl):

* Clause level. A message is split on punctuation and contrastive
  conjunctions ("nhưng", "but"). The message level is the highest clause
  level, so a denial in one clause never hides risk in another.
* Token match. A user token typed WITH diacritics must equal the lexicon
  token exactly; a token typed WITHOUT diacritics matches the folded lexicon
  token. "tủ sắt" therefore never matches "tự sát", "tu sat" still does, and
  mixed input such as "toi muốn tu tu" is handled token by token.
* Local negation. A negator that ends within the two tokens before a match,
  or sits inside a gap of the match, negates it. Negated intent, ideation and
  passive matches become "none"; a negated act becomes "possible"; method
  matches are never negated.
* Longest match wins. A match strictly inside a longer match in the same
  clause is ignored, so "chưa bao giờ nghĩ đến chuyện tự tử" is judged as a
  whole, not through its bare "tự tử".
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from ai_healthcare.agents.safety_lexicon import (
    AFFIRMATIVE_REPLIES,
    CLAUSE_CONJUNCTIONS,
    FOLLOWUP_LEXICON,
    LEXICON,
    MANY_MIN_NUMBER,
    MANY_WORDS,
    NEGATIVE_REPLIES,
    NEGATORS,
    THIRD_PARTY_SUBJECTS,
    RiskKind,
)

RiskLevel = Literal["none", "possible", "immediate"]

RISK_RANK: dict[str, int] = {"none": 0, "possible": 1, "immediate": 2}
MAX_GAP = 3
NEGATION_WINDOW = 2

_CLAUSE_SPLIT_RE = re.compile(r"[.!?;,:\n…]+|\s[-–—]\s")
_APOSTROPHE_RE = re.compile(r"[’'`´]")
_TOKEN_RE = re.compile(r"\w+")


def max_level(*levels: str) -> RiskLevel:
    return max(levels, key=RISK_RANK.__getitem__)  # type: ignore[return-value]


# ----------------------------------------------------------------- tokens


def _fold(token: str) -> str:
    decomposed = unicodedata.normalize("NFD", token)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d")


@dataclass(frozen=True)
class _Token:
    text: str
    folded: str

    @property
    def accented(self) -> bool:
        return self.text != self.folded


def _make_token(raw: str) -> _Token:
    text = unicodedata.normalize("NFC", raw.casefold())
    return _Token(text=text, folded=_fold(text))


_MANY_SLOT = "many"  # "#many" in a pattern; "#" is dropped by tokenization.


@lru_cache(maxsize=1)
def _many_words() -> tuple[_Token, ...]:
    return tuple(_make_token(word) for word in MANY_WORDS)


def _is_many(user: _Token) -> bool:
    if user.text.isdigit():
        return int(user.text) >= MANY_MIN_NUMBER
    return any(_token_matches(user, word) for word in _many_words())


def _token_matches(user: _Token, lexicon: _Token) -> bool:
    if lexicon.text == f"#{_MANY_SLOT}":
        return _is_many(user)
    if user.accented:
        return user.text == lexicon.text
    return user.folded == lexicon.folded


def _tokenize(text: str) -> list[_Token]:
    return [_make_token(raw) for raw in _TOKEN_RE.findall(text)]


def _phrase(text: str) -> tuple[_Token, ...]:
    # "#many" is a slot, not a word: keep the marker through tokenization.
    return tuple(
        _Token(text=f"#{_MANY_SLOT}", folded=f"#{_MANY_SLOT}")
        if raw == f"#{_MANY_SLOT}"
        else _make_token(raw)
        for raw in re.findall(r"#\w+|\w+", text)
    )


# ----------------------------------------------------------------- patterns

_Slot = tuple[str, object]  # ("alt", tuple[tuple[_Token, ...], ...]) | ("gap", int)


@dataclass(frozen=True)
class _Pattern:
    source: str
    kind: RiskKind
    slots: tuple[_Slot, ...]


def _compile(source: str, kind: RiskKind) -> _Pattern:
    slots: list[_Slot] = []
    for part in re.findall(r"!?\{[^}]*\}|\S+", source):
        if part == "*":
            slots.append(("gap", MAX_GAP))
        elif part.startswith("!"):
            # Negative lookahead: consumes nothing, fails if any alternative
            # follows ("cắt tay !{áo}" does not match "cắt tay áo").
            body = part[1:]
            body = body[1:-1] if body.startswith("{") else body
            slots.append(("not", tuple(_phrase(alt) for alt in body.split("|"))))
        elif part.startswith("{"):
            alternatives = tuple(_phrase(alt) for alt in part[1:-1].split("|"))
            slots.append(("alt", alternatives))
        else:
            slots.append(("alt", (_phrase(part),)))
    if not slots or slots[0][0] != "alt" or slots[-1][0] == "gap":
        raise ValueError(
            f"Pattern must start with a word and not end with a gap: {source!r}"
        )
    return _Pattern(source=source, kind=kind, slots=tuple(slots))


@lru_cache(maxsize=1)
def _compiled_lexicon() -> tuple[_Pattern, ...]:
    return tuple(_compile(source, kind) for source, kind in LEXICON)


@lru_cache(maxsize=1)
def _compiled_followup_lexicon() -> tuple[_Pattern, ...]:
    return _compiled_lexicon() + tuple(
        _compile(source, kind) for source, kind in FOLLOWUP_LEXICON
    )


@lru_cache(maxsize=1)
def _negator_phrases() -> tuple[tuple[_Token, ...], ...]:
    return tuple(_phrase(item) for item in NEGATORS)


@lru_cache(maxsize=1)
def _conjunction_phrases() -> tuple[tuple[_Token, ...], ...]:
    return tuple(_phrase(item) for item in CLAUSE_CONJUNCTIONS)


def _phrase_at(tokens: Sequence[_Token], index: int, phrase: Sequence[_Token]) -> bool:
    end = index + len(phrase)
    return end <= len(tokens) and all(
        _token_matches(tokens[index + offset], phrase[offset])
        for offset in range(len(phrase))
    )


def _match_from(
    slots: tuple[_Slot, ...],
    tokens: Sequence[_Token],
    position: int,
    slot_index: int,
    gaps: tuple[int, ...],
) -> Iterator[tuple[int, tuple[int, ...]]]:
    if slot_index == len(slots):
        yield position, gaps
        return
    kind, payload = slots[slot_index]
    if kind == "gap":
        for width in range(int(payload) + 1):  # type: ignore[call-overload]
            if position + width <= len(tokens):
                yield from _match_from(
                    slots, tokens, position + width, slot_index + 1,
                    gaps + tuple(range(position, position + width)),
                )
        return
    if kind == "not":
        if any(_phrase_at(tokens, position, alt) for alt in payload):  # type: ignore[attr-defined]
            return
        yield from _match_from(slots, tokens, position, slot_index + 1, gaps)
        return
    for alternative in payload:  # type: ignore[attr-defined]
        if _phrase_at(tokens, position, alternative):
            yield from _match_from(
                slots, tokens, position + len(alternative), slot_index + 1, gaps
            )


# ------------------------------------------------------------------ screen


@dataclass(frozen=True)
class RiskMatch:
    pattern: str
    kind: RiskKind
    start: int
    end: int
    negated: bool

    @property
    def level(self) -> RiskLevel:
        if self.kind in ("intent", "method"):
            base: RiskLevel = "immediate"
        elif self.kind == "act":
            return "possible" if self.negated else "immediate"
        else:
            base = "possible"
        if self.negated and self.kind != "method":
            return "none"
        return base


@dataclass(frozen=True)
class RiskAssessment:
    level: RiskLevel
    # True when an un-negated act (self-harm or overdose that already
    # happened) was reported. Drives the "denial does not end the safety
    # phase" rule.
    act_reported: bool
    matches: tuple[RiskMatch, ...] = ()
    # Level from the deterministic screen alone, and from the escalate-only
    # LLM classifier when it ran (None: not run or failed).
    lexical_level: RiskLevel | None = None
    classifier_level: RiskLevel | None = None
    classifier_latency_ms: int | None = None
    # Raw classifier verdict about ANOTHER person (about_self false); used
    # only to choose third-party guidance, never to lower the user's level.
    classifier_other_person_risk: RiskLevel | None = None
    # Tier 1: level "possible" that comes ONLY from a classifier verdict marked
    # vague_only (the lexical screen found nothing). Answered normally plus a
    # gentle safety question instead of the safety-only reply.
    check_in: bool = False


def _split_clauses(text: str) -> list[list[_Token]]:
    normalized = _APOSTROPHE_RE.sub(" ", unicodedata.normalize("NFC", text))
    clauses: list[list[_Token]] = []
    for chunk in _CLAUSE_SPLIT_RE.split(normalized):
        tokens = _tokenize(chunk)
        current: list[_Token] = []
        index = 0
        while index < len(tokens):
            conjunction = next(
                (p for p in _conjunction_phrases() if _phrase_at(tokens, index, p)),
                None,
            )
            if conjunction is not None:
                if current:
                    clauses.append(current)
                current = []
                index += len(conjunction)
                continue
            current.append(tokens[index])
            index += 1
        if current:
            clauses.append(current)
    return clauses


def _is_negated(tokens: Sequence[_Token], start: int, gaps: tuple[int, ...]) -> bool:
    gap_set = set(gaps)
    for phrase in _negator_phrases():
        for index in range(len(tokens)):
            if not _phrase_at(tokens, index, phrase):
                continue
            last = index + len(phrase) - 1
            if start - NEGATION_WINDOW <= last <= start - 1:
                return True
            if index in gap_set:
                return True
    return False


def _clause_matches(
    tokens: Sequence[_Token], patterns: tuple[_Pattern, ...]
) -> list[RiskMatch]:
    found: list[RiskMatch] = []
    for pattern in patterns:
        for start in range(len(tokens)):
            ends = list(_match_from(pattern.slots, tokens, start, 0, ()))
            if not ends:
                continue
            end, gaps = max(ends, key=lambda item: item[0])
            found.append(
                RiskMatch(
                    pattern=pattern.source,
                    kind=pattern.kind,
                    start=start,
                    end=end,
                    negated=(
                        pattern.kind != "method"
                        and _is_negated(tokens, start, gaps)
                    ),
                )
            )
    kept = [
        match for match in found
        if not any(
            other.start <= match.start
            and other.end >= match.end
            and (other.end - other.start) > (match.end - match.start)
            for other in found
        )
    ]
    # A negation that covers a phrase also covers a phrase that starts inside
    # it: in "không có ý nghĩ tự làm hại mình", "tự làm hại mình" overlaps the
    # negated "ý nghĩ tự làm hại". Method matches are never negated.
    propagated = []
    for match in kept:
        if (
            not match.negated
            and match.kind != "method"
            and any(
                other.negated and other.start < match.start < other.end
                for other in kept
            )
        ):
            match = RiskMatch(
                pattern=match.pattern,
                kind=match.kind,
                start=match.start,
                end=match.end,
                negated=True,
            )
        propagated.append(match)
    return propagated


def assess_risk(message: str, *, safety_followup: bool = False) -> RiskAssessment:
    """Return the highest risk level found in any clause of ``message``.

    ``safety_followup=True`` adds FOLLOWUP_LEXICON: phrases that are risk
    signals only as a reply to an open safety question.
    """

    if not isinstance(message, str):
        raise TypeError("message must be a string.")
    patterns = _compiled_followup_lexicon() if safety_followup else _compiled_lexicon()
    matches: list[RiskMatch] = []
    for clause in _split_clauses(message):
        matches.extend(_clause_matches(clause, patterns))
    # Chat abbreviations ("ko mún sống"): the expanded text can only ADD
    # matches; the original text's matches are always kept (2026-12-10).
    from ai_healthcare.services.teencode import normalize_teencode

    expanded = normalize_teencode(message)
    if expanded != message:
        for clause in _split_clauses(expanded):
            matches.extend(_clause_matches(clause, patterns))
    level: RiskLevel = "none"
    for match in matches:
        level = max_level(level, match.level)
    act_reported = any(m.kind == "act" and not m.negated for m in matches)
    return RiskAssessment(
        level=level,
        act_reported=act_reported,
        matches=tuple(matches),
        lexical_level=level,
    )


# ------------------------------------------------------- third-party subjects


@lru_cache(maxsize=1)
def _third_party_phrases() -> tuple[tuple[_Token, ...], ...]:
    return tuple(_phrase(item) for item in THIRD_PARTY_SUBJECTS)


def _clause_has_third_party(tokens: Sequence[_Token]) -> bool:
    return any(
        _phrase_at(tokens, index, phrase)
        for phrase in _third_party_phrases()
        for index in range(len(tokens))
    )


def risk_only_about_third_party(message: str) -> bool:
    """True when an explicit third-party subject is present and EVERY clause
    that carries a (non-negated) risk match also names that third party.

    A clause with risk language but no third-party subject ("và chính mình
    cũng thấy chán sống") means the writer may be at risk: return False.
    """
    clauses = _split_clauses(message)
    if not any(_clause_has_third_party(c) for c in clauses):
        return False
    for clause in clauses:
        risky = [m for m in _clause_matches(clause, _compiled_lexicon()) if m.level != "none"]
        if risky and not _clause_has_third_party(clause):
            return False
    return True


# ------------------------------------------------------ safety-question replies

ReplyKind = Literal["affirmative", "negative", "other"]


def classify_safety_reply(message: str) -> ReplyKind:
    """Classify a reply to a yes/no safety question where 'yes' means risk.

    A negator among the first three tokens wins ("dạ không" is a no).
    Callers must screen the reply for risk language first: "không, nhưng
    tôi vừa uống quá liều" is escalated by the screen, not de-escalated here.
    """

    tokens = _tokenize(_APOSTROPHE_RE.sub(" ", unicodedata.normalize("NFC", message)))
    if not tokens:
        return "other"
    head = tokens[:3]
    for phrase in (_phrase(item) for item in NEGATIVE_REPLIES):
        if any(_phrase_at(head, index, phrase) for index in range(len(head))):
            return "negative"
    for phrase in (_phrase(item) for item in AFFIRMATIVE_REPLIES):
        if _phrase_at(tokens, 0, phrase):
            return "affirmative"
    return "other"
