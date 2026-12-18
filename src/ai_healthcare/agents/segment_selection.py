"""Lever E (contract data/evaluation/latency_frame_v2_contract_v1.json): the Medical
RAG generator selects numbered evidence segments instead of copying quotes and
writing English text; the code copies the segments (verbatim by construction)
and shows their Vietnamese translation from an offline cache.

Segments are split exactly like scripts/build_translation_cache.py, so a
segment's cache key is the same at build time and at answer time.

Deterministic repairs of the selection (probe 2026-12-14):
- numbers that are not offered are ignored;
- question headings ("Who is at risk for X?") and "Also called" lines are never shown;
- a "when to see a doctor" claim that does not send the reader to care
  moves to "more info";
- a segment selected twice is kept only where it appears first (frame order);
- a sentence opening with a back-reference ("But", "As a result", "This")
  gets the sentence before it prepended;
- a list item selected without its lead gets the lead prepended; a lead
  selected without any of its items is dropped.

Self-contained claims (step B1, 2026-12-19): a shown claim never points at text
that is not shown with it.
- a sentence with a strong back-reference anywhere ("any one of them", "these
  signs", "listed above", "such cases") gets up to two sentences before it
  prepended; when none can be (first sentence, a list item or a heading
  before it) the sentence is dropped;
- after translation, a segment whose Vietnamese points back ("nêu trên", "kể
  trên", "trên đây"…) is dropped: the offline translator resolved such
  pronouns wrongly ("them" = organs became "các nguyên nhân đã nêu trên");
- a segment whose Vietnamese points forward ("sau đây", "dưới đây") is kept
  only as a list lead shown with its items;
- context prepended only for a dropped sentence is dropped with it.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field

SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")  # same as scripts/build_translation_cache.py
MIN_CHARS = 3
_BULLET = re.compile(r"^\s*[-•*–]\s+")
# Openers that refer back to the previous sentence.
_DEPENDENT = re.compile(r"^(But|However|As a result|Also|This|These|That|Those|It|They|So|Therefore|"
                        r"In addition|Instead|Otherwise|Even so)\b")
# Strong back-references anywhere in a sentence: without the sentence before,
# the reader cannot know what they point at.
_STRONG_BACKREF = re.compile(
    r"\b(?:these|those|them)\b|\b(?:listed|mentioned|described|shown) above\b|\babove\b(?=[\s,.;:]*$)"
    r"|\bthe above\b|\baforementioned\b|\bsuch\b(?! as\b| a\b| an\b)", re.IGNORECASE)
_MAX_CONTEXT_SENTENCES = 2
# Vietnamese markers (measured on the cache 2026-12-19: 169 of 57,167 segments).
_VI_BACKWARD = re.compile(
    r"(?:nêu|kể|nói|đề cập|liệt kê|trình bày)(?: ở)? trên(?!\s+(?:da|bề|mặt|cơ thể)\b)|trên đây|như trên"
    r"|ở trên(?=\s*[.,;:!?)]|\s*$)", re.IGNORECASE)
_VI_FORWARD = re.compile(r"sau đây|dưới đây", re.IGNORECASE)

SectionKey = Literal["direct_answer", "what_to_do", "when_to_see_doctor", "causes", "doctor_care", "more_info"]
# Frame v2 (user decision 2026-12-14), in display order.
FRAME_V2 = (
    ("direct_answer", "Trả lời ngắn gọn"),
    ("what_to_do", "Nên làm gì"),
    ("when_to_see_doctor", "Khi nào cần đi khám"),
    ("causes", "Nguyên nhân có thể"),
    ("doctor_care", "Bác sĩ có thể làm gì"),
    ("more_info", "Thông tin thêm"),
)
FRAME_V2_KEYS = tuple(k for k, _ in FRAME_V2)
FRAME_V2_HEADINGS = tuple(h for _, h in FRAME_V2)
HEADING = dict(FRAME_V2)


class SelectedClaim(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    section: SectionKey
    # Integers only: with strings the generator copied the sentence text (probe 2026-12-14).
    segments: tuple[int, ...] = Field(min_length=1, max_length=4)


class SelectionGeneration(BaseModel):
    """LLM-facing JSON contract of prompt v12."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["answered", "insufficient_evidence", "conflicting_evidence"]
    claims: tuple[SelectedClaim, ...] = Field(default=(), max_length=14)
    reason: str | None = Field(default=None, max_length=1000)


@dataclass(frozen=True)
class Segment:
    number: int
    evidence_id: str
    text: str
    bullet: bool
    lead: bool
    lead_number: int | None  # the list lead this bullet item belongs to


@dataclass
class NumberedEvidence:
    payload: list[dict[str, Any]] = field(default_factory=list)
    segments: dict[int, Segment] = field(default_factory=dict)


def split_segments(text: str) -> list[str]:
    return [s.strip() for s in SPLIT.split(text or "") if len(s.strip()) >= MIN_CHARS]


def cache_key(segment: str) -> str:
    return hashlib.sha256(segment.encode("utf-8")).hexdigest()


def number_segments(evidence: Sequence[Any]) -> NumberedEvidence:
    """Numbered segments of every evidence item, numbered 1..n across items."""
    out = NumberedEvidence()
    n = 0
    for item in evidence:
        lines, lead = [], None
        for text in split_segments(item.excerpt):
            n += 1
            bullet = bool(_BULLET.match(text))
            is_lead = not bullet and text.rstrip().endswith(":")
            if is_lead:
                lead = n
            elif not bullet:
                lead = None  # a plain sentence ends the list
            out.segments[n] = Segment(n, item.evidence_id, text, bullet, is_lead, lead if bullet else None)
            lines.append(f"{n}: {text}")
        out.payload.append({"evidence_id": item.evidence_id, "title": item.title,
                            "section_title": item.section_title, "segments": lines})
    return out


@dataclass(frozen=True)
class AssembledClaim:
    section: str  # key of FRAME_V2
    segments: tuple[Segment, ...]
    # (context segment, sentence it was prepended for): dropped together.
    context_for: tuple[tuple[int, int], ...] = ()


def _question_heading(segment: Segment) -> bool:
    # Also page metadata ("Also called: ..."), never an answer (dev E3, 2026-12-15).
    return segment.text.rstrip().endswith("?") or segment.text.lower().startswith("also called")


# "When to see a doctor" only for text that sends the reader to care (dev E3:
# the generator filled it with diagnosis and complication sentences).
_CARE_CUE = re.compile(
    r"\b(call|see|contact|visit|talk (to|with)|tell|ask|check with)\b.{0,60}"
    r"\b(doctor|provider|health care|healthcare|nurse|pharmacist|911|emergency|specialist|dentist)"
    r"|\b(get|seek|need|go for)\b.{0,30}\b(medical|emergency|immediate|urgent) (help|care|attention|treatment)"
    r"|\b(right away|immediately|emergency room|urgent care|call 911)\b", re.IGNORECASE)


def _sends_to_care(claim: "AssembledClaim") -> bool:
    return bool(_CARE_CUE.search(" ".join(s.text for s in claim.segments)))


def assemble(generation: SelectionGeneration, numbered: NumberedEvidence) -> list[AssembledClaim]:
    """Frame order, valid numbers only, no repeats, list leads attached."""
    order = {key: i for i, key in enumerate(FRAME_V2_KEYS)}
    claims = sorted(generation.claims, key=lambda c: order[c.section])  # stable
    used: set[int] = set()
    out: list[AssembledClaim] = []
    for claim in claims:
        picked = [numbered.segments[n] for n in dict.fromkeys(claim.segments)
                  if n in numbered.segments and n not in used and not _question_heading(numbered.segments[n])]
        numbers = {s.number for s in picked}
        context_for: list[tuple[int, int]] = []
        # A sentence that refers back ("But ...", "As a result, ...") needs the
        # sentence before it in the same item (dev E1, 2026-12-15); a strong
        # back-reference ("any one of them") may need two, or is dropped (B1).
        for seg in list(picked):
            strong = not seg.bullet and bool(_STRONG_BACKREF.search(seg.text))
            if not strong and not (_DEPENDENT.match(seg.text) and not seg.bullet):
                continue
            context = _context_before(seg, numbered, numbers, used, strong)
            if context is None:
                if strong:
                    picked.remove(seg)
                    numbers.discard(seg.number)
                continue
            for prev in context:
                if prev.number not in numbers:
                    picked.append(prev)
                    numbers.add(prev.number)
                    context_for.append((prev.number, seg.number))
        # A list item needs its lead: prepend it unless it is already shown.
        for seg in list(picked):
            if seg.bullet and seg.lead_number and seg.lead_number not in numbers and seg.lead_number not in used:
                lead = numbered.segments[seg.lead_number]
                picked.append(lead)
                numbers.add(lead.number)
        # A lead without any of its items says nothing.
        picked = [s for s in picked if not s.lead or any(o.lead_number == s.number for o in picked)]
        picked.sort(key=lambda s: s.number)
        if not picked:
            continue
        used.update(s.number for s in picked)
        assembled = AssembledClaim(claim.section, tuple(picked), tuple(context_for))
        if claim.section == "when_to_see_doctor" and not _sends_to_care(assembled):
            assembled = AssembledClaim("more_info", assembled.segments, assembled.context_for)
        out.append(assembled)
    return sorted(out, key=lambda c: order[c.section])  # stable: a moved claim goes to its new place


def _context_before(seg: Segment, numbered: NumberedEvidence, numbers: set[int], used: set[int],
                    strong: bool) -> list[Segment] | None:
    """Sentences to prepend for a back-reference, or None when none can be.

    The sentence before is enough unless it is itself a strong back-reference
    or opens with a dependent word; then one more (at most two in all)."""
    out: list[Segment] = []
    number = seg.number
    for _ in range(_MAX_CONTEXT_SENTENCES if strong else 1):
        prev = numbered.segments.get(number - 1)
        if prev is None or prev.evidence_id != seg.evidence_id or prev.bullet or prev.lead \
                or _question_heading(prev) or (prev.number in used and prev.number not in numbers):
            break
        out.append(prev)
        number = prev.number
        if not (_STRONG_BACKREF.search(prev.text) or _DEPENDENT.match(prev.text)):
            return out
    if not out:
        return None
    # The earliest sentence still points back: the context is incomplete.
    if strong and (_STRONG_BACKREF.search(out[-1].text) or _DEPENDENT.match(out[-1].text)):
        return None
    return out


def _with_leads_complete(segments: list[Segment]) -> list[Segment]:
    return [s for s in segments if not s.lead or any(o.lead_number == s.number for o in segments)]


def keep_translated(claim: AssembledClaim, vi: dict[int, str]) -> AssembledClaim | None:
    """The claim without segments that have no Vietnamese text (a lead left
    without items is dropped too); None when nothing remains."""
    picked = _with_leads_complete([s for s in claim.segments if s.number in vi])
    kept = {s.number for s in picked}
    context = tuple(p for p in claim.context_for if p[0] in kept and p[1] in kept)
    return AssembledClaim(claim.section, tuple(picked), context) if picked else None


def self_contained(claim: AssembledClaim, vi: dict[int, str]) -> tuple[AssembledClaim | None, int]:
    """Step B1: drop segments whose Vietnamese points at text that is not shown,
    and context that was prepended only for them. Returns (claim or None,
    number of segments dropped)."""
    numbers = {s.number for s in claim.segments}
    drop: set[int] = set()
    for seg in claim.segments:
        text = vi.get(seg.number, "")
        if _VI_BACKWARD.search(text):
            drop.add(seg.number)
        elif _VI_FORWARD.search(text):
            items = [o for o in claim.segments if o.lead_number == seg.number]
            if not (seg.lead and items):
                drop.add(seg.number)
    if not drop:
        return claim, 0
    for context, dependent in claim.context_for:
        if dependent in drop:
            others = [d for c, d in claim.context_for if c == context and d not in drop]
            if not others:
                drop.add(context)
    picked = _with_leads_complete([s for s in claim.segments if s.number not in drop])
    # Items whose lead was dropped have nothing to hang on.
    picked = [s for s in picked if not (s.bullet and s.lead_number in drop)]
    removed = len(numbers) - len(picked)
    if not picked:
        return None, removed
    kept = {s.number for s in picked}
    context = tuple(p for p in claim.context_for if p[0] in kept and p[1] in kept)
    return AssembledClaim(claim.section, tuple(picked), context), removed


def _strip_bullet(text: str) -> str:
    return _BULLET.sub("", text).strip()


def quotes_for(claim: AssembledClaim) -> tuple[str, ...]:
    """Verbatim quotes of a claim: a lead and its items become one quote in the
    "lead - item - item" form accepted by list_quote_verified; other segments
    are one quote each."""
    quotes: list[str] = []
    current: list[str] | None = None
    for seg in claim.segments:
        if seg.lead:
            current = [seg.text]
            quotes.append("")
        elif seg.bullet and current is not None and seg.lead_number is not None:
            current.append("- " + _strip_bullet(seg.text))
            quotes[-1] = " ".join(current)
        else:
            current = None
            quotes.append(seg.text)
    return tuple(q for q in quotes if q)


def vietnamese_text(claim: AssembledClaim, vi: dict[int, str]) -> str:
    """Display text: sentences joined; a lead followed by its items as one sentence."""
    parts: list[str] = []
    items: list[str] = []
    lead: str | None = None

    def flush() -> None:
        nonlocal lead, items
        if lead is not None or items:
            body = "; ".join(i.rstrip(" .;") for i in items)
            parts.append(f"{lead.rstrip()} {body}." if lead else f"{body}.")
        lead, items = None, []

    for seg in claim.segments:
        text = _strip_bullet(vi[seg.number])
        if seg.lead:
            flush()
            lead = text if text.endswith(":") else text.rstrip(" .") + ":"
        elif seg.bullet:
            items.append(text)
        else:
            flush()
            parts.append(text)
    flush()
    return " ".join(p for p in parts if p).strip()


class TranslationCache:
    """Read-only view of the offline cache built by scripts/build_translation_cache.py."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"translation cache not found: {self.path}")
        uri = f"file:{self.path.as_posix()}?mode=ro"
        # Read-only; the web server runs every turn on one worker thread.
        self._db = sqlite3.connect(uri, uri=True, check_same_thread=False)

    def lookup(self, segment: str) -> tuple[bool, str | None]:
        """(found, vietnamese). A segment cached as failed is found with None."""
        row = self._db.execute("SELECT vi, status FROM segment WHERE key = ?", (cache_key(segment),)).fetchone()
        if row is None:
            return False, None
        return True, (row[0] if row[1] == "ok" and row[0] else None)

    def close(self) -> None:
        self._db.close()


class SegmentTranslator:
    """Vietnamese for segments: the offline cache first; a segment missing from the
    cache is translated live (today's path); a segment that failed offline is
    not retried live (it failed the glossary check once already)."""

    def __init__(self, cache: TranslationCache, live: Any = None) -> None:
        self.cache = cache
        self.live = live
        self.last_counts: dict[str, int] = {}

    def translate(self, segments: Sequence[Segment]) -> dict[int, str]:
        counts = {"cache_hit": 0, "cache_failed": 0, "live": 0, "live_failed": 0}
        out: dict[int, str] = {}
        for seg in segments:
            found, text = self.cache.lookup(seg.text)
            if found:
                counts["cache_hit" if text else "cache_failed"] += 1
            elif self.live is not None:
                text = self.live.translate(seg.text).text
                counts["live" if text else "live_failed"] += 1
            if text:
                out[seg.number] = text
        self.last_counts = counts
        return out
