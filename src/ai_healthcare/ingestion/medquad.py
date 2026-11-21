"""Convert MedQuAD (CC BY 4.0) topic files into heading-structured documents.

MedQuAD (Ben Abacha & Demner-Fushman, BMC Bioinformatics 2019) stores NIH
patient-information pages as question/answer pairs. This module turns one
topic file into plain text where every question becomes a heading line
(ending in "?") followed by its answer lines, which is exactly the structure
the structure-aware chunker keeps together.

Deterministic cleaning only: whitespace collapsing, bullet splitting and
heading normalization. Medical wording is never edited. Known limitation of
the source data: some words are joined where the original dataset removed a
dash (for example "motilitythe"); these cannot be repaired reliably and are
left as they are.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

HEADING_MAX_CHARS = 120

_BULLET_SPLIT = re.compile(r"\s{2,}-\s+")
_SPACES = re.compile(r"[ \t\u00a0]+")
_SLUG_CLEAN = re.compile(r"[^a-z0-9]+")


class MedQuADParseError(ValueError):
    """Raised when a topic file does not have the expected structure."""


@dataclass(frozen=True)
class QAItem:
    qtype: str
    question: str
    answer: str


@dataclass(frozen=True)
class Topic:
    focus: str
    url: str
    source_file: str
    category: str
    qa_items: tuple[QAItem, ...]


def normalize_question(question: str) -> str:
    text = _SPACES.sub(" ", " ".join(question.split())).strip()
    return re.sub(r"\s+\?$", "?", text)


def clean_answer_lines(answer: str) -> list[str]:
    """Split an answer into paragraph and "- " bullet lines."""

    lines: list[str] = []
    for raw in answer.replace("\r", "").split("\n"):
        line = raw.strip()
        if not line:
            continue
        pieces = _BULLET_SPLIT.split(line)
        for index, piece in enumerate(pieces):
            piece = _SPACES.sub(" ", piece).strip()
            if not piece:
                continue
            if index > 0 and not piece.startswith("- "):
                piece = f"- {piece}"
            lines.append(piece)
    return lines


def slugify(text: str, *, max_len: int = 80) -> str:
    slug = _SLUG_CLEAN.sub("_", text.casefold()).strip("_")
    return slug[:max_len].rstrip("_") or "topic"


def parse_topic(path: Path) -> Topic:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise MedQuADParseError(f"Cannot parse {path.name}.") from exc

    focus_node = root.find("Focus")
    focus = " ".join((focus_node.text or "").split()) if focus_node is not None else ""
    url = root.attrib.get("url", "").strip()
    if not focus or not url:
        raise MedQuADParseError(f"{path.name} lacks a Focus or url.")

    category_match = re.search(r"health-topics/([^/]+)/", url)
    category = category_match.group(1) if category_match else ""

    items: list[QAItem] = []
    for pair in root.iter("QAPair"):
        question = pair.find("Question")
        answer = pair.find("Answer")
        if question is None or answer is None:
            continue
        items.append(
            QAItem(
                qtype=question.attrib.get("qtype", "").strip(),
                question=normalize_question(question.text or ""),
                answer=answer.text or "",
            )
        )
    return Topic(
        focus=focus,
        url=url,
        source_file=path.name,
        category=category,
        qa_items=tuple(items),
    )


def build_content(
    topic: Topic, *, excluded_qtypes: frozenset[str] = frozenset()
) -> tuple[str, tuple[str, ...]]:
    """Return (content, included_qtypes). Empty answers are skipped."""

    blocks: list[str] = []
    qtypes: list[str] = []
    for item in topic.qa_items:
        if item.qtype in excluded_qtypes:
            continue
        lines = clean_answer_lines(item.answer)
        if not lines or not item.question:
            continue
        if len(item.question) > HEADING_MAX_CHARS:
            raise MedQuADParseError(
                f"Heading longer than {HEADING_MAX_CHARS} characters in "
                f"{topic.source_file}."
            )
        blocks.append("\n".join([item.question, *lines]))
        qtypes.append(item.qtype)
    return "\n".join(blocks), tuple(qtypes)
