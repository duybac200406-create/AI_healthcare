import json
import textwrap
from pathlib import Path

import pytest
from hypothesis import given, strategies as st

from ai_healthcare.ingestion.medquad import (
    HEADING_MAX_CHARS,
    MedQuADParseError,
    build_content,
    clean_answer_lines,
    normalize_question,
    parse_topic,
    slugify,
)
from ai_healthcare.ingestion.normalizer import normalize_document
from ai_healthcare.ingestion.structured_chunker import chunk_document_structured
from ai_healthcare.schemas.document import MedicalDocument

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "samples" / "medquad_niddk_digestive_v1"
MANIFEST = REPO / "data" / "manifests" / "medquad_niddk_digestive_v1.json"


def _xml(tmp_path, questions, *, url="http://example.org/health-topics/digestive-diseases/x/p.aspx"):
    pairs = "".join(
        f'<QAPair pid="{i}"><Question qid="{i}" qtype="{qtype}">{question}</Question>'
        f"<Answer>{answer}</Answer></QAPair>"
        for i, (qtype, question, answer) in enumerate(questions, 1)
    )
    path = tmp_path / "0000001.xml"
    path.write_text(
        f'<Document id="1" source="X" url="{url}"><Focus>Topic Alpha</Focus>'
        f"<QAPairs>{pairs}</QAPairs></Document>",
        encoding="utf-8",
    )
    return path


def test_question_spacing_before_the_question_mark_is_normalised():
    assert normalize_question("What is (are) Topic Alpha ?") == "What is (are) Topic Alpha?"
    assert normalize_question("  Why   does it  happen  ? ") == "Why does it happen?"


def test_inline_bullets_become_separate_lines():
    answer = "Lead in sentence:\n  \n- first item.  - second item.  - third item"
    assert clean_answer_lines(answer) == [
        "Lead in sentence:",
        "- first item.",
        "- second item.",
        "- third item",
    ]


@given(st.text())
def test_cleaned_lines_are_never_blank_or_padded(text):
    for line in clean_answer_lines(text):
        assert line and line == line.strip()
        assert "  " not in line


def test_topic_is_converted_to_heading_structured_content(tmp_path):
    path = _xml(
        tmp_path,
        [
            ("information", "What is (are) Topic Alpha ?", "Alpha is a placeholder."),
            ("causes", "What causes Topic Alpha ?", "Items:\n- one  - two"),
            ("considerations", "What to do for Topic Alpha ?", "Summary only."),
            ("symptoms", "What are the symptoms of Topic Alpha ?", "   "),
        ],
    )
    topic = parse_topic(path)
    assert topic.category == "digestive-diseases" and topic.focus == "Topic Alpha"

    content, qtypes = build_content(topic, excluded_qtypes=frozenset({"considerations"}))
    assert qtypes == ("information", "causes")
    assert content.split("\n") == [
        "What is (are) Topic Alpha?",
        "Alpha is a placeholder.",
        "What causes Topic Alpha?",
        "Items:",
        "- one",
        "- two",
    ]


def test_over_long_heading_is_rejected_not_silently_truncated(tmp_path):
    long_question = "Why " + "x" * (HEADING_MAX_CHARS + 5) + " ?"
    topic = parse_topic(_xml(tmp_path, [("information", long_question, "Answer text.")]))
    with pytest.raises(MedQuADParseError):
        build_content(topic)


def test_broken_file_is_reported(tmp_path):
    bad = tmp_path / "bad.xml"
    bad.write_text("<Document", encoding="utf-8")
    with pytest.raises(MedQuADParseError):
        parse_topic(bad)


@given(st.text(max_size=200))
def test_slugs_are_safe_identifiers(text):
    slug = slugify(text)
    assert slug and all(c.islower() and c.isascii() or c.isdigit() or c == "_" for c in slug)


# ---- the generated snapshot committed in the repository ---------------------

def _snapshot():
    return sorted(DATA.glob("*.json"))


def test_snapshot_matches_its_manifest():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    ids = {s["document_id"] for s in manifest["sources"]}
    files = {p.stem for p in _snapshot()}
    assert ids == files and len(ids) == 36
    assert manifest["license"] == "CC BY 4.0"
    assert manifest["dataset_commit"]
    assert "considerations" in manifest["selection_rules"]["excluded_question_types"]


@pytest.mark.parametrize("path", _snapshot(), ids=lambda p: p.stem[len("doc_medquad_niddk_"):])
def test_every_snapshot_document_is_valid_and_chunks_completely(path):
    doc = normalize_document(
        MedicalDocument.model_validate(json.loads(path.read_text(encoding="utf-8")))
    )
    assert doc.source_type == "other" and "CC BY 4.0" in doc.license
    lines = doc.content.split("\n")
    assert lines[0].endswith("?"), "a document must open with a question heading"

    chunks = chunk_document_structured(doc, max_chars=1200)
    assert chunks[0].start_char == 0 and chunks[-1].end_char == len(doc.content)
    assert all(c.content == doc.content[c.start_char : c.end_char] for c in chunks)
    assert all(len(c.content) <= 1200 for c in chunks)


NHLBI_DATA = REPO / "data" / "samples" / "medquad_nhlbi_v1"
NHLBI_MANIFEST = REPO / "data" / "manifests" / "medquad_nhlbi_v1.json"


def test_nhlbi_snapshot_matches_its_manifest():
    manifest = json.loads(NHLBI_MANIFEST.read_text(encoding="utf-8"))
    ids = {s["document_id"] for s in manifest["sources"]}
    assert ids == {p.stem for p in NHLBI_DATA.glob("*.json")} and len(ids) == 88
    assert manifest["license"] == "CC BY 4.0" and manifest["dataset_commit"]
    domains = {s["medical_domain"] for s in manifest["sources"]}
    assert domains <= {"cardiovascular", "respiratory", "neurology", "endocrine_metabolic", "other"}


@pytest.mark.parametrize(
    "path", sorted(NHLBI_DATA.glob("*.json")), ids=lambda p: p.stem[len("doc_medquad_nhlbi_"):]
)
def test_every_nhlbi_document_is_valid_and_chunks_completely(path):
    doc = normalize_document(
        MedicalDocument.model_validate(json.loads(path.read_text(encoding="utf-8")))
    )
    assert doc.source_name.startswith("NHLBI") and "CC BY 4.0" in doc.license
    assert doc.content.split("\n")[0].endswith("?")
    chunks = chunk_document_structured(doc, max_chars=1200)
    assert chunks[0].start_char == 0 and chunks[-1].end_char == len(doc.content)
    assert all(c.content == doc.content[c.start_char : c.end_char] for c in chunks)
    assert all(len(c.content) <= 1200 for c in chunks)
