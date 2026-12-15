import pytest
from ai_healthcare.evaluation.benchmarks.cadec_v2 import (
    GoldMention,
    TextSegment,
)

from scripts.evaluate_cadec_v2 import (
    aggregate_document_metrics,
    deduplicate_gold_spans,
    map_gold_spans_to_agent_input,
    resolve_production_text_offset,
)
def test_offsets_from_different_documents_must_not_match():
    rows = [
        {
            "document_id": "DOC-A",
            "gold_spans": [
                {
                    "start_char": 10,
                    "end_char": 14,
                    "text": "pain",
                }
            ],
            "predictions": [],
        },
        {
            "document_id": "DOC-B",
            "gold_spans": [],
            "predictions": [
                {
                    "text": "pain",
                    "start_char": 10,
                    "end_char": 14,
                    "offset_valid": True,
                }
            ],
        },
    ]

    result = aggregate_document_metrics(rows)

    assert result["tp"] == 0
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["gold"] == 1
    assert result["predicted"] == 1
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


def test_duplicate_predictions_are_still_false_positives():
    prediction = {
        "text": "headache",
        "start_char": 20,
        "end_char": 28,
        "offset_valid": True,
    }

    rows = [
        {
            "document_id": "DOC-C",
            "gold_spans": [
                {
                    "start_char": 20,
                    "end_char": 28,
                    "text": "headache",
                }
            ],
            "predictions": [prediction, prediction],
        }
    ]

    result = aggregate_document_metrics(rows)

    assert result["tp"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 0
def test_deduplicates_same_offsets_with_different_labels():
    mentions = (
        GoldMention(
            annotation_id="T1",
            label="Symptom",
            segments=(TextSegment(10, 14, "pain"),),
            annotation_line=1,
            annotated_surface="pain",
        ),
        GoldMention(
            annotation_id="T2",
            label="ADR",
            segments=(TextSegment(10, 14, "pain"),),
            annotation_line=2,
            annotated_surface="pain",
        ),
    )

    result = deduplicate_gold_spans(mentions)

    assert len(result) == 1
    assert result[0]["start_char"] == 10
    assert result[0]["end_char"] == 14
    assert result[0]["text"] == "pain"
    assert result[0]["labels"] == ["ADR", "Symptom"]
    assert result[0]["annotation_ids"] == ["T1", "T2"]


def test_preserves_same_surface_at_different_offsets():
    mentions = (
        GoldMention(
            annotation_id="T1",
            label="Symptom",
            segments=(TextSegment(0, 4, "pain"),),
            annotation_line=1,
            annotated_surface="pain",
        ),
        GoldMention(
            annotation_id="T2",
            label="ADR",
            segments=(TextSegment(5, 9, "pain"),),
            annotation_line=2,
            annotated_surface="pain",
        ),
    )

    result = deduplicate_gold_spans(mentions)

    assert len(result) == 2
    assert [
        (item["start_char"], item["end_char"])
        for item in result
    ] == [(0, 4), (5, 9)]


def test_rejects_discontinuous_gold_mentions():
    mentions = (
        GoldMention(
            annotation_id="T1",
            label="Symptom",
            segments=(
                TextSegment(0, 4, "pain"),
                TextSegment(10, 15, "again"),
            ),
            annotation_line=1,
            annotated_surface="pain again",
        ),
    )

    with pytest.raises(
        ValueError,
        match="discontinuous Gold mention",
    ):
        deduplicate_gold_spans(mentions)
def test_gold_offsets_map_to_stripped_agent_input():
    source = "  chest pain reported \r\n"

    gold = [
        {
            "start_char": 2,
            "end_char": 12,
            "text": "chest pain",
            "labels": ["Symptom"],
            "annotation_ids": ["T1"],
        }
    ]

    agent_source, mapped = map_gold_spans_to_agent_input(
        source,
        gold,
    )

    assert agent_source == "chest pain reported"
    assert mapped[0]["start_char"] == 0
    assert mapped[0]["end_char"] == 10
    assert agent_source[
        mapped[0]["start_char"]:mapped[0]["end_char"]
    ] == "chest pain"


def test_gold_mapping_rejects_invalid_source_span():
    source = "chest pain"

    gold = [
        {
            "start_char": 20,
            "end_char": 24,
            "text": "pain",
            "labels": ["Symptom"],
            "annotation_ids": ["T1"],
        }
    ]

    with pytest.raises(ValueError, match="cannot be mapped"):
        map_gold_spans_to_agent_input(source, gold)


def test_production_span_resolves_unique_exact_text():
    source = "I experienced chest pain yesterday."

    result = resolve_production_text_offset(
        "chest pain",
        source,
    )

    assert result["resolved"] is True
    assert result["resolution_status"] == "unique_exact_text"
    assert source[
        result["start_char"]:result["end_char"]
    ] == "chest pain"


def test_production_span_rejects_ambiguous_repeated_text():
    source = "Pain occurred yesterday. Pain returned today."

    result = resolve_production_text_offset(
        "Pain",
        source,
    )

    assert result["resolved"] is False
    assert result["resolution_status"] == "ambiguous_repeated_text"
    assert result["start_char"] is None
    assert result["occurrence_count"] == 2