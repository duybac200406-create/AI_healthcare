"""Convert the NIDDK digestive-diseases subset of MedQuAD into source documents.

MedQuAD: https://github.com/abachaa/MedQuAD  (CC BY 4.0)
  Ben Abacha A, Demner-Fushman D. A Question-Entailment Approach to Question
  Answering. BMC Bioinformatics 2019. Content originates from NIDDK/NIH pages.

Reads a LOCAL clone of MedQuAD (no network) and writes one MedicalDocument JSON
per topic plus a manifest with provenance and the exact selection rules.

Selection rules (all mechanical, none medical):
  * folder 5_NIDDK_QA, topic URL category "digestive-diseases";
  * topics whose title marks a clinician audience ("For Health Care
    Professionals") are excluded;
  * question type "considerations" is excluded because it only restates the
    page's key points and would duplicate earlier answers.

Usage (PowerShell, repository root):
    git clone --depth 1 https://github.com/abachaa/MedQuAD.git D:\\datasets\\MedQuAD
    python scripts/capture_medquad_subset.py --medquad-dir D:\\datasets\\MedQuAD
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_healthcare.ingestion.medquad import (  # noqa: E402
    MedQuADParseError,
    build_content,
    parse_topic,
    slugify,
)
from ai_healthcare.schemas.document import MedicalDocument  # noqa: E402

SET_NAME = "medquad_niddk_digestive_v1"
OUTPUT_DIR = ROOT / "data" / "samples" / SET_NAME
MANIFEST_PATH = ROOT / "data" / "manifests" / f"{SET_NAME}.json"

SOURCE_SUBDIR = "5_NIDDK_QA"
URL_CATEGORY = "digestive-diseases"
EXCLUDED_TITLE_FRAGMENT = "For Health Care Professionals"
EXCLUDED_QTYPES = frozenset({"considerations"})

SOURCE_NAME = "NIDDK, National Institutes of Health (via MedQuAD)"
LICENSE = (
    "CC BY 4.0 (MedQuAD, Ben Abacha & Demner-Fushman 2019); "
    "content by NIDDK/NIH; attribution required."
)
ATTRIBUTION = (
    "Ben Abacha A, Demner-Fushman D. A Question-Entailment Approach to "
    "Question Answering. BMC Bioinformatics 20, 511 (2019). "
    "Dataset licensed CC BY 4.0; underlying content from NIDDK, NIH."
)


def _git_commit(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--medquad-dir", type=Path, required=True)
    parser.add_argument("--refresh", action="store_true",
                        help="Replace an existing snapshot directory.")
    args = parser.parse_args()

    source_dir = args.medquad_dir / SOURCE_SUBDIR
    if not source_dir.is_dir():
        print(f"Not found: {source_dir}", file=sys.stderr)
        return 1
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()) and not args.refresh:
        print(f"{OUTPUT_DIR} already has files. Use --refresh to replace them.",
              file=sys.stderr)
        return 1

    retrieved_at = datetime.now(timezone.utc)
    documents: list[tuple[MedicalDocument, dict]] = []
    excluded: list[dict] = []
    seen_ids: set[str] = set()

    for path in sorted(source_dir.glob("*.xml")):
        try:
            topic = parse_topic(path)
        except MedQuADParseError as exc:
            print(f"SKIP (unparseable) {path.name}: {exc}", file=sys.stderr)
            return 1
        if topic.category != URL_CATEGORY:
            continue
        if EXCLUDED_TITLE_FRAGMENT.casefold() in topic.focus.casefold():
            excluded.append({"title": topic.focus, "reason": "clinician audience"})
            continue

        content, qtypes = build_content(topic, excluded_qtypes=EXCLUDED_QTYPES)
        if not content:
            excluded.append({"title": topic.focus, "reason": "no usable answers"})
            continue

        document_id = f"doc_medquad_niddk_{slugify(topic.focus)}"
        if document_id in seen_ids:
            print(f"Duplicate document id {document_id}", file=sys.stderr)
            return 1
        seen_ids.add(document_id)

        document = MedicalDocument(
            document_id=document_id,
            title=topic.focus,
            source_type="other",
            medical_domain="gastrointestinal",
            source_name=SOURCE_NAME,
            source_url=topic.url,
            retrieved_at=retrieved_at,
            language="en",
            license=LICENSE,
            content=content,
        )
        documents.append(
            (
                document,
                {
                    "document_id": document_id,
                    "title": topic.focus,
                    "medical_domain": "gastrointestinal",
                    "source_file": f"{SOURCE_SUBDIR}/{topic.source_file}",
                    "source_url": topic.url,
                    "question_types": list(qtypes),
                    "content_chars": len(document.content),
                },
            )
        )

    if args.refresh and OUTPUT_DIR.exists():
        for old in OUTPUT_DIR.glob("*.json"):
            old.unlink()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    for document, _ in documents:
        out = OUTPUT_DIR / f"{document.document_id}.json"
        out.write_text(
            json.dumps(document.model_dump(mode="json"), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )

    manifest = {
        "set_name": SET_NAME,
        "dataset": "MedQuAD",
        "dataset_repository": "https://github.com/abachaa/MedQuAD",
        "dataset_commit": _git_commit(args.medquad_dir),
        "license": "CC BY 4.0",
        "attribution": ATTRIBUTION,
        "captured_at": retrieved_at.isoformat(),
        "selection_rules": {
            "folder": SOURCE_SUBDIR,
            "url_category": URL_CATEGORY,
            "excluded_title_fragment": EXCLUDED_TITLE_FRAGMENT,
            "excluded_question_types": sorted(EXCLUDED_QTYPES),
        },
        "known_limitations": [
            "Source URLs are as recorded by MedQuAD and were not checked live.",
            "The source data may join words where a dash was removed "
            "(for example 'motilitythe'); left unrepaired.",
            "No page date is available in MedQuAD; source_last_updated is unset.",
        ],
        "excluded": excluded,
        "sources": [entry for _, entry in documents],
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Wrote {len(documents)} documents to {OUTPUT_DIR}")
    print(f"Excluded {len(excluded)}: {[e['title'] for e in excluded]}")
    print(f"Manifest: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
