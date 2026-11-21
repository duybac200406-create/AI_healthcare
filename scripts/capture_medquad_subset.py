"""Convert a subset of MedQuAD (CC BY 4.0) into source documents.

MedQuAD: https://github.com/abachaa/MedQuAD
  Ben Abacha A, Demner-Fushman D. A Question-Entailment Approach to Question
  Answering. BMC Bioinformatics 2019. Content originates from NIH pages.

Reads a LOCAL clone of MedQuAD (no network) and writes one MedicalDocument JSON
per topic plus a manifest with provenance and the exact selection rules.

Subsets:
  niddk_digestive  folder 5_NIDDK_QA, URL category "digestive-diseases"
  nhlbi            folder 8_NHLBI_QA_XML (heart, lung, blood and sleep topics)

Shared mechanical rules: topics whose title marks a clinician audience ("For
Health Care Professionals") are excluded, and question type "considerations"
is excluded because it only restates the page's key points.

Usage (PowerShell, repository root):
    git clone --depth 1 https://github.com/abachaa/MedQuAD.git D:\\datasets\\MedQuAD
    python scripts/capture_medquad_subset.py --medquad-dir D:\\datasets\\MedQuAD --subset nhlbi
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_healthcare.ingestion.medquad import (  # noqa: E402
    MedQuADParseError,
    Topic,
    build_content,
    parse_topic,
    slugify,
)
from ai_healthcare.schemas.document import MedicalDocument  # noqa: E402

EXCLUDED_TITLE_FRAGMENT = "For Health Care Professionals"
EXCLUDED_QTYPES = frozenset({"considerations"})
ATTRIBUTION = (
    "Ben Abacha A, Demner-Fushman D. A Question-Entailment Approach to "
    "Question Answering. BMC Bioinformatics 20, 511 (2019). "
    "Dataset licensed CC BY 4.0; underlying content from NIH."
)

# Domain labels for NHLBI topics are a judgment made for this project, not
# data from the source. Topics not listed below are labelled "other".
_NHLBI_DOMAINS: dict[str, tuple[str, ...]] = {
    "cardiovascular": (
        "Aneurysm", "Angina", "Arrhythmia", "Atherosclerosis", "Atrial Fibrillation",
        "Broken Heart Syndrome", "Cardiogenic Shock", "Cardiomyopathy",
        "Carotid Artery Disease", "Congenital Heart Defects", "Coronary Heart Disease",
        "Coronary Heart Disease Risk Factors", "Coronary Microvascular Disease",
        "Deep Vein Thrombosis", "Diabetic Heart Disease", "Electrocardiogram",
        "Endocarditis", "Heart Attack", "Heart Block", "Heart Disease in Women",
        "Heart Failure", "Heart Murmur", "Heart Palpitations", "Heart Valve Disease",
        "High Blood Cholesterol", "High Blood Pressure", "Holes in the Heart",
        "Hypotension", "Kawasaki Disease", "Marfan Syndrome", "Mitral Valve Prolapse",
        "Patent Ductus Arteriosus", "Pericarditis", "Peripheral Artery Disease",
        "Pulmonary Embolism", "Pulmonary Hypertension", "Smoking and Your Heart",
        "Sudden Cardiac Arrest", "Tetralogy of Fallot", "Varicose Veins", "Vasculitis",
    ),
    "respiratory": (
        "ARDS", "Alpha-1 Antitrypsin Deficiency", "Asbestos-Related Lung Diseases",
        "Asthma", "Bronchiectasis", "Bronchitis", "Bronchopulmonary Dysplasia",
        "Childhood Interstitial Lung Disease", "Cough", "Cystic Fibrosis",
        "Hypersensitivity Pneumonitis", "Idiopathic Pulmonary Fibrosis",
        "Obesity Hypoventilation Syndrome", "Oxygen Therapy",
        "Pleurisy and Other Pleural Disorders", "Pneumonia",
        "Primary Ciliary Dyskinesia", "Respiratory Distress Syndrome",
        "Respiratory Failure", "Sarcoidosis", "Sleep Apnea",
    ),
    "neurology": ("Narcolepsy", "Restless Legs Syndrome", "Stroke"),
    "endocrine_metabolic": ("Metabolic Syndrome", "Overweight and Obesity"),
}
_NHLBI_DOMAIN_OF = {t: d for d, titles in _NHLBI_DOMAINS.items() for t in titles}


@dataclass(frozen=True)
class SubsetSpec:
    set_name: str
    folder: str
    selector: Callable[[Topic], bool]
    domain_of: Callable[[Topic], str]
    id_prefix: str
    source_name: str
    license: str
    rule_description: dict


SUBSETS = {
    "niddk_digestive": SubsetSpec(
        set_name="medquad_niddk_digestive_v1",
        folder="5_NIDDK_QA",
        selector=lambda t: t.category == "digestive-diseases",
        domain_of=lambda t: "gastrointestinal",
        id_prefix="doc_medquad_niddk_",
        source_name="NIDDK, National Institutes of Health (via MedQuAD)",
        license=(
            "CC BY 4.0 (MedQuAD, Ben Abacha & Demner-Fushman 2019); "
            "content by NIDDK/NIH; attribution required."
        ),
        rule_description={"url_category": "digestive-diseases"},
    ),
    "nhlbi": SubsetSpec(
        set_name="medquad_nhlbi_v1",
        folder="8_NHLBI_QA_XML",
        selector=lambda t: True,
        domain_of=lambda t: _NHLBI_DOMAIN_OF.get(t.focus, "other"),
        id_prefix="doc_medquad_nhlbi_",
        source_name="NHLBI, National Institutes of Health (via MedQuAD)",
        license=(
            "CC BY 4.0 (MedQuAD, Ben Abacha & Demner-Fushman 2019); "
            "content by NHLBI/NIH; attribution required."
        ),
        rule_description={
            "all_topics_in_folder": True,
            "domain_assignment": "project judgment (table in capture script); "
            "unlisted topics are 'other'",
        },
    ),
}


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
    parser.add_argument("--subset", choices=sorted(SUBSETS), default="niddk_digestive")
    parser.add_argument("--refresh", action="store_true",
                        help="Replace an existing snapshot directory.")
    args = parser.parse_args()
    spec = SUBSETS[args.subset]

    output_dir = ROOT / "data" / "samples" / spec.set_name
    manifest_path = ROOT / "data" / "manifests" / f"{spec.set_name}.json"
    source_dir = args.medquad_dir / spec.folder
    if not source_dir.is_dir():
        print(f"Not found: {source_dir}", file=sys.stderr)
        return 1
    if output_dir.exists() and any(output_dir.iterdir()) and not args.refresh:
        print(f"{output_dir} already has files. Use --refresh to replace them.",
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
            print(f"Unparseable {path.name}: {exc}", file=sys.stderr)
            return 1
        if not spec.selector(topic):
            continue
        if EXCLUDED_TITLE_FRAGMENT.casefold() in topic.focus.casefold():
            excluded.append({"title": topic.focus, "reason": "clinician audience"})
            continue
        try:
            content, qtypes = build_content(topic, excluded_qtypes=EXCLUDED_QTYPES)
        except MedQuADParseError as exc:
            print(f"Cannot convert {path.name}: {exc}", file=sys.stderr)
            return 1
        if not content:
            excluded.append({"title": topic.focus, "reason": "no usable answers"})
            continue

        document_id = f"{spec.id_prefix}{slugify(topic.focus)}"
        if document_id in seen_ids:
            print(f"Duplicate document id {document_id}", file=sys.stderr)
            return 1
        seen_ids.add(document_id)

        domain = spec.domain_of(topic)
        document = MedicalDocument(
            document_id=document_id,
            title=topic.focus,
            source_type="other",
            medical_domain=domain,
            source_name=spec.source_name,
            source_url=topic.url,
            retrieved_at=retrieved_at,
            language="en",
            license=spec.license,
            content=content,
        )
        documents.append(
            (
                document,
                {
                    "document_id": document_id,
                    "title": topic.focus,
                    "medical_domain": domain,
                    "source_file": f"{spec.folder}/{topic.source_file}",
                    "source_url": topic.url,
                    "question_types": list(qtypes),
                    "content_chars": len(document.content),
                },
            )
        )

    if args.refresh and output_dir.exists():
        for old in output_dir.glob("*.json"):
            old.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    for document, _ in documents:
        (output_dir / f"{document.document_id}.json").write_text(
            json.dumps(document.model_dump(mode="json"), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )

    manifest = {
        "set_name": spec.set_name,
        "dataset": "MedQuAD",
        "dataset_repository": "https://github.com/abachaa/MedQuAD",
        "dataset_commit": _git_commit(args.medquad_dir),
        "license": "CC BY 4.0",
        "attribution": ATTRIBUTION,
        "captured_at": retrieved_at.isoformat(),
        "selection_rules": {
            "folder": spec.folder,
            **spec.rule_description,
            "excluded_title_fragment": EXCLUDED_TITLE_FRAGMENT,
            "excluded_question_types": sorted(EXCLUDED_QTYPES),
        },
        "known_limitations": [
            "Source URLs are as recorded by MedQuAD and were not checked live.",
            "The source data may join words where a dash was removed "
            "(for example 'radiologista'); left unrepaired.",
            "No page date is available in MedQuAD; source_last_updated is unset.",
        ],
        "excluded": excluded,
        "sources": [entry for _, entry in documents],
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Wrote {len(documents)} documents to {output_dir}")
    print(f"Excluded {len(excluded)}: {[e['title'] for e in excluded]}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
