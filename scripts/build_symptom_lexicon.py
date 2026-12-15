"""Build the Vietnamese -> English symptom lexicon (contract: data/evaluation/symptom_lexicon_contract_v1.json).

Inputs (all local, read-only):
- data/external/wikidata_symptom_lexicon_v1/*.json  Wikidata SPARQL results (CC0)
- data/external/medlineplus_xml/mplus_topics_compressed_2026-12-01.zip  (public domain)
- data/symptom_lexicon/collection_documents_v1.json  document ids and titles of the default collection
  (read-only export of its chunk records)
- data/symptom_lexicon/claude_curated_v1.json  everyday phrases missing from Wikidata

A Wikidata item is kept when its English label or alias equals (casefolded) the
title of a collection document or an also-called name of that MedlinePlus topic.
Upper-case abbreviations (ASD, DM, SAD ...) are never used to match: they joined
unrelated topics in the first build (autism <-> atrial septal defect). Topics whose
MedlinePlus groups are only tests, procedures, nutrition or the health system are
left out (a complaint must not be anchored to "X-Rays").

Output: data/symptom_lexicon/symptom_lexicon_vi_v1.jsonl and a provenance sidecar.

Usage: python scripts/build_symptom_lexicon.py
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIKIDATA = ROOT / "data" / "external" / "wikidata_symptom_lexicon_v1"
MPLUS_ZIP = ROOT / "data" / "external" / "medlineplus_xml" / "mplus_topics_compressed_2026-12-01.zip"
MANIFEST = ROOT / "data" / "symptom_lexicon" / "collection_documents_v1.json"
NON_CLINICAL = {"Diagnostic Tests and Screenings", "Surgery and Rehabilitation", "Food and Nutrition",
                "Health System", "Drug Therapy", "Wellness and Lifestyle", "Fitness and Exercise"}
CURATED = ROOT / "data" / "symptom_lexicon" / "claude_curated_v1.json"
# v2 (2026-12-08, user-approved after blind v6): v1 + everyday phrases in claude_curated_v2.json
CURATED_V2 = ROOT / "data" / "symptom_lexicon" / "claude_curated_v2.json"
VERSION = "v2" if "--v2" in sys.argv else "v1"
OUT = ROOT / "data" / "symptom_lexicon" / f"symptom_lexicon_vi_{VERSION}.jsonl"
SIDECAR = OUT.with_suffix(".provenance.json")


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_abbreviation(name: str) -> bool:
    letters = "".join(ch for ch in name if ch.isalnum())
    return 0 < len(letters) <= 6 and letters.isupper()


def english_index() -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    """casefolded English name -> (document_id, title); title -> document_id."""
    docs = json.loads(MANIFEST.read_text(encoding="utf-8"))["documents"]
    by_title: dict[str, str] = {}
    for doc in sorted(docs, key=lambda d: (not d["source_name"].startswith("MedlinePlus"), d["document_id"])):
        by_title.setdefault(doc["title"], doc["document_id"])  # MedlinePlus page first when titles repeat
    with zipfile.ZipFile(MPLUS_ZIP) as archive:
        xml_name = next(n for n in archive.namelist() if n.endswith(".xml"))
        root = ET.parse(io.BytesIO(archive.read(xml_name))).getroot()
    index: dict[str, tuple[str, str]] = {}
    skipped: set[str] = set()
    for topic in root.findall("health-topic"):
        title = topic.get("title") or ""
        if topic.get("language") != "English" or title not in by_title:
            continue
        groups = {g.text for g in topic.findall("group")}
        if groups and groups <= NON_CLINICAL:
            skipped.add(title)
            continue
        for name in (a.text or "" for a in topic.findall("also-called")):
            if name.strip() and not is_abbreviation(name):
                index.setdefault(norm(name), (by_title[title], title))
    for title, doc_id in by_title.items():
        if title not in skipped:
            index[norm(title)] = (doc_id, title)  # a title always wins over an also-called name
    return index, by_title


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    index, by_title = english_index()
    entries: dict[str, dict] = {}  # keyed by document_id + English term

    def add(vi_terms: list[str], english: str, doc: tuple[str, str], source: str, ref: str) -> None:
        key = f"{doc[0]}|{norm(english)}"
        entry = entries.setdefault(key, {"vi": [], "en": english, "document_id": doc[0], "title": doc[1],
                                         "sources": []})
        for term in vi_terms:
            term = " ".join(unicodedata.normalize("NFC", term).split())
            if term and norm(term) not in {norm(t) for t in entry["vi"]}:
                entry["vi"].append(term)
        if ref not in entry["sources"]:
            entry["sources"].append(ref if source != "wikidata" else f"wikidata:{ref}")

    curated = json.loads(CURATED.read_text(encoding="utf-8"))
    # Wikidata aliases that are wrong for the topic (checked by Claude, listed with a reason)
    excluded = {(norm(x["vi"]), x["title"]) for x in curated.get("exclude", [])}
    files = sorted(WIKIDATA.glob("*.json"))
    for path in files:
        for row in json.loads(path.read_text(encoding="utf-8"))["results"]["bindings"]:
            english = [row["en"]["value"], *filter(None, row.get("en_aliases", {}).get("value", "").split("|"))]
            english = [e for e in english if not is_abbreviation(e)]
            hit = next((index[norm(e)] for e in english if norm(e) in index), None)
            if hit is None:
                continue
            vi = [row["vi"]["value"], *filter(None, row.get("vi_aliases", {}).get("value", "").split("|"))]
            vi = [v for v in vi if (norm(v), hit[1]) not in excluded]
            add(vi, row["en"]["value"], hit, "wikidata", row["item"]["value"].rsplit("/", 1)[-1])

    missing = [c["title"] for c in curated["entries"] if c["title"] not in by_title]
    if missing:
        raise SystemExit(f"curated titles not in the collection: {missing}")
    for c in curated["entries"]:
        add(c["vi"], c["en"], (by_title[c["title"]], c["title"]), "claude_curated", "claude_curated_v1")
    curated_files = [CURATED]
    if VERSION == "v2":
        extra = json.loads(CURATED_V2.read_text(encoding="utf-8"))
        missing = [c["title"] for c in extra["entries"] if c["title"] not in by_title]
        if missing:
            raise SystemExit(f"curated v2 titles not in the collection: {missing}")
        for c in extra["entries"]:
            add(c["vi"], c["en"], (by_title[c["title"]], c["title"]), "claude_curated", "claude_curated_v2")
        curated_files.append(CURATED_V2)

    rows = sorted((e for e in entries.values() if e["vi"]), key=lambda e: (e["title"], e["en"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    SIDECAR.write_text(json.dumps({
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builder": "scripts/build_symptom_lexicon.py",
        "contract": f"data/evaluation/symptom_lexicon_contract_{VERSION}.json",
        "entries": len(rows),
        "vi_terms": sum(len(r["vi"]) for r in rows),
        "documents": len({r["document_id"] for r in rows}),
        "inputs": {
            **{p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
            MPLUS_ZIP.relative_to(ROOT).as_posix(): sha256(MPLUS_ZIP),
            MANIFEST.relative_to(ROOT).as_posix(): sha256(MANIFEST),
            **{c.relative_to(ROOT).as_posix(): sha256(c) for c in curated_files},
        },
        "wikidata_retrieved": "2026-12-08 via https://query.wikidata.org/sparql (queries in data/external/wikidata_symptom_lexicon_v1/*.rq)",
        "licences": {
            "wikidata": "CC0 1.0 (structured data)",
            "medlineplus": "Public domain - MedlinePlus Health Topic titles/also-called (U.S. National Library of Medicine)",
            "claude_curated": "written by Claude for this project; v1 before blind v6 existed, v2 after blind v6 (user-approved 2026-12-08), before blind v7 exists",
        },
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"entries={len(rows)} vi_terms={sum(len(r['vi']) for r in rows)} -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
