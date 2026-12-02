"""Build the MedlinePlus full health-topic corpus (contract: medical_rag_depth_contract_v1, change B).

Source: the MedlinePlus Health Topic XML (https://medlineplus.gov/xml.html),
English topics only. The health topic summaries are public domain (U.S.
National Library of Medicine); attribution "Source: MedlinePlus, National
Library of Medicine" is kept on every document. Only <full-summary> text is
used: no A.D.A.M. encyclopedia, drug or herb monographs, images or linked
external sites (those can be copyrighted).

Outputs (data/external/ is git-ignored; the manifest is committed):
  data/external/medlineplus_xml/<file>            downloaded ZIP, kept for provenance
  data/external/medlineplus_full_v1/*.json        one MedicalDocument per topic
  data/manifests/medlineplus_full_v1.json         source URL, XML sha256, per-document sha256

Usage (PowerShell, repository root):
    python -I scripts/build_medlineplus_full_corpus.py --date 2026-12-01
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_healthcare.schemas.document import MedicalDocument  # noqa: E402

XML_DIR = ROOT / "data" / "external" / "medlineplus_xml"
OUT_DIR = ROOT / "data" / "external" / "medlineplus_full_v1"
MANIFEST = ROOT / "data" / "manifests" / "medlineplus_full_v1.json"
EXISTING_SETS = [ROOT / "data" / "samples" / "medlineplus_symptom_4b_lite_v1"]
SOURCE_NAME = "MedlinePlus, National Library of Medicine"
LICENSE = ("Public domain – MedlinePlus Health Topic Summary (U.S. National Library of Medicine); "
           "attribution required: Source: MedlinePlus, National Library of Medicine.")
MIN_CHARS = 500

# MedlinePlus topic groups -> project medical domains (first match wins).
GROUP_DOMAINS = [
    ("Heart and Circulation", "cardiovascular"), ("Blood, Heart and Circulation", "cardiovascular"),
    ("Endocrine System", "endocrine_metabolic"), ("Metabolic Problems", "endocrine_metabolic"),
    ("Diabetes Mellitus", "endocrine_metabolic"),
    ("Lungs and Breathing", "respiratory"), ("Respiratory Tract", "respiratory"),
    ("Digestive System", "gastrointestinal"),
    ("Kidneys and Urinary System", "renal"),
    ("Brain and Nerves", "neurology"), ("Nervous System", "neurology"),
    ("Mental Health and Behavior", "mental_health"),
    ("Immune System", "allergy_immunology"),
]


class _SummaryText(HTMLParser):
    """HTML summary -> lines: headings, paragraphs and "- " list items."""

    BLOCKS = {"p", "h1", "h2", "h3", "h4", "li", "div", "br"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._buf: list[str] = []
        self._li = False

    def _flush(self) -> None:
        text = " ".join("".join(self._buf).split())
        if text:
            self.lines.append(f"- {text}" if self._li else text)
        self._buf = []

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCKS:
            self._flush()
            self._li = tag == "li"

    def handle_endtag(self, tag):
        if tag in self.BLOCKS:
            self._flush()
            self._li = False

    def handle_data(self, data):
        self._buf.append(data)

    def text(self) -> str:
        self._flush()
        return "\n".join(self.lines)


def summary_to_text(html: str) -> str:
    parser = _SummaryText()
    parser.feed(html or "")
    return parser.text()


def domain_for(groups: list[str]) -> str:
    for name, domain in GROUP_DOMAINS:
        if any(name.casefold() == g.casefold() for g in groups):
            return domain
    return "other"


def slug(url: str) -> str:
    stem = url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".html")
    return re.sub(r"[^a-z0-9]+", "_", stem.casefold()).strip("_")


def existing_urls() -> set[str]:
    urls = set()
    for directory in EXISTING_SETS:
        for path in directory.glob("*.json"):
            url = json.loads(path.read_text(encoding="utf-8")).get("source_url")
            if url:
                urls.add(url.rstrip("/").casefold())
    return urls


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--date", required=True, help="XML file date, e.g. 2026-12-01")
    args = parser.parse_args()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.date):
        parser.error("--date must be YYYY-MM-DD")
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        parser.error(f"{OUT_DIR} is not empty; refusing to overwrite a built corpus.")

    url = f"https://medlineplus.gov/xml/mplus_topics_compressed_{args.date}.zip"
    XML_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = XML_DIR / f"mplus_topics_compressed_{args.date}.zip"
    if not zip_path.exists():
        with httpx.Client(timeout=120.0, follow_redirects=True,
                          headers={"User-Agent": "research-prototype-corpus-builder"}) as client:
            response = client.get(url)
            response.raise_for_status()
            zip_path.write_bytes(response.content)
    zip_bytes = zip_path.read_bytes()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        names = [n for n in archive.namelist() if n.endswith(".xml")]
        if len(names) != 1:
            raise SystemExit(f"expected one XML in the ZIP, found {names}")
        xml_bytes = archive.read(names[0])

    root = ElementTree.fromstring(xml_bytes)
    generated = root.get("date-generated", "")
    try:
        source_date = datetime.strptime(generated.split(" ")[0], "%m/%d/%Y").date().isoformat()
    except ValueError:
        source_date = args.date
    skip = existing_urls()
    retrieved_at = datetime.now(timezone.utc).isoformat()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sources, skipped = [], {"spanish": 0, "already_in_corpus": 0, "too_short": 0, "duplicate_id": 0}
    seen: set[str] = set()
    for topic in root.iter("health-topic"):
        if topic.get("language") != "English":
            skipped["spanish"] += 1
            continue
        topic_url = topic.get("url", "")
        if topic_url.rstrip("/").casefold() in skip:
            skipped["already_in_corpus"] += 1
            continue
        title = topic.get("title", "").strip()
        also = [a.text.strip() for a in topic.findall("also-called") if a.text and a.text.strip()]
        body = summary_to_text(topic.findtext("full-summary") or "")
        lines = [f"Also called: {', '.join(also)}"] if also else []
        content = "\n".join([*lines, body]).strip()
        if len(content) < MIN_CHARS:
            skipped["too_short"] += 1
            continue
        document_id = f"doc_mplus_{slug(topic_url)}"
        if document_id in seen:
            skipped["duplicate_id"] += 1
            continue
        seen.add(document_id)
        groups = [g.text.strip() for g in topic.findall("group") if g.text]
        doc = MedicalDocument(
            document_id=document_id, title=title, source_type="health_topic_summary",
            medical_domain=domain_for(groups), source_name=SOURCE_NAME, source_url=topic_url,
            doi=None, publication_date=None, source_last_updated=source_date,
            retrieved_at=retrieved_at, language="en", license=LICENSE, content=content,
        )
        payload = json.dumps(doc.model_dump(mode="json"), ensure_ascii=False, indent=2)
        (OUT_DIR / f"{document_id}.json").write_text(payload + "\n", encoding="utf-8")
        sources.append({"document_id": document_id, "title": title, "medical_domain": doc.medical_domain,
                        "source_url": topic_url, "groups": groups,
                        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest()})

    manifest = {
        "name": "medlineplus_full_v1",
        "source": url, "zip_sha256": zip_sha, "xml_file": names[0], "xml_date_generated": generated,
        "built_at": retrieved_at, "builder": "scripts/build_medlineplus_full_corpus.py",
        "license": LICENSE, "content_used": "health-topic <full-summary> and <also-called> only (English)",
        "source_last_updated_note": "the XML has no per-topic review date; the file generation date is used",
        "documents": len(sources), "skipped": skipped, "sources": sources,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"documents={len(sources)} skipped={skipped} zip_sha256={zip_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
