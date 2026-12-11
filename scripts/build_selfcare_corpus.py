"""Build the self-care corpus v1 (symptom management plan, day 3, 2026-12-11).

Fills gaps found by the day-3 coverage audit: the MedlinePlus summaries name a
complaint but often give no concrete self-care steps (heartburn, back pain,
sprains, acne, dry eye, ...). Sources are U.S. federal health institutes from
the user-approved list (NIDDK, NIAMS, NEI, NIDCD; 2026-12-10). Their text is
in the public domain; attribution to the institute is kept on every document.
Only the page's <main> text is used: no images, navigation, or linked sites.

Downloaded HTML is untrusted: it is stored as-is in data/external/selfcare_v1_raw/
and parsed here with the standard-library HTML parser only.

Outputs (data/external/ is git-ignored; the manifest is committed):
  data/external/selfcare_v1_raw/<id>.html     downloaded pages, kept for provenance
  data/external/selfcare_v1/<id>.json         one MedicalDocument per page
  data/manifests/selfcare_corpus_v1.json      URL, HTML sha256, document sha256

Usage (PowerShell, repository root):
    python -I scripts/build_selfcare_corpus.py --date 2026-12-11 [--offline]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_healthcare.schemas.document import MedicalDocument  # noqa: E402

RAW_DIR = ROOT / "data" / "external" / "selfcare_v1_raw"
OUT_DIR = ROOT / "data" / "external" / "selfcare_v1"
MANIFEST = ROOT / "data" / "manifests" / "selfcare_corpus_v1.json"

INSTITUTES = {
    "www.niddk.nih.gov": "NIDDK, National Institutes of Health",
    "www.niams.nih.gov": "NIAMS, National Institutes of Health",
    "www.nei.nih.gov": "NEI, National Institutes of Health",
    "www.nidcd.nih.gov": "NIDCD, National Institutes of Health",
    "www.cdc.gov": "CDC, Centers for Disease Control and Prevention",
    "wwwnc.cdc.gov": "CDC, Centers for Disease Control and Prevention",
}
LICENSE = "Public domain – U.S. federal government work; attribution required: Source: {org}."

# (document id suffix, title, domain, URL)
PAGES: tuple[tuple[str, str, str, str], ...] = (
    ("niddk_gerd_treatment", "Treatment for GER & GERD (acid reflux, heartburn)", "gastrointestinal",
     "https://www.niddk.nih.gov/health-information/digestive-diseases/acid-reflux-ger-gerd-adults/treatment"),
    ("niddk_gerd_diet", "Eating, diet and nutrition for GER & GERD (acid reflux, heartburn)", "gastrointestinal",
     "https://www.niddk.nih.gov/health-information/digestive-diseases/acid-reflux-ger-gerd-adults/eating-diet-nutrition"),
    ("niddk_indigestion_treatment", "Treatment for indigestion (dyspepsia)", "gastrointestinal",
     "https://www.niddk.nih.gov/health-information/digestive-diseases/indigestion-dyspepsia/treatment"),
    ("niddk_constipation_treatment", "Treatment for constipation", "gastrointestinal",
     "https://www.niddk.nih.gov/health-information/digestive-diseases/constipation/treatment"),
    ("niddk_diarrhea_treatment", "Treatment of diarrhea", "gastrointestinal",
     "https://www.niddk.nih.gov/health-information/digestive-diseases/diarrhea/treatment"),
    ("niddk_gas_treatment", "Treatment for gas in the digestive tract", "gastrointestinal",
     "https://www.niddk.nih.gov/health-information/digestive-diseases/gas-digestive-tract/treatment"),
    ("niddk_hemorrhoids_treatment", "Treatment of hemorrhoids", "gastrointestinal",
     "https://www.niddk.nih.gov/health-information/digestive-diseases/hemorrhoids/treatment"),
    ("niams_backpain_treatment", "Back pain: diagnosis, treatment, and steps to take", "other",
     "https://www.niams.nih.gov/health-topics/back-pain/diagnosis-treatment-and-steps-to-take"),
    ("niams_sprains_strains", "Sports injuries: sprains and strains", "other",
     "https://www.niams.nih.gov/health-topics/sprains-and-strains"),
    ("niams_acne_treatment", "Acne: diagnosis, treatment, and steps to take", "other",
     "https://www.niams.nih.gov/health-topics/acne/diagnosis-treatment-and-steps-to-take"),
    ("nei_dry_eye", "Dry eye", "other",
     "https://www.nei.nih.gov/learn-about-eye-health/eye-conditions-and-diseases/dry-eye"),
    ("nidcd_balance_disorders", "Balance disorders (dizziness)", "neurology",
     "https://www.nidcd.nih.gov/health/balance-disorders"),
)

# v2 (2026-12-11, user decision "hướng A"): CDC refuses automated clients, so
# the user saves these pages from a browser ("Webpage, HTML only") into
# data/external/selfcare_v2_raw/<suffix>.html; they are only parsed (--version v2).
PAGES_V2: tuple[tuple[str, str, str, str], ...] = (
    ("cdc_common_cold", "Manage common cold", "respiratory",
     "https://www.cdc.gov/common-cold/treatment/index.html"),
    ("cdc_sore_throat", "Sore throat basics", "respiratory",
     "https://www.cdc.gov/sore-throat/about/index.html"),
    ("cdc_sinus_infection", "Sinus infection basics", "respiratory",
     "https://www.cdc.gov/sinus-infection/about/index.html"),
    ("cdc_pink_eye_treatment", "How to treat pink eye", "other",
     "https://www.cdc.gov/conjunctivitis/treatment/index.html"),
    ("cdc_preventing_sunburn", "Preventing sunburn", "other",
     "https://www.cdc.gov/skin-cancer/prevention/sunburn.html"),
    ("cdc_travel_sun_exposure", "Sun exposure (travel health)", "other",
     "https://wwwnc.cdc.gov/travel/page/sun-exposure"),
)

_SKIP = {"script", "style", "nav", "footer", "form", "button", "svg", "noscript", "aside", "figure"}
_BLOCK = {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "dt", "dd", "div", "section", "br"}
_BOILERPLATE = re.compile(
    r"^(share|print|email|on this page|related|references|last reviewed|this content is provided|"
    r"en español|clinical trials?$|back to top|view full|download)",
    re.I,
)


class _MainText(HTMLParser):
    """Text of the content root, one line per block; list items become "- item".

    The root is <main>, or (CDC travel pages, 2026-12-11) the element whose
    id is in ``root_ids`` when the page has no <main>.
    """

    def __init__(self, root_ids: frozenset[str] = frozenset()) -> None:
        super().__init__(convert_charrefs=True)
        self.root_ids = root_ids
        self.root_tag: str | None = None
        self.root_depth = 0  # nesting of root_tag inside the root
        self.skip = 0
        self.lines: list[str] = []
        self.current: list[str] = []
        self.prefix = ""

    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self.current)).strip()
        if text:
            self.lines.append(self.prefix + text)
        self.current, self.prefix = [], ""

    def handle_starttag(self, tag, attrs):
        if self.root_tag is None:
            if tag == "main" or (dict(attrs).get("id") in self.root_ids):
                self.root_tag, self.root_depth = tag, 1
            return
        if tag == self.root_tag:
            self.root_depth += 1
        if tag in _SKIP:
            self.skip += 1
        elif tag in _BLOCK:
            self._flush()
            if tag == "li":
                self.prefix = "- "

    def handle_endtag(self, tag):
        if self.root_tag is None:
            return
        if tag in _SKIP and self.skip:
            self.skip -= 1
        elif tag in _BLOCK:
            self._flush()
        if tag == self.root_tag:
            self.root_depth -= 1
            if self.root_depth == 0:
                self._flush()
                self.root_tag = None

    def handle_data(self, data):
        if self.root_tag is not None and not self.skip:
            self.current.append(data)


def extract(html: str) -> str:
    parser = _MainText()
    parser.feed(html)
    parser.close()
    if not parser.lines:  # no <main>: CDC travel pages keep the text in #contentArea
        parser = _MainText(frozenset({"contentArea"}))
        parser.feed(html)
        parser.close()
    kept, seen = [], set()
    started = False  # breadcrumbs and tab menus come before the first long line
    for line in parser.lines:
        if not started:
            if len(line) >= 80:
                started = True
            elif line.startswith("- ") and len(line.split()) <= 7 and not line.endswith("."):
                continue
        body = line.removeprefix("- ")
        if len(body) < 3 or _BOILERPLATE.match(body) or line in seen:
            continue
        seen.add(line)
        kept.append(line)
    return "\n".join(kept)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--date", required=True, help="source_last_updated (YYYY-MM-DD), the download date")
    parser.add_argument("--offline", action="store_true", help="reuse the HTML already in the raw folder")
    parser.add_argument("--version", choices=("v1", "v2"), default="v1",
                        help="v2 = CDC pages saved by the user (always offline)")
    args = parser.parse_args()
    global RAW_DIR, OUT_DIR, MANIFEST
    pages = PAGES
    if args.version == "v2":
        RAW_DIR = ROOT / "data" / "external" / "selfcare_v2_raw"
        OUT_DIR = ROOT / "data" / "external" / "selfcare_v2"
        MANIFEST = ROOT / "data" / "manifests" / "selfcare_corpus_v2.json"
        pages, args.offline = PAGES_V2, True
        missing = [f"{p[0]}.html" for p in pages if not (RAW_DIR / f"{p[0]}.html").exists()]
        if missing:
            print("missing saved pages in", RAW_DIR, ":", ", ".join(missing), file=sys.stderr)
            return 1
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    retrieved = datetime.now(timezone.utc)
    sources = []
    with httpx.Client(timeout=30.0, follow_redirects=True,
                      headers={"User-Agent": "Mozilla/5.0 (research prototype)"}) as client:
        for suffix, title, domain, url in pages:
            host = url.split("/")[2]
            org = INSTITUTES[host]
            raw = RAW_DIR / f"{suffix}.html"
            if not args.offline:
                response = client.get(url)
                response.raise_for_status()
                raw.write_bytes(response.content)
            data = raw.read_bytes()
            content = extract(data.decode("utf-8", errors="replace"))
            content += f"\nSource: {org}."
            doc = MedicalDocument(
                document_id=f"doc_selfcare_{suffix}",
                title=title,
                source_type="public_health_guidance",
                medical_domain=domain,
                source_name=org,
                source_url=url,
                source_last_updated=args.date,
                retrieved_at=retrieved,
                language="en",
                license=LICENSE.format(org=org),
                content=content,
            )
            payload = doc.model_dump_json(indent=1).encode("utf-8")
            (OUT_DIR / f"{doc.document_id}.json").write_bytes(payload)
            sources.append({
                "document_id": doc.document_id, "title": title, "medical_domain": domain,
                "source_url": url, "source_name": org, "license": doc.license,
                "html_sha256": _sha(data), "document_sha256": _sha(payload),
                "characters": len(content),
            })
            print(f"{doc.document_id}: {len(content)} chars")
    MANIFEST.write_text(json.dumps({
        "corpus": f"selfcare_corpus_{args.version}",
        "built_at": retrieved.isoformat(),
        "builder": "scripts/build_selfcare_corpus.py",
        "approval": "symptom management plan, user approval 2026-12-10 (sources NIDDK, NIDCR, NIDCD, NEI, NIAMS, CDC, FDA)",
        "sources": sources,
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("documents:", len(sources), "->", MANIFEST.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
