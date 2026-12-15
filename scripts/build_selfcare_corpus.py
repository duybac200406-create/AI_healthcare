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
    "www.fda.gov": "FDA, U.S. Food and Drug Administration",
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


# Corpus v3 (2026-12-16, user decision: add documents in parallel to the
# retrieval rule fix): how diseases spread, prevention, treatment length and
# home care, which MedlinePlus summaries often omit. U.S. federal pages only
# (public domain); NIAMS is excluded because its robots.txt disallows AI agents.
PAGES_V3: tuple[tuple[str, str, str, str], ...] = (
    ("cdc_dengue_about", "About Dengue", "other",
     "https://www.cdc.gov/dengue/about/index.html"),
    ("cdc_dengue_transmission", "How dengue spreads", "other",
     "https://www.cdc.gov/dengue/transmission/index.html"),
    ("cdc_dengue_prevention", "Preventing dengue", "other",
     "https://www.cdc.gov/dengue/prevention/index.html"),
    ("cdc_dengue_treatment", "Treatment of dengue", "other",
     "https://www.cdc.gov/dengue/treatment/index.html"),
    ("cdc_hfmd_about", "About hand, foot, and mouth disease", "other",
     "https://www.cdc.gov/hand-foot-mouth/about/index.html"),
    ("cdc_tb_about", "About tuberculosis (TB)", "respiratory",
     "https://www.cdc.gov/tb/about/index.html"),
    ("cdc_tb_causes", "How TB spreads", "respiratory",
     "https://www.cdc.gov/tb/causes/index.html"),
    ("cdc_tb_treatment", "Treatment for TB", "respiratory",
     "https://www.cdc.gov/tb/treatment/index.html"),
    ("cdc_flu_about", "About influenza (flu)", "respiratory",
     "https://www.cdc.gov/flu/about/index.html"),
    ("cdc_flu_spread", "How flu spreads", "respiratory",
     "https://www.cdc.gov/flu/spread/index.html"),
    ("cdc_flu_prevention", "Preventing flu", "respiratory",
     "https://www.cdc.gov/flu/prevention/index.html"),
    ("cdc_flu_treatment", "Flu treatment", "respiratory",
     "https://www.cdc.gov/flu/treatment/index.html"),
    ("cdc_common_cold_about", "About common cold", "respiratory",
     "https://www.cdc.gov/common-cold/about/index.html"),
    ("cdc_covid_about", "About COVID-19", "respiratory",
     "https://www.cdc.gov/covid/about/index.html"),
    ("cdc_rsv_about", "About RSV", "respiratory",
     "https://www.cdc.gov/rsv/about/index.html"),
    ("cdc_pertussis_about", "About whooping cough", "respiratory",
     "https://www.cdc.gov/pertussis/about/index.html"),
    ("cdc_measles_about", "About measles", "other",
     "https://www.cdc.gov/measles/about/index.html"),
    ("cdc_chickenpox_about", "About chickenpox", "other",
     "https://www.cdc.gov/chickenpox/about/index.html"),
    ("cdc_je_about", "About Japanese encephalitis", "neurology",
     "https://www.cdc.gov/japanese-encephalitis/about/index.html"),
    ("cdc_ear_infection_about", "Ear infection basics", "other",
     "https://www.cdc.gov/ear-infection/about/index.html"),
    ("cdc_acute_bronchitis_about", "Chest cold (acute bronchitis) basics", "respiratory",
     "https://www.cdc.gov/acute-bronchitis/about/index.html"),
    ("cdc_hepatitis_a_about", "About hepatitis A", "gastrointestinal",
     "https://www.cdc.gov/hepatitis-a/about/index.html"),
    ("cdc_hepatitis_a_prevention", "Preventing hepatitis A", "gastrointestinal",
     "https://www.cdc.gov/hepatitis-a/prevention/index.html"),
    ("cdc_hepatitis_b_about", "About hepatitis B", "gastrointestinal",
     "https://www.cdc.gov/hepatitis-b/about/index.html"),
    ("cdc_hepatitis_b_prevention", "Preventing hepatitis B", "gastrointestinal",
     "https://www.cdc.gov/hepatitis-b/prevention/index.html"),
    ("cdc_hepatitis_c_about", "About hepatitis C", "gastrointestinal",
     "https://www.cdc.gov/hepatitis-c/about/index.html"),
    ("cdc_norovirus_about", "About norovirus", "gastrointestinal",
     "https://www.cdc.gov/norovirus/about/index.html"),
    ("cdc_norovirus_prevention", "Preventing norovirus", "gastrointestinal",
     "https://www.cdc.gov/norovirus/prevention/index.html"),
    ("cdc_rotavirus_about", "About rotavirus", "gastrointestinal",
     "https://www.cdc.gov/rotavirus/about/index.html"),
    ("cdc_salmonella_about", "About Salmonella infection", "gastrointestinal",
     "https://www.cdc.gov/salmonella/about/index.html"),
    ("cdc_cholera_about", "About cholera", "gastrointestinal",
     "https://www.cdc.gov/cholera/about/index.html"),
    ("cdc_typhoid_about", "About typhoid fever", "gastrointestinal",
     "https://www.cdc.gov/typhoid-fever/about/index.html"),
    ("cdc_food_poisoning_symptoms", "Symptoms of food poisoning", "gastrointestinal",
     "https://www.cdc.gov/food-safety/signs-symptoms/index.html"),
    ("cdc_food_poisoning_prevention", "Preventing food poisoning", "gastrointestinal",
     "https://www.cdc.gov/food-safety/prevention/index.html"),
    ("cdc_handwashing", "About handwashing", "other",
     "https://www.cdc.gov/clean-hands/about/index.html"),
    ("cdc_conjunctivitis_about", "About pink eye (conjunctivitis)", "other",
     "https://www.cdc.gov/conjunctivitis/about/index.html"),
    ("cdc_conjunctivitis_causes", "Causes of pink eye", "other",
     "https://www.cdc.gov/conjunctivitis/causes/index.html"),
    ("cdc_conjunctivitis_prevention", "Preventing pink eye", "other",
     "https://www.cdc.gov/conjunctivitis/prevention/index.html"),
    ("cdc_scabies_about", "About scabies", "other",
     "https://www.cdc.gov/scabies/about/index.html"),
    ("cdc_scabies_treatment", "Treatment of scabies", "other",
     "https://www.cdc.gov/scabies/treatment/index.html"),
    ("cdc_ringworm_about", "About ringworm", "other",
     "https://www.cdc.gov/ringworm/about/index.html"),
    ("cdc_ringworm_treatment", "Treatment for ringworm", "other",
     "https://www.cdc.gov/ringworm/treatment/index.html"),
    ("cdc_impetigo", "Impetigo", "other",
     "https://www.cdc.gov/group-a-strep/about/impetigo.html"),
    ("cdc_uti_about", "Urinary tract infection basics", "renal",
     "https://www.cdc.gov/uti/about/index.html"),
    ("cdc_hbp_about", "About high blood pressure", "cardiovascular",
     "https://www.cdc.gov/high-blood-pressure/about/index.html"),
    ("cdc_hbp_prevention", "Preventing high blood pressure", "cardiovascular",
     "https://www.cdc.gov/high-blood-pressure/prevention/index.html"),
    ("cdc_hbp_living_with", "Managing high blood pressure", "cardiovascular",
     "https://www.cdc.gov/high-blood-pressure/living-with/index.html"),
    ("cdc_diabetes_living_with", "Living with diabetes", "endocrine_metabolic",
     "https://www.cdc.gov/diabetes/living-with/index.html"),
    ("cdc_diabetes_sick_days", "Managing sick days with diabetes", "endocrine_metabolic",
     "https://www.cdc.gov/diabetes/living-with/managing-sick-days.html"),
    ("cdc_diabetes_treatment", "Diabetes treatment and low blood sugar", "endocrine_metabolic",
     "https://www.cdc.gov/diabetes/treatment/index.html"),
    ("nei_pink_eye", "Pink eye (NEI)", "other",
     "https://www.nei.nih.gov/eye-health-information/eye-conditions-and-diseases/pink-eye"),
    ("nidcd_ear_infections_children", "Ear infections in children", "other",
     "https://www.nidcd.nih.gov/health/ear-infections-children"),
    ("nidcd_tinnitus", "Tinnitus (NIDCD)", "neurology",
     "https://www.nidcd.nih.gov/health/tinnitus"),
    ("fda_kids_cough_cold_medicine", "Should you give kids medicine for coughs and colds?", "respiratory",
     "https://www.fda.gov/consumers/consumer-updates/should-you-give-kids-medicine-coughs-and-colds"),
    ("fda_dont_overuse_acetaminophen", "Don't overuse acetaminophen", "other",
     "https://www.fda.gov/consumers/consumer-updates/dont-overuse-acetaminophen"),
)
# U.S. phone numbers (911, 988, 1-800) never reach the corpus: the assistant
# gives Vietnamese emergency numbers. v3 drops such lines instead of the page.
_US_PHONE = re.compile(r"\b911\b|\b988\b|1-800")
_TAIL = re.compile(r"^(Sources )?Print Share|^Facebook LinkedIn", re.I)
_JUNK = re.compile(r"^(Español|Espanol|Other languages?)$", re.I)
_POLITE_DELAY = {"www.fda.gov": 30.0}  # FDA robots.txt crawl-delay; others 2 s


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--date", required=True, help="source_last_updated (YYYY-MM-DD), the download date")
    parser.add_argument("--offline", action="store_true", help="reuse the HTML already in the raw folder")
    parser.add_argument("--version", choices=("v1", "v2", "v3"), default="v1",
                        help="v2 = CDC pages saved by the user (always offline); v3 = federal pages 2026-12-16")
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
    if args.version == "v3":
        RAW_DIR = ROOT / "data" / "external" / "selfcare_v3_raw"
        OUT_DIR = ROOT / "data" / "external" / "selfcare_v3"
        MANIFEST = ROOT / "data" / "manifests" / "selfcare_corpus_v3.json"
        pages = PAGES_V3
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    retrieved = datetime.now(timezone.utc)
    sources, skipped = [], []
    with httpx.Client(timeout=30.0, follow_redirects=True,
                      headers={"User-Agent": "Mozilla/5.0 (research prototype)"}) as client:
        for suffix, title, domain, url in pages:
            host = url.split("/")[2]
            org = INSTITUTES[host]
            raw = RAW_DIR / f"{suffix}.html"
            if not args.offline:
                if args.version == "v3":
                    import time
                    time.sleep(_POLITE_DELAY.get(host, 2.0))
                response = client.get(url)
                if args.version == "v3" and response.status_code != 200:
                    skipped.append({"source_url": url, "status": response.status_code})
                    print(f"skip {suffix}: HTTP {response.status_code}")
                    continue
                response.raise_for_status()
                raw.write_bytes(response.content)
            data = raw.read_bytes()
            content = extract(data.decode("utf-8", errors="replace"))
            dropped = 0
            if args.version == "v3":
                lines = content.splitlines()
                # CDC page tail (social links, syndication) and language switch.
                cut = next((i for i, line in enumerate(lines) if _TAIL.match(line)), len(lines))
                kept = [line for line in lines[:cut] if not _US_PHONE.search(line) and not _JUNK.match(line)]
                dropped = content.count("\n") + 1 - len(kept)
                content = "\n".join(kept)
                if len(content.strip()) < 1000:
                    skipped.append({"source_url": url, "reason": "under 1000 characters after extraction"})
                    print(f"skip {suffix}: too short")
                    continue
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
                "characters": len(content), **({"us_phone_lines_dropped": dropped} if dropped else {}),
            })
            print(f"{doc.document_id}: {len(content)} chars")
    MANIFEST.write_text(json.dumps({
        "corpus": f"selfcare_corpus_{args.version}",
        "built_at": retrieved.isoformat(),
        "builder": "scripts/build_selfcare_corpus.py",
        "approval": "symptom management plan, user approval 2026-12-10 (sources NIDDK, NIDCR, NIDCD, NEI, NIAMS, CDC, FDA)",
        "sources": sources,
        **({"skipped": skipped} if skipped else {}),
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("documents:", len(sources), "->", MANIFEST.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
