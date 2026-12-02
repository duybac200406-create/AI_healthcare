"""Build the Psychology Support knowledge corpus v1 (user approval 2026-12-03, sources A-E).

Sources and licences (checked 2026-12-03, recorded on every document):
  A  MedlinePlus mental-health topic summaries, copied from the existing
     medlineplus_full_v1 corpus (public domain, NLM).
  B  NIMH health topics and publications, text only (public domain; NIMH
     copyright policy at https://www.nimh.nih.gov/reprints). Images not used.
  C  VA National Center for PTSD self-help pages (VA copyright policy,
     https://department.va.gov/copyright-policy/: government-produced
     materials are not copyright protected).
  D  SAMHSA: approved, but samhsa.gov answers HTTP 403 to automated
     downloads; not included (no circumvention).
  E  WHO "Doing what matters in times of stress" (2020), CC BY-NC-SA 3.0 IGO,
     and its Vietnamese translation by OUCRU Vietnam (2021), CC BY-NC-SA 3.0
     ("not created by WHO"). Non-commercial research use, share-alike.

Content rules (fixed before indexing):
  * Paragraphs giving US crisis numbers (988, 911, crisis lines, phone
    numbers) are removed: users are in Vietnam and crisis messages get the
    fixed safety response, never retrieval.
  * Topics excluded from v1: Suicide, Self-Harm, Antidepressants and alcohol
    treatment (crisis handling is deterministic; no medication advice).

Outputs (data/external/ is git-ignored; the manifest is committed):
  data/external/psychology_v1/raw/      downloaded HTML (PDFs are in who_dwm_v1/raw)
  data/external/psychology_v1/docs/     one MedicalDocument JSON per document
  data/manifests/psychology_corpus_v1.json

Usage (repository root):
    python -I scripts/build_psychology_corpus.py
"""

from __future__ import annotations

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

OUT = ROOT / "data" / "external" / "psychology_v1"
RAW, DOCS = OUT / "raw", OUT / "docs"
WHO_RAW = ROOT / "data" / "external" / "who_dwm_v1" / "raw"
MPLUS = ROOT / "data" / "external" / "medlineplus_full_v1"
MANIFEST = ROOT / "data" / "manifests" / "psychology_corpus_v1.json"
USER_AGENT = "Mozilla/5.0 (research corpus builder; non-commercial)"

LICENSES = {
    "nimh": "Public domain - National Institute of Mental Health (NIMH) text, images not reused. "
            "Attribution: Source: National Institute of Mental Health.",
    "va": "Public domain - U.S. Department of Veterans Affairs, National Center for PTSD "
          "(VA copyright policy 2023). Attribution: Source: National Center for PTSD.",
    "who_en": "CC BY-NC-SA 3.0 IGO - World Health Organization 2020, Doing what matters in times of "
              "stress. Non-commercial, attribution, share-alike.",
    "who_vi": "CC BY-NC-SA 3.0 - Vietnamese translation by OUCRU Vietnam 2021, not created by WHO. "
              "Original: WHO 2020, CC BY-NC-SA 3.0 IGO.",
}
SOURCE_NAMES = {
    "nimh": "National Institute of Mental Health (NIMH)",
    "va": "National Center for PTSD, U.S. Department of Veterans Affairs",
    "who_en": "World Health Organization",
    "who_vi": "World Health Organization (Vietnamese translation: OUCRU Vietnam)",
}

NIMH = "https://www.nimh.nih.gov/health/"
NIMH_PAGES = [
    "topics/caring-for-your-mental-health", "publications/so-stressed-out-fact-sheet",
    "topics/depression", "topics/anxiety-disorders", "publications/generalized-anxiety-disorder-gad",
    "publications/panic-disorder-when-fear-overwhelms",
    "publications/social-anxiety-disorder-more-than-just-shyness",
    "topics/post-traumatic-stress-disorder-ptsd", "topics/coping-with-traumatic-events",
    "publications/my-mental-health-do-i-need-help", "publications/perinatal-depression",
    "publications/teen-depression", "publications/depression-in-women",
    "publications/chronic-illness-mental-health", "topics/obsessive-compulsive-disorder-ocd",
]
VA = "https://www.ptsd.va.gov/"
VA_PAGES = [
    "gethelp/coping_stress_reactions.asp", "gethelp/negative_coping.asp",
    "understand/related/anger.asp", "understand/related/sleep_problems.asp",
    "understand/related/depression_trauma.asp", "understand/isitptsd/common_reactions.asp",
    "family/how_help.asp",
]
MPLUS_TOPICS = [
    "Anxiety", "Stress", "Insomnia", "Healthy Sleep", "Panic Disorder", "Post-Traumatic Stress Disorder",
    "Bereavement", "How to Improve Mental Health", "Mental Health", "Coping with Chronic Illness",
    "Coping with Disasters", "Teen Depression", "Postpartum Depression", "Older Adult Mental Health",
    "Child Mental Health", "Teen Mental Health", "Eating Disorders", "Bipolar Disorder", "Mental Disorders",
    "Sleep Disorders",
]
WHO_FILES = {"who_en": "9789240003910-eng.pdf", "who_vi": "9789240003910-vie.pdf"}
WHO_URL = "https://iris.who.int/handle/10665/331901"

_CRISIS = re.compile(r"\b988\b|\b911\b|crisis line|lifeline|call or text|1-800|\(\d{3}\)\s*\d{3}|text to \d", re.I)
_DROP_LINES = {"download pdf", "en español", "available en español", "reading time: minutes", "video", "share"}


class _Blocks(HTMLParser):
    BLOCK = {"h1", "h2", "h3", "h4", "p", "li"}
    SKIP = {"script", "style", "nav", "footer", "header"}

    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[tuple[str, str]] = []
        self._cur: list | None = None
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        if tag in self.BLOCK and not self._skip:
            self._cur = [tag, []]

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        if self._cur and tag == self._cur[0]:
            text = re.sub(r"\s+", " ", "".join(self._cur[1])).strip()
            if text:
                self.blocks.append((tag, text))
            self._cur = None

    def handle_data(self, data):
        if self._cur is not None and not self._skip:
            self._cur[1].append(data)


def _blocks(html: str) -> list[tuple[str, str]]:
    parser = _Blocks()
    parser.feed(html)
    return parser.blocks


def _nimh_content(blocks):
    start = next(i for i, (t, _) in enumerate(blocks) if t == "h1")
    title, body = blocks[start][1], []
    for tag, text in blocks[start + 1:]:
        if (tag == "h2" and text in {"More Resources", "Reprints", "Share"}) or text.startswith("U.S. DEPARTMENT"):
            break
        body.append((tag, text))
    return title, body


def _va_content(blocks):
    start = next(i for i, (t, _) in enumerate(blocks) if t == "h2")
    title, body = blocks[start][1], []
    for tag, text in blocks[start + 1:]:
        if text.startswith("You May Also Be Interested In"):
            break
        if tag == "h2" and text == title:
            continue
        body.append((tag, text))
    if title.startswith("Page Not Found"):
        raise RuntimeError("VA page not found")
    return title, body


def _render(body) -> tuple[str, int]:
    lines, dropped = [], 0
    for tag, text in body:
        if text.casefold() in _DROP_LINES:
            continue
        if _CRISIS.search(text):
            dropped += 1
            continue
        lines.append(f"- {text}" if tag == "li" else text)
    return "\n".join(lines), dropped


def _fetch(client: httpx.Client, url: str, name: str) -> str:
    path = RAW / name
    if not path.exists():
        response = client.get(url)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path.read_text(encoding="utf-8", errors="replace")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")[:80]


# --- WHO PDF -----------------------------------------------------------------
_PART = re.compile(r"^(\d+\s+)?(Part|Phần)\s*(\d)\b")
_DIVIDER = re.compile(r"\b(Part|Phần)\s*(\d)\s+[A-ZÀ-Ỹ]{3}")
_SUMMARY = re.compile(r"^(\d+\s+)?(Tool 1|Tóm tắt Công cụ 1)")
_INTRO = re.compile(r"^(\d+\s+)?(If you are experiencing stress|Nếu bạn đang cảm thấy căng thẳng)")
_PART_NAMES = {
    "who_en": {0: "Introduction", 1: "Part 1: Grounding", 2: "Part 2: Unhooking", 3: "Part 3: Acting on your values",
               4: "Part 4: Being kind", 5: "Part 5: Making room", 6: "Summary of the five tools"},
    "who_vi": {0: "Giới thiệu", 1: "Phần 1: Tiếp đất", 2: "Phần 2: Tháo móc", 3: "Phần 3: Hành động theo giá trị",
               4: "Phần 4: Hãy tử tế", 5: "Phần 5: Dọn chỗ", 6: "Tóm tắt năm công cụ"},
}


_RUNNING_HEADER = re.compile(
    r"(Phần|Part)\s*\d\s*:?\s*(TIẾP ĐẤT|THÁO MÓC|HÀNH ĐỘNG TRÊN CÁC GIÁ TRỊ( CỦA BẠN)?|HÀNH ĐỘNG|HÃY TỬ TẾ|"
    r"DỌN CHỖ|GROUNDING|UNHOOKING|ACTING ON YOUR VALUES|BEING KIND|MAKING ROOM)(\s+(GROUNDING|UNHOOKING|"
    r"ACTING ON YOUR VALUES|BEING KIND|MAKING ROOM))?")


def _clean_page(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = _RUNNING_HEADER.sub(" ", text)
    text = re.sub(r"\b\d{1,3}[A-Z]\b", "", text)  # panel codes (1G, 44B)
    text = re.sub(r"^\s*\d{1,3}\s+|\s+\d{1,3}\s*$", " ", text)  # page number at either end
    return re.sub(r"\s{2,}", " ", text).strip()


def _who_sections(kind: str) -> dict[int, list[str]]:
    import pypdf

    reader = pypdf.PdfReader(str(WHO_RAW / WHO_FILES[kind]))
    pages = [re.sub(r"\s+", " ", p.extract_text() or "").strip() for p in reader.pages]
    sections: dict[int, list[str]] = {}
    current = None
    for text in pages:
        if _INTRO.match(text):
            current = 0
        elif len(text) <= 120 and _DIVIDER.search(text):
            # Divider page with leftover artwork labels ("44B NOTICE ... Part 3 ACTING ...").
            current = int(_DIVIDER.search(text).group(2))
            continue
        elif _PART.match(text):
            # Every page of a part starts with its running header ("Phần 3: ...",
            # sometimes after the page number); a short page is the divider.
            current = int(_PART.match(text).group(3))
            if len(text) <= 40:
                continue
        elif _SUMMARY.match(text):
            current = 6
        elif current == 6 and not re.match(r"^(\d+\s+)?(Tool|Tóm tắt)", text):
            current = None  # back cover
        if current is not None and text:
            cleaned = _clean_page(text)
            if len(cleaned) > 30:
                sections.setdefault(current, []).append(cleaned)
    return sections


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    RAW.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    docs: list[tuple[MedicalDocument, dict]] = []

    with httpx.Client(timeout=60.0, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
        for kind, base, pages, extract in (("nimh", NIMH, NIMH_PAGES, _nimh_content),
                                           ("va", VA, VA_PAGES, _va_content)):
            for page in pages:
                url = base + page
                raw_name = f"{kind}_{_slug(page)}.html"
                html = _fetch(client, url, raw_name)
                title, body = extract(_blocks(html))
                content, dropped = _render(body)
                doc = MedicalDocument(
                    document_id=f"doc_psy_{kind}_{_slug(page.rsplit('/', 1)[-1].removesuffix('.asp'))}",
                    title=title, source_type="public_health_guidance", medical_domain="mental_health",
                    source_name=SOURCE_NAMES[kind], source_url=url, retrieved_at=now, language="en",
                    license=LICENSES[kind], content=content)
                docs.append((doc, {"raw_file": raw_name, "raw_sha256": _sha((RAW / raw_name).read_bytes()),
                                   "crisis_paragraphs_removed": dropped}))

    for kind in ("who_en", "who_vi"):
        for index, pages in sorted(_who_sections(kind).items()):
            title = _PART_NAMES[kind][index]
            doc = MedicalDocument(
                document_id=f"doc_psy_{kind}_dwm_{index}",
                title=("Doing What Matters in Times of Stress - " if kind == "who_en"
                       else "Những việc cần làm khi căng thẳng - ") + title,
                source_type="public_health_guidance", medical_domain="mental_health",
                source_name=SOURCE_NAMES[kind], source_url=WHO_URL, publication_date="2020-01-01" if kind == "who_en" else None,
                retrieved_at=now, language="en" if kind == "who_en" else "vi", license=LICENSES[kind],
                content="\n".join(pages))
            docs.append((doc, {"raw_file": f"who_dwm_v1/raw/{WHO_FILES[kind]}",
                               "raw_sha256": _sha((WHO_RAW / WHO_FILES[kind]).read_bytes()),
                               "pages": len(pages)}))

    wanted = {t.casefold() for t in MPLUS_TOPICS}
    found = set()
    for path in sorted(MPLUS.glob("*.json")):
        source = json.loads(path.read_text(encoding="utf-8"))
        if source["title"].casefold() not in wanted:
            continue
        found.add(source["title"].casefold())
        content, dropped = _render([("p", line) for line in source["content"].splitlines() if line.strip()])
        source.update(document_id=source["document_id"].replace("doc_mplus_", "doc_psy_mplus_", 1), content=content,
                      medical_domain="mental_health")
        doc = MedicalDocument.model_validate(source)
        docs.append((doc, {"copied_from": f"medlineplus_full_v1/{path.name}",
                           "source_sha256": _sha(path.read_bytes()), "crisis_paragraphs_removed": dropped}))
    missing = wanted - found
    if missing:
        print("MedlinePlus topics not found:", sorted(missing))

    for old in DOCS.glob("*.json"):
        old.unlink()  # this script owns the folder; rebuilt from the cached raw files
    entries = []
    for doc, extra in docs:
        data = doc.model_dump(mode="json")
        payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        (DOCS / f"{doc.document_id}.json").write_bytes(payload)
        entries.append({"document_id": doc.document_id, "title": doc.title, "language": doc.language,
                        "medical_domain": doc.medical_domain, "source_url": str(doc.source_url),
                        "license": doc.license, "chars": len(doc.content), "document_sha256": _sha(payload), **extra})
        print(f"{doc.document_id:<55} {doc.language} {len(doc.content):>6} chars  {doc.title[:50]}")
    MANIFEST.write_text(json.dumps({
        "name": "psychology_corpus_v1", "built_at": now.isoformat(), "builder": "scripts/build_psychology_corpus.py",
        "approval": "user approved sources A-E on 2026-12-03; D (SAMHSA) not included: HTTP 403 to automated download",
        "excluded_topics": ["Suicide", "Self-Harm", "Antidepressants", "Alcohol Use Disorder (AUD) Treatment"],
        "content_rules": "paragraphs with US crisis numbers removed; WHO PDF text extracted with pypdf",
        "sources": entries}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("documents:", len(entries), "| manifest:", MANIFEST.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
