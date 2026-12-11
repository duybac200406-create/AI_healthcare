"""Build psychology corpus v2: v1 + more MedlinePlus topics for everyday concerns.

User decision 2026-12-11: Psychology Support gets a separate, source-checked
"Thông tin tham khảo" block, so messages outside the vetted playbooks can be
answered from documents. v1 (56 documents) covers anxiety, depression, trauma,
sleep and stress; these MedlinePlus health topic summaries (approved source A,
2026-12-03; public domain) add family, parenting, caregiving, bullying,
alcohol, violence and other everyday topics. Suicide and Self-Harm are left
out on purpose: the crisis path never uses retrieval. Pages with US phone
numbers (911, 988, 1-800) are skipped and reported.

Inputs: data/external/psychology_v1/docs (v1) and data/external/medlineplus_full_v1.
Outputs: data/external/psychology_v2/docs/*.json and data/manifests/psychology_corpus_v2.json.

Usage (PowerShell, repository root):
    python -I scripts/build_psychology_corpus_v2.py
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_healthcare.schemas.document import MedicalDocument  # noqa: E402

V1_DIR = ROOT / "data" / "external" / "psychology_v1" / "docs"
V1_MANIFEST = ROOT / "data" / "manifests" / "psychology_corpus_v1.json"
MPLUS_DIR = ROOT / "data" / "external" / "medlineplus_full_v1"
OUT_DIR = ROOT / "data" / "external" / "psychology_v2" / "docs"
MANIFEST = ROOT / "data" / "manifests" / "psychology_corpus_v2.json"

# MedlinePlus topics added in v2 (file stem without "doc_mplus_").
ADDED_TOPICS: tuple[str, ...] = (
    "alcohol", "alcoholusedisorderaud", "bullyingandcyberbullying", "caregiverhealth",
    "caregivers", "childbehaviordisorders", "compulsivegambling", "familyissues",
    "intimatepartnerviolence", "mooddisorders", "parenting", "phobias",
    "seasonalaffectivedisorder", "teendevelopment", "teenviolence", "childabuse",
    "elderabuse", "alzheimerscaregivers", "cancerlivingwithcancer", "personalitydisorders",
)
US_NUMBER = re.compile(r"\b911\b|\b988\b|1-800")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    if OUT_DIR.exists():
        print(f"{OUT_DIR} exists; remove it by hand to rebuild.", file=sys.stderr)
        return 1
    OUT_DIR.mkdir(parents=True)
    v1 = json.loads(V1_MANIFEST.read_text(encoding="utf-8"))
    sources = []
    for path in sorted(V1_DIR.glob("*.json")):
        shutil.copyfile(path, OUT_DIR / path.name)
        doc = MedicalDocument.model_validate_json(path.read_text(encoding="utf-8"))
        entry = next(s for s in v1["sources"] if s["document_id"] == doc.document_id)
        sources.append({**entry, "origin": "psychology_corpus_v1"})
    v1_ids = {s["document_id"] for s in sources}
    skipped = []
    for topic in ADDED_TOPICS:
        path = MPLUS_DIR / f"doc_mplus_{topic}.json"
        original = MedicalDocument.model_validate_json(path.read_text(encoding="utf-8"))
        if US_NUMBER.search(original.content):
            skipped.append({"topic": topic, "reason": "contains a US phone number"})
            continue
        doc = original.model_copy(update={"document_id": f"doc_psy_mplus_{topic}",
                                          "medical_domain": "mental_health"})
        if doc.document_id in v1_ids:
            skipped.append({"topic": topic, "reason": "already in v1"})
            continue
        payload = doc.model_dump_json(indent=1).encode("utf-8")
        (OUT_DIR / f"{doc.document_id}.json").write_bytes(payload)
        sources.append({"document_id": doc.document_id, "title": doc.title,
                        "medical_domain": "mental_health", "source_url": str(doc.source_url),
                        "license": doc.license, "document_sha256": _sha(payload),
                        "origin": f"medlineplus_full_v1/{path.name}"})
    MANIFEST.write_text(json.dumps({
        "corpus": "psychology_corpus_v2",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "builder": "scripts/build_psychology_corpus_v2.py",
        "approval": "sources A-E approved 2026-12-03; info block approved 2026-12-11",
        "skipped": skipped,
        "sources": sources,
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("documents:", len(sources), "| added:", len(sources) - len(v1_ids), "| skipped:", skipped)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
