"""Build the retrieval gold sets of step 0 (post-demo plan, 2026-12-12).

1. ``retrieval_gold_mplus_synonyms_v1``: MedQuAD (CC BY 4.0) MedlinePlus
   health-topic questions, rewritten with a *synonym* of the topic that shares
   no word with the topic name ("What is (are) Bellyache ?" for Abdominal
   Pain). The plain template names the page title, which makes retrieval
   trivial; the synonym tests vocabulary mismatch instead. Gold = the
   MedlinePlus page in the default collection (mapped by URL slug).
   Split with a fixed seed into dev (150) and held-out (150). The held-out file
   is written but never printed; the contract records its SHA-256.
2. ``medical_rag_vi_dev_v2`` topic equivalents: the 2026-11 gold ids name
   NIDDK/NHLBI pages; the MedlinePlus page with the same title (case-folded)
   is accepted as the same topic. Pages that are only related (snoring for
   sleep apnea) are not equivalents.

Read-only against Qdrant. Usage:
    python scripts/build_retrieval_gold.py
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
MEDQUAD_ZIP = ROOT / "data" / "external" / "medical_qa" / "MedQuAD-master.zip"
COLLECTION = "medical_knowledge_bge_m3_niddk_nhlbi_medlineplus_selfcare_v2"
QDRANT = "http://localhost:6333"
EVAL = ROOT / "data" / "evaluation"
SEED = 20261212
N_DEV, N_HELDOUT = 150, 150


def collection_docs() -> dict[str, dict]:
    docs: dict[str, dict] = {}
    offset = None
    with httpx.Client(timeout=60) as client:
        while True:
            body = {"limit": 1000, "with_payload": ["document_id", "title", "content"], "with_vector": False}
            if offset is not None:
                body["offset"] = offset
            result = client.post(f"{QDRANT}/collections/{COLLECTION}/points/scroll", json=body).json()["result"]
            for point in result["points"]:
                p = point["payload"]
                doc = docs.setdefault(p["document_id"], {"title": "", "text": []})
                doc["title"] = doc["title"] or (p.get("title") or "").strip()  # some chunks carry no title
                doc["text"].append(p.get("content") or "")
            offset = result.get("next_page_offset")
            if offset is None:
                return docs


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", text.casefold()))


def synonym_items(docs: dict[str, dict]) -> list[dict]:
    items = []
    with zipfile.ZipFile(MEDQUAD_ZIP) as z:
        for name in sorted(z.namelist()):
            if "4_MPlus_Health_Topics_QA/" not in name or not name.endswith(".xml"):
                continue
            root = ET.fromstring(z.read(name))
            slug = root.get("url", "").rstrip("/").split("/")[-1].removesuffix(".html")
            doc_id = f"doc_mplus_{slug}"
            if doc_id not in docs:
                continue
            focus = (root.findtext("Focus") or "").strip()
            synonyms = sorted({s.text.strip() for s in root.iter("Synonym") if s.text and s.text.strip()})
            distinct = [s for s in synonyms if not (words(s) & words(focus)) and words(s)]
            if not distinct:
                continue
            synonym = random.Random(f"{SEED}-{doc_id}").choice(distinct)
            page = " ".join(docs[doc_id]["text"]).casefold()
            items.append({
                "id": f"MPS-{root.get('id')}",
                "question": f"What is (are) {synonym} ?",
                "focus": focus,
                "synonym": synonym,
                "gold_doc_ids": [doc_id],
                "synonym_in_page": synonym.casefold() in page,
                "source": f"MedQuAD {name.split('/', 1)[1]} (CC BY 4.0)",
            })
    return items


def vi_equivalents(docs: dict[str, dict]) -> dict[str, list[str]]:
    by_title: dict[str, list[str]] = {}
    for doc_id, doc in docs.items():
        if doc["title"]:  # an empty title is not a topic
            by_title.setdefault(" ".join(doc["title"].casefold().split()), []).append(doc_id)
    out: dict[str, list[str]] = {}
    for line in (EVAL / "medical_rag_vi_dev_v2.jsonl").read_text(encoding="utf-8").splitlines():
        for gold in json.loads(line).get("expected_doc_ids") or []:
            title = " ".join(docs.get(gold, {}).get("title", "").casefold().split())
            if not title:
                continue
            same = sorted(d for d in by_title.get(title, []) if d != gold)
            if same:
                out[gold] = same
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    docs = collection_docs()
    items = synonym_items(docs)
    random.Random(SEED).shuffle(items)
    dev, heldout = items[:N_DEV], items[N_DEV:N_DEV + N_HELDOUT]
    dev_path = EVAL / "retrieval_gold_mplus_synonyms_v1_dev.jsonl"
    held_path = EVAL / "retrieval_gold_mplus_synonyms_v1_heldout.jsonl"
    for path, rows in ((dev_path, dev), (held_path, heldout)):
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    equivalents = vi_equivalents(docs)
    contract = {
        "name": "retrieval_gold_contract_v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "collection": COLLECTION,
        "sets": {
            "mplus_synonyms_dev": {"path": dev_path.relative_to(ROOT).as_posix(), "items": len(dev)},
            "mplus_synonyms_heldout": {
                "path": held_path.relative_to(ROOT).as_posix(), "items": len(heldout),
                "sha256": hashlib.sha256(held_path.read_bytes()).hexdigest(),
                "rule": "Not opened or printed by Claude; used once per adopted change, after dev decisions are fixed.",
            },
            "vi_dev_v2": {"path": "data/evaluation/medical_rag_vi_dev_v2.jsonl", "items": 30,
                          "note": "16 in scope with gold ids, 14 out of scope"},
        },
        "candidates_with_distinct_synonym": len(items) + 0,
        "vi_dev_v2_topic_equivalents": equivalents,
        "metrics": {
            "best_doc_accuracy": "share of in-scope items whose first returned chunk (the document the model reads) is a gold or equivalent page",
            "passed_threshold": "share of items with at least one chunk at cosine >= 0.62",
            "gold_in_top5_docs / gold_in_top20_chunks": "gold page among the 5 best pages (by best chunk score) / among the 20 nearest chunks: the headroom a reranker can use",
            "mrr_docs": "mean reciprocal rank of the gold page among candidate pages",
            "out_of_scope_leaks": "out-of-scope items (vi_dev_v2) that pass the threshold",
        },
        "limitations": [
            "MedQuAD questions are English and templated; synonyms often appear in the page's 'Also called' line (synonym_in_page), which makes retrieval easier than real questions.",
            "Scores compare configurations; they are not proof of answer quality.",
        ],
    }
    (EVAL / "retrieval_gold_contract_v1.json").write_text(json.dumps(contract, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"candidates {len(items)}: dev {len(dev)}, held-out {len(heldout)} (not printed)")
    print(f"dev synonym_in_page: {sum(r['synonym_in_page'] for r in dev)}/{len(dev)}")
    print("vi_dev_v2 equivalents:", json.dumps(equivalents, ensure_ascii=False))
    for row in dev[:5]:
        print("dev sample:", row["question"], "->", row["gold_doc_ids"][0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
