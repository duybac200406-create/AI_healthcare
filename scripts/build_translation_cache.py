"""Offline EN->VI translation cache for lever E (contract latency_frame_v2_contract_v1).

Every sentence segment of the default Medical RAG collection is translated once
by Hunyuan-MT through the production MedicalTranslator (glossary check and its
single retry included). At answer time the Vietnamese text is read from this
cache, so no live translation and no GPU model swap is needed.

Segments are split exactly like agents/consistency.py (sentence ends and line
breaks). The cache lives under data/local/ (git-ignored). The run is resumable:
a segment already in the cache is skipped. The progress log holds counts only.

    $env:PYTHONPATH = "src"
    python scripts/build_translation_cache.py --priority      # docs retrieved for dev/benchmark/demo questions
    python scripts/build_translation_cache.py --all           # every remaining segment
    python scripts/build_translation_cache.py --stats
    python scripts/build_translation_cache.py --all --collection <name>   # another collection, same cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "local" / "translation_cache"
DB_PATH = CACHE_DIR / "segments_hunyuan_v1.sqlite3"
LOG_PATH = CACHE_DIR / "progress.log"
PRIORITY_DOCS = CACHE_DIR / "priority_docs.json"
COLLECTION = "medical_knowledge_bge_m3_niddk_nhlbi_medlineplus_selfcare_v2"
QDRANT = "http://127.0.0.1:6333"
OLLAMA = "http://127.0.0.1:11434"
SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")  # same as agents/consistency.py
MIN_CHARS = 3

# Synthetic questions already in the repository (dev sets, latency benchmark, demo script).
DEMO_QUESTIONS = [
    "Viêm gan B lây qua những đường nào?",
    "Bệnh tăng huyết áp là gì và người bị tăng huyết áp cần theo dõi những gì?",
    "Châm cứu có chữa khỏi bệnh trĩ không?",
    "Sau mỗi bữa ăn tôi hay bị ợ nóng, nóng rát sau xương ức, nên làm gì?",
    "Tôi bị chó hàng xóm cắn vào bắp chân, chảy máu ít, chưa tiêm phòng dại bao giờ.",
    "Sỏi mật là gì?", "Sỏi mật có nguy hiểm không?", "Thế còn viêm ruột thừa thì sao?",
    "Tôi bị táo bón cả tuần nay, nên làm gì?", "Tai tôi bị ù mấy hôm nay.",
]


def segments(text: str) -> list[str]:
    return [s.strip() for s in SPLIT.split(text or "") if len(s.strip()) >= MIN_CHARS]


def key(segment: str) -> str:
    return hashlib.sha256(segment.encode("utf-8")).hexdigest()


def open_db() -> sqlite3.Connection:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.execute("""CREATE TABLE IF NOT EXISTS segment (
        key TEXT PRIMARY KEY, en TEXT NOT NULL, vi TEXT, status TEXT NOT NULL,
        retried INTEGER NOT NULL, model TEXT NOT NULL, seconds REAL, created TEXT NOT NULL)""")
    return db


def log(message: str) -> None:
    line = f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def scroll(filter_: dict | None = None) -> list[dict]:
    out, offset = [], None
    with httpx.Client(timeout=120) as client:
        while True:
            body = {"limit": 512, "with_payload": ["content", "document_id", "chunk_index"], "with_vector": False}
            if filter_:
                body["filter"] = filter_
            if offset is not None:
                body["offset"] = offset
            result = client.post(f"{QDRANT}/collections/{COLLECTION}/points/scroll", json=body).json()["result"]
            out += [p["payload"] for p in result["points"] if (p.get("payload") or {}).get("content")]
            offset = result.get("next_page_offset")
            if offset is None:
                return out


def ordered_segments(chunks: list[dict]) -> list[str]:
    chunks = sorted(chunks, key=lambda c: (c.get("document_id") or "", c.get("chunk_index") or 0))
    return list(dict.fromkeys(s for c in chunks for s in segments(c["content"])))


def unload(models: list[str]) -> None:
    """Free VRAM so Hunyuan runs fully on the GPU (a resident qwen3 made it 4x slower)."""
    with httpx.Client(timeout=60) as client:
        for model in models:
            try:
                client.post(f"{OLLAMA}/api/generate", json={"model": model, "keep_alive": 0})
            except httpx.HTTPError:
                pass


def find_priority_docs() -> list[str]:
    """Documents the production retriever returns for the repository's questions, plus gold ids."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from benchmark_latency import TURNS, TURNS_V2_EXTRA

    from ai_healthcare.services.runtime import RuntimeConfig, build_runtime

    questions = [t[2] for t in TURNS + TURNS_V2_EXTRA] + DEMO_QUESTIONS
    docs: set[str] = set()
    evaluation = ROOT / "data" / "evaluation"
    for line in (evaluation / "medical_rag_vi_dev_v2.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        questions.append(item["question"])
        docs.update(item.get("expected_doc_ids") or [])
    for line in (evaluation / "symptom_otc_dev_v1.jsonl").read_text(encoding="utf-8").splitlines():
        questions.append(json.loads(line)["text"])
    for name in ("followup_retrieval_vi_dev_v2.jsonl",):
        for line in (evaluation / name).read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            docs.update(item.get("gold_doc_ids") or [])
    runtime = build_runtime(RuntimeConfig.from_env())
    try:
        rag = runtime.service._rag_agent
        for n, question in enumerate(dict.fromkeys(questions), 1):
            hits = rag._retriever.retrieve(question, top_k=rag._top_k, filters=None,
                                           score_threshold=rag._score_threshold)
            docs.update(h.document_id for h in hits)
            if n % 20 == 0:
                log(f"priority retrieval {n}/{len(questions)} docs={len(docs)}")
    finally:
        runtime.close()
    return sorted(docs)


def translate(todo: list[str], db: sqlite3.Connection, label: str) -> None:
    from ai_healthcare.services.medical_translator import MedicalTranslator, MedicalTranslatorError

    done = {row[0] for row in db.execute("SELECT key FROM segment")}
    todo = [s for s in todo if key(s) not in done]
    log(f"{label}: {len(todo)} segments to translate ({len(done)} already cached)")
    if not todo:
        return
    unload(["qwen3:8b", "bge-m3:latest"])
    translator = MedicalTranslator()
    started, failed, errors = time.perf_counter(), 0, 0
    try:
        for n, segment in enumerate(todo, 1):
            t0 = time.perf_counter()
            try:
                result = translator.translate(segment)
            except MedicalTranslatorError as exc:
                errors += 1
                log(f"{label}: translator error {type(exc).__name__} at {n}; retry in 30 s")
                time.sleep(30)
                if errors > 50:
                    raise
                continue
            status = "ok" if result.text else "failed"
            failed += status == "failed"
            db.execute("INSERT OR REPLACE INTO segment VALUES (?,?,?,?,?,?,?,?)",
                       (key(segment), segment, result.text, status, int(result.retried), translator.model,
                        round(time.perf_counter() - t0, 3), datetime.now(timezone.utc).isoformat()))
            if n % 50 == 0 or n == len(todo):
                db.commit()
            if n % 500 == 0 or n == len(todo):
                rate = (time.perf_counter() - started) / n
                log(f"{label}: {n}/{len(todo)} done, failed={failed}, errors={errors}, "
                    f"{rate:.2f} s/segment, eta {(len(todo) - n) * rate / 3600:.1f} h")
    finally:
        db.commit()
        translator.close()


def stats(db: sqlite3.Connection) -> None:
    rows = dict(db.execute("SELECT status, COUNT(*) FROM segment GROUP BY status").fetchall())
    retried = db.execute("SELECT COUNT(*) FROM segment WHERE retried = 1").fetchone()[0]
    print(json.dumps({"cached": sum(rows.values()), "by_status": rows, "retried": retried}))


def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs (no power setting is changed;
    the request ends with the process)."""
    if sys.platform == "win32":
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main() -> int:
    global COLLECTION
    sys.stdout.reconfigure(encoding="utf-8")
    keep_awake()
    parser = argparse.ArgumentParser()
    parser.add_argument("--priority", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="translate at most N segments (smoke test)")
    parser.add_argument("--collection", default=COLLECTION, help="Qdrant collection to read segments from")
    args = parser.parse_args()
    COLLECTION = args.collection
    db = open_db()
    try:
        if args.priority:
            if PRIORITY_DOCS.exists():
                docs = json.loads(PRIORITY_DOCS.read_text(encoding="utf-8"))
            else:
                docs = find_priority_docs()
                PRIORITY_DOCS.write_text(json.dumps(docs), encoding="utf-8")
            log(f"priority: {len(docs)} documents")
            chunks = [c for c in scroll() if c.get("document_id") in set(docs)]
            todo = ordered_segments(chunks)
            translate(todo[: args.limit] if args.limit else todo, db, "priority")
        if args.all:
            todo = ordered_segments(scroll())
            translate(todo[: args.limit] if args.limit else todo, db, "all")
        if args.stats or not (args.priority or args.all):
            stats(db)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
