"""Dev tuning for the Medical RAG retrieval fix (query mode and score threshold).

Contract: data/evaluation/medical_rag_retrieval_fix_contract_v1.json. Retrieval
only (no answer generation). For each dev item: translate once, search with
the original query and with the English query (top 8, no threshold), merge for
"both", record ranks and top-1 scores per mode. Then applies the
pre-registered selection rules. Output contains ids, document ids, ranks and
scores only, never question text or translations.

Usage (PowerShell, repository root; needs Ollama and Qdrant):
    python scripts/tune_medical_rag_retrieval.py --data <dev1.jsonl> --data <dev2.jsonl>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

CONTRACT = ROOT / "data" / "evaluation" / "medical_rag_retrieval_fix_contract_v1.json"
TOP_K = 8
MODES = ("original", "english", "both")
LLM_CALLS = {"original": 0, "english": 1, "both": 1}


def _evaluator():
    spec = importlib.util.spec_from_file_location("r2", ROOT / "scripts" / "evaluate_medical_rag_vi.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def mode_metrics(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    ins = [r for r in rows if r["in_scope"]]
    ranks = [r[mode]["rank"] for r in ins]
    n = len(ins)
    out = {f"hit_at_{k}": round(sum(1 for x in ranks if x is not None and x <= k) / n, 4) for k in (1, 3, 8)}
    out["mrr_at_8"] = round(sum(1 / x for x in ranks if x is not None and x <= 8) / n, 4)
    out["missed_ids"] = [r["id"] for r in ins if r[mode]["rank"] is None]
    return out


def choose_mode(metrics: dict[str, dict[str, Any]]) -> str:
    return max(MODES, key=lambda m: (metrics[m]["hit_at_8"], metrics[m]["hit_at_1"], -LLM_CALLS[m],
                                     m == "original"))


def threshold_sweep(rows: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    hits = [r[mode]["top1"] for r in rows if r["in_scope"] and r[mode]["rank"] is not None]
    outs = [r[mode]["top1"] for r in rows if not r["in_scope"]]
    misses = [r[mode]["top1"] for r in rows if r["in_scope"] and r[mode]["rank"] is None]
    table = []
    for step in range(30, 81):
        x = step / 100
        table.append({
            "x": x,
            "in_scope_hits_kept": round(sum(s >= x for s in hits) / len(hits), 4) if hits else None,
            "out_of_scope_rejected": round(sum(s < x for s in outs) / len(outs), 4) if outs else None,
            "in_scope_misses_rejected": round(sum(s < x for s in misses) / len(misses), 4) if misses else None,
        })
    return table


def choose_threshold(table: list[dict[str, Any]], keep_min: float = 0.90) -> float | None:
    ok = [row["x"] for row in table if row["in_scope_hits_kept"] is not None and row["in_scope_hits_kept"] >= keep_min]
    return max(ok) if ok else None


def translator_prompt_path(restore_first: bool) -> Path:
    from ai_healthcare.retrieval.query_translation import (
        DEFAULT_TRANSLATION_PROMPT_PATH,
        RESTORE_TRANSLATION_PROMPT_PATH,
    )
    return RESTORE_TRANSLATION_PROMPT_PATH if restore_first else DEFAULT_TRANSLATION_PROMPT_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--restore-first", action="store_true",
                        help="translation variant V1: restore diacritics, then translate")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    r2 = _evaluator()
    from ai_healthcare.evaluation.provenance import code_provenance, ollama_model_info, sha256_file
    from ai_healthcare.providers.ollama_embedding_provider import OllamaEmbeddingProvider
    from ai_healthcare.providers.ollama_provider import OllamaProvider
    from ai_healthcare.retrieval.dense_retriever import DenseRetriever
    from ai_healthcare.retrieval.query_translation import QueryTranslator, merge_results
    from ai_healthcare.schemas.vector import VectorStoreConfig
    from ai_healthcare.services.runtime import RuntimeConfig
    from ai_healthcare.vectorstores.qdrant_store import QdrantVectorStore

    known = r2.catalog_ids()
    items, sources = [], []
    for path in args.data:
        loaded = r2.load_items(path, known)
        items.extend(loaded)
        sources.append({"file": path.name, "sha256": sha256_file(path), "items": len(loaded)})
    if len({i["id"] for i in items}) != len(items):
        parser.error("duplicate ids across files")
    print(f"items={len(items)} in_scope={sum(i['in_scope'] for i in items)}")

    config = RuntimeConfig.from_env()
    llm = OllamaProvider(base_url=config.ollama_url, model=config.chat_model)
    embedder = OllamaEmbeddingProvider(base_url=config.ollama_url, model=config.embedding_model)
    store = QdrantVectorStore(url=config.qdrant_url, config=VectorStoreConfig(
        collection_name=config.collection, vector_size=1024, distance="cosine",
        embedding_model=config.embedding_model))
    dense = DenseRetriever(embedding_provider=embedder, vector_store=store)
    translator = QueryTranslator(provider=llm, restore_first=args.restore_first)
    rows, latencies = [], []
    started = time.perf_counter()
    try:
        for item in items:
            english = translator.translate(item["question"])
            latencies.append(translator.last_latency_ms)
            original = dense.retrieve(item["question"], top_k=TOP_K)
            translated = dense.retrieve(english, top_k=TOP_K) if english else original
            results = {"original": original, "english": translated,
                       "both": merge_results(original, translated, TOP_K)}
            row: dict[str, Any] = {"id": item["id"], "in_scope": item["in_scope"],
                                   "translated": english is not None}
            for mode, res in results.items():
                docs = [r.document_id for r in res]
                row[mode] = {"rank": r2.first_hit_rank(docs, item["expected_doc_ids"]) if item["in_scope"] else None,
                             "top1": round(res[0].score, 4) if res else 0.0,
                             "docs": list(dict.fromkeys(docs))[:3]}
            rows.append(row)
            print(f"{row['id']:>8} in={row['in_scope']!s:5} " + " ".join(
                f"{m}=r{row[m]['rank']}/{row[m]['top1']}" for m in MODES), flush=True)
    finally:
        for closable in (llm, embedder, store):
            closable.close()

    metrics = {m: mode_metrics(rows, m) for m in MODES}
    mode = choose_mode(metrics)
    table = threshold_sweep(rows, mode)
    x = choose_threshold(table)
    created = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary = {
        "evaluation": "medical_rag_retrieval_dev", "created_at_utc": created,
        "elapsed_seconds": int(time.perf_counter() - started),
        "contract": {"path": CONTRACT.relative_to(ROOT).as_posix(), "sha256": sha256_file(CONTRACT)},
        "data": sources, "collection": config.collection, "top_k": TOP_K,
        "translation_restore_first": args.restore_first,
        "translation_prompt_sha256": sha256_file(translator_prompt_path(args.restore_first)),
        "code": code_provenance(), "model_info": ollama_model_info(config.ollama_url, config.chat_model),
        "translation_failures": translator.failures,
        "translation_latency_ms": r2._summary(latencies),
        "per_mode": metrics,
        "top1_by_mode": {m: {"in_scope_hit": r2._summary([r[m]["top1"] for r in rows if r["in_scope"] and r[m]["rank"]]),
                             "in_scope_miss": r2._summary([r[m]["top1"] for r in rows if r["in_scope"] and not r[m]["rank"]]),
                             "out_of_scope": r2._summary([r[m]["top1"] for r in rows if not r["in_scope"]])}
                         for m in MODES},
        "chosen_mode": mode, "chosen_threshold": x, "threshold_sweep": table,
    }
    out = ROOT / "reports" / f"medical_rag_retrieval_dev_{created}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "items.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps({k: summary[k] for k in ("per_mode", "top1_by_mode", "chosen_mode", "chosen_threshold",
                                              "translation_failures", "translation_latency_ms")}, indent=1))
    print(f"report: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
