"""Measure retrieval against the step-0 gold sets (data/evaluation/
retrieval_gold_contract_v1.json). Uses the production retriever objects built
by build_runtime, so a later change (rerank, contextual collection) is
measured on the same path.

- English sets (MedQuAD synonyms): the document-expanding retriever, the
  stage that decides which page the model reads (no query translation).
- vi_dev_v2: the full Medical RAG retriever (user text, symptom anchoring,
  VI->EN query translation, expansion), with the contract's topic equivalents.

Reports hold ids and numbers only: reports/retrieval_gold/<stamp>_<label>/.

    $env:PYTHONPATH = "src"
    python scripts/evaluate_retrieval_gold.py --label baseline [--sets mplus_synonyms_dev,vi_dev_v2]
    python scripts/evaluate_retrieval_gold.py --compare reports/retrieval_gold/<A> reports/retrieval_gold/<B>
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "data" / "evaluation" / "retrieval_gold_contract_v1.json"
HELDOUT = "mplus_synonyms_heldout"


def find_inner(retriever, cls_name: str):
    node = retriever
    while node is not None:
        if type(node).__name__ == cls_name:
            return node
        node = getattr(node, "_inner", None)
    raise LookupError(cls_name)


def doc_ranking(chunks) -> list[str]:
    best: dict[str, float] = {}
    for c in chunks:
        best[c.document_id] = max(best.get(c.document_id, -1.0), c.score)
    return sorted(best, key=lambda d: -best[d])


def score_item(gold: set[str], hits, pool, passed: bool) -> dict:
    ranking = doc_ranking(pool)
    rank = next((i + 1 for i, d in enumerate(ranking) if d in gold), None)
    best = hits[0].document_id if hits else None
    choice = best in gold if best else False
    return {
        "passed": passed,
        "best_doc": best,
        "choice_correct": choice,
        "best_correct": passed and choice,
        "top_score": round(max((c.score for c in pool), default=0.0), 4),
        "gold_rank_docs": rank,
        "gold_in_top5_docs": rank is not None and rank <= 5,
        "gold_in_top20_chunks": rank is not None,
        "rr": 1.0 / rank if rank else 0.0,
    }


def summarize(rows: list[dict]) -> dict:
    scope = [r for r in rows if r["in_scope"]]
    out_scope = [r for r in rows if not r["in_scope"]]
    n = len(scope) or 1
    return {
        "items": len(rows), "in_scope": len(scope), "out_of_scope": len(out_scope),
        "best_doc_accuracy": round(sum(r["best_correct"] for r in scope) / n, 3),
        "choice_accuracy_any_threshold": round(sum(r["choice_correct"] for r in scope) / n, 3),
        "passed_threshold": round(sum(r["passed"] for r in scope) / n, 3),
        "gold_in_top5_docs": round(sum(r["gold_in_top5_docs"] for r in scope) / n, 3),
        "gold_in_top20_chunks": round(sum(r["gold_in_top20_chunks"] for r in scope) / n, 3),
        "mrr_docs": round(sum(r["rr"] for r in scope) / n, 3),
        "out_of_scope_leaks": sum(r["passed"] for r in out_scope),
        "median_seconds": round(statistics.median(r["seconds"] for r in rows), 2) if rows else None,
    }


def run(args: argparse.Namespace) -> Path:
    from ai_healthcare.services.runtime import RuntimeConfig, build_runtime

    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    equivalents: dict[str, list[str]] = contract["vi_dev_v2_topic_equivalents"]
    config = RuntimeConfig.from_env()
    runtime = build_runtime(config)
    rag = runtime.service._rag_agent
    full = rag._retriever
    expander = find_inner(full, "DocumentExpandingRetriever")
    dense = expander._inner
    translating = find_inner(full, "TranslatingRetriever")
    threshold, top_k = rag._score_threshold, rag._top_k
    report: dict = {"label": args.label, "collection": config.collection, "threshold": threshold, "top_k": top_k,
                    "reranker": config.rag_reranker,
                    "sets": {}}
    for set_name in args.sets.split(","):
        if set_name == HELDOUT and not args.allow_heldout:
            raise SystemExit("held-out set needs --allow-heldout (only after dev decisions are fixed)")
        path = ROOT / contract["sets"][set_name]["path"]
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            start = time.perf_counter()
            expander.last_rerank_top = None
            if set_name == "vi_dev_v2":
                in_scope = bool(item.get("in_scope"))
                gold = set(item.get("expected_doc_ids") or [])
                gold |= {e for g in list(gold) for e in equivalents.get(g, [])}
                hits = tuple(full.retrieve(item["question"], top_k=top_k, filters=None, score_threshold=threshold))
                english = translating.last_english_query or item["question"]
                pool = tuple(dense.retrieve(english, top_k=20, score_threshold=None))
            else:
                in_scope = True
                gold = set(item["gold_doc_ids"])
                # The choice is measured with no threshold, so a reranker is seen on
                # every item; passing = the dense top score reaches the threshold.
                hits = tuple(expander.retrieve(item["question"], top_k=top_k, score_threshold=None))
                pool = tuple(dense.retrieve(item["question"], top_k=20, score_threshold=None))
            if set_name == "vi_dev_v2":
                passed = bool(hits)
            else:
                passed = threshold is None or max((c.score for c in pool), default=0.0) >= threshold
            row = {"id": item["id"], "in_scope": in_scope, "gold": sorted(gold),
                   **score_item(gold, hits, pool, passed), "rerank_top": expander.last_rerank_top,
                   "seconds": round(time.perf_counter() - start, 2)}
            if "synonym_in_page" in item:
                row["synonym_in_page"] = item["synonym_in_page"]
            rows.append(row)
        report["sets"][set_name] = {"summary": summarize(rows), "rows": rows}
        print(set_name, json.dumps(report["sets"][set_name]["summary"]), flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "reports" / "retrieval_gold" / f"{stamp}_{args.label}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("report:", out)
    return out


def compare(paths: list[str]) -> None:
    reports = [json.loads((Path(p) / "report.json").read_text(encoding="utf-8")) for p in paths]
    for set_name in reports[0]["sets"]:
        print(f"[{set_name}]")
        keys = list(reports[0]["sets"][set_name]["summary"])
        print(f"  {'':22}" + "".join(f"{r['label']:>22}" for r in reports))
        for k in keys:
            print(f"  {k:22}" + "".join(f"{str(r['sets'].get(set_name, {}).get('summary', {}).get(k)):>22}"
                                       for r in reports))
        first = {r["id"]: r for r in reports[0]["sets"][set_name]["rows"]}
        for other in reports[1:]:
            for r in other["sets"].get(set_name, {}).get("rows", []):
                a = first.get(r["id"])
                if a and (a["best_correct"], a["passed"]) != (r["best_correct"], r["passed"]):
                    print(f"    {r['id']}: {a['best_doc']} -> {r['best_doc']} (gold {r['gold'][:2]})")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run")
    parser.add_argument("--sets", default="mplus_synonyms_dev,vi_dev_v2")
    parser.add_argument("--allow-heldout", action="store_true")
    parser.add_argument("--compare", nargs="+")
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
