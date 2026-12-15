"""Follow-up retrieval measurement (post-demo step 2, contract
data/evaluation/followup_retrieval_contract_v1.json).

Each item's earlier turns are the user's earlier messages; the final turn goes
through the production carry-over (services/followup.py::carry_over) and then
the full Medical RAG retriever. Scored: the chosen page of the final turn, and
for topic switches whether the earlier topic's page was chosen (a leak).
Not covered: Commander routing, symptom extraction appended to the query,
the answer itself.

    $env:PYTHONPATH = "src"
    python scripts/evaluate_followup.py --mode off|on|all --label F0 [--data <jsonl>]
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
DEV = ROOT / "data" / "evaluation" / "followup_retrieval_vi_dev_v1.jsonl"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("off", "on", "all"), default="off")
    parser.add_argument("--label", default="run")
    parser.add_argument("--data", default=str(DEV))
    args = parser.parse_args()

    import os

    from ai_healthcare.services.followup import carry_over
    from ai_healthcare.services.runtime import RuntimeConfig, build_runtime

    os.environ["AI_HEALTHCARE_FOLLOWUP"] = args.mode
    runtime = build_runtime(RuntimeConfig.from_env())
    service = runtime.service
    rag = service._rag_agent
    resolver = service._followup_resolver
    by_title: dict[str, set[str]] = {}
    if "gold_titles" in Path(args.data).read_text(encoding="utf-8"):
        sys.path.insert(0, str(ROOT / "scripts"))
        from build_retrieval_gold import collection_docs

        for doc_id, doc in collection_docs().items():
            if doc["title"]:
                by_title.setdefault(" ".join(doc["title"].casefold().split()), set()).add(doc_id)

    def ids(titles: list[str]) -> list[str]:
        out = set()
        for title in titles:
            found = by_title.get(" ".join(title.casefold().split()))
            if not found:
                raise SystemExit(f"title not in collection (item skipped by no one): {len(title)} chars")
            out |= found
        return sorted(out)

    rows = []
    for line in Path(args.data).read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if "gold_titles" in item:
            item["gold_doc_ids"] = ids(item["gold_titles"])
            item["previous_topic_doc_ids"] = ids(item.get("previous_topic_titles") or [])
        prior, text = tuple(item["turns"][:-1]), item["turns"][-1]
        started = time.perf_counter()
        effective = carry_over(prior, text, names_medicine=service._names_medicine, resolver=resolver,
                               resolver_for_referents=args.mode == "all")
        resolve_s = time.perf_counter() - started
        hits = tuple(rag._retriever.retrieve(effective, top_k=rag._top_k, filters=None,
                                             score_threshold=rag._score_threshold))
        best = hits[0].document_id if hits else None
        gold, previous = set(item["gold_doc_ids"]), set(item.get("previous_topic_doc_ids") or [])
        rows.append({
            "id": item["id"], "category": item["category"], "carried": effective.count("\n"),
            "passed": bool(hits), "best_doc": best, "correct": best in gold,
            "leak": best in previous if previous else False,
            "resolver_s": round(resolve_s, 2) if resolver else None,
        })
    summary: dict = {}
    for category in sorted({r["category"] for r in rows}) + ["all"]:
        group = [r for r in rows if category in ("all", r["category"])]
        summary[category] = {
            "items": len(group),
            "correct": round(sum(r["correct"] for r in group) / len(group), 3),
            "passed": round(sum(r["passed"] for r in group) / len(group), 3),
            "carried": sum(r["carried"] > 0 for r in group),
            "leaks": sum(r["leak"] for r in group),
        }
    if resolver:
        summary["resolver_median_s"] = statistics.median(r["resolver_s"] for r in rows if r["resolver_s"] is not None)
        summary["resolver_failures"] = resolver.failures
    for k, v in summary.items():
        print(k, v)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "reports" / "followup" / f"{stamp}_{args.label}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"label": args.label, "mode": args.mode, "data": Path(args.data).name,
                                                 "summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print("report:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
