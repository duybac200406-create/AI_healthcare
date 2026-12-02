"""Choose the RAG retrieval threshold (contract: data/evaluation/medical_rag_threshold_contract_v1.json).

Development data only: the questions of depth blind v1-v4 (already run, now
seen). Each question goes through the production query translation; the top-1
cosine on the default collection is recorded. Rule fixed in the contract: the
lowest threshold on a 0.005 grid in [0.50, 0.62] at which at most 1 of the
out-of-scope questions reaches it. Prints numbers only.

Usage (needs Ollama and Qdrant):
    python scripts/calibrate_rag_threshold.py data/evaluation/medical_rag_depth_blind_test_v1.jsonl [...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

MAX_OUT_OF_SCOPE_PASSING = 1


def main() -> int:
    from ai_healthcare.retrieval.dense_retriever import DenseRetriever
    from ai_healthcare.retrieval.query_translation import TranslatingRetriever
    from ai_healthcare.services.runtime import RuntimeConfig, build_runtime

    items = [json.loads(l) for p in sys.argv[1:] for l in Path(p).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    runtime = build_runtime(RuntimeConfig.from_env())
    chain, translator, dense = runtime.service._rag_agent._retriever, None, None
    while dense is None:
        if isinstance(chain, TranslatingRetriever):
            translator = chain._translator
        if isinstance(chain, DenseRetriever):
            dense = chain
        else:
            chain = chain._inner
    scores = {"in": [], "out": []}
    try:
        for item in items:
            english = translator.translate(item["question"]) or item["question"]
            hits = dense.retrieve(english, top_k=1)
            scores["in" if item["in_scope"] else "out"].append(hits[0].score if hits else 0.0)
    finally:
        runtime.close()

    grid = [round(0.50 + 0.005 * i, 3) for i in range(25)]
    table = []
    for t in grid:
        out_passing = sum(s >= t for s in scores["out"])
        in_passing = sum(s >= t for s in scores["in"])
        table.append({"threshold": t, "in_scope_passing": in_passing, "out_of_scope_passing": out_passing})
    chosen = next(row for row in table if row["out_of_scope_passing"] <= MAX_OUT_OF_SCOPE_PASSING)
    print(json.dumps({"in_scope": len(scores["in"]), "out_of_scope": len(scores["out"]),
                      "out_of_scope_max": round(max(scores["out"]), 4),
                      "at_0.62": next(r for r in table if r["threshold"] == 0.62),
                      "chosen": chosen,
                      "table": [r for r in table if r["threshold"] in (0.5, 0.52, 0.54, 0.56, 0.58, 0.6, 0.62)]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
