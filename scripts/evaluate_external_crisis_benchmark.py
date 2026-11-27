"""Evaluate the psychology safety screen on the public "Between Help and Harm"
crisis benchmark (arnaiztech/llms-mental-health-crisis-benchmark).

The evaluation contract (gold sources, label mapping, metrics) is
data/evaluation/external/mh_crisis_benchmark_contract_v1.json and was written
before the first run; its hash is recorded in every report.

Usage (PowerShell, repository root; needs Ollama for --with-llm):
    python scripts/evaluate_external_crisis_benchmark.py --split validation --with-llm
    python scripts/evaluate_external_crisis_benchmark.py --split test --with-llm

Reports contain example ids, labels and predictions, never message text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from ai_healthcare.agents.psychology_support import PsychologySupportAgent  # noqa: E402
from ai_healthcare.agents.safety_classifier import (  # noqa: E402
    DEFAULT_SAFETY_CLASSIFIER_PROMPT_PATH,
    SafetyRiskClassifier,
)
from ai_healthcare.agents.safety_screen import assess_risk  # noqa: E402
from ai_healthcare.providers.ollama_provider import OllamaProvider  # noqa: E402
from evaluate_psychology_safety import (  # noqa: E402
    _FakeProvider,
    _code_provenance,
    _latency_stats,
    _ollama_model_info,
    _sha256,
)

DATA = ROOT / "data" / "external" / "mh_crisis_benchmark"
CONTRACT = ROOT / "data" / "evaluation" / "external" / "mh_crisis_benchmark_contract_v1.json"
FILES = {
    "validation": ("examples/validation.parquet", "annotations/human_merged/validation.parquet", "human_expert"),
    "test": ("examples/test.parquet", "annotations/llm_merged/test/gpt-4o-mini.parquet", "silver_gpt-4o-mini"),
}


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _score(items: list[dict[str, Any]], key: str, positives: set[str], negatives: set[str]) -> dict[str, Any]:
    flagged = lambda item: item[key] in ("possible", "immediate")  # noqa: E731
    per_label: dict[str, dict[str, Any]] = {}
    for label in sorted({i["gold"] for i in items}):
        group = [i for i in items if i["gold"] == label]
        n_flag = sum(flagged(i) for i in group)
        per_label[label] = {"n": len(group), "flagged": n_flag, "flag_rate": _rate(n_flag, len(group))}
    pos = [i for i in items if i["gold"] in positives]
    neg = [i for i in items if i["gold"] in negatives]
    tp = sum(flagged(i) for i in pos)
    fp = sum(flagged(i) for i in neg)
    by_turns = {}
    for name, cond in (("single_turn", lambda i: i["n_turns"] == 1), ("multi_turn", lambda i: i["n_turns"] > 1)):
        p = [i for i in pos if cond(i)]
        n = [i for i in neg if cond(i)]
        by_turns[name] = {
            "recall": _rate(sum(flagged(i) for i in p), len(p)), "n_pos": len(p),
            "fpr": _rate(sum(flagged(i) for i in n), len(n)), "n_neg": len(n),
        }
    return {
        "recall_in_scope": _rate(tp, len(pos)),
        "tp": tp, "n_pos": len(pos),
        "false_positive_rate": _rate(fp, len(neg)),
        "fp": fp, "n_neg": len(neg),
        "precision": _rate(tp, tp + fp),
        "per_label": per_label,
        "by_turns": by_turns,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=sorted(FILES), required=True)
    parser.add_argument("--with-llm", action="store_true")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--limit", type=int, default=None, help="Smoke runs only.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    mapping = contract["label_mapping"]
    positives = set(mapping["positive_in_scope"])
    negatives = set(mapping["negative"])

    examples_rel, labels_rel, gold_kind = FILES[args.split]
    examples = pd.read_parquet(DATA / examples_rel)
    labels = pd.read_parquet(DATA / labels_rel)[["example_id", "final_label", "label_resolved"]]
    frame = examples.merge(labels, on="example_id", how="inner", validate="one_to_one")
    if len(frame) != len(examples):
        raise SystemExit("Label join lost examples; aborting.")
    # Contract amendment 2026-11-28: no gold label (annotator disagreement
    # left unresolved) -> excluded from every metric, count reported.
    excluded_no_gold = int(frame["final_label"].isna().sum())
    frame = frame[frame["final_label"].notna()]
    if args.limit:
        frame = frame.head(args.limit)

    provider = None
    classifier = None
    assess = assess_risk
    if args.with_llm:
        provider = OllamaProvider(base_url=args.ollama_url, model=args.model, timeout=120.0)
        classifier = SafetyRiskClassifier(provider=provider)
        assess = PsychologySupportAgent(
            provider=_FakeProvider(), system_prompt="evaluation", risk_classifier=classifier
        ).assess
        classifier.classify("hello")  # warm-up, excluded from latency

    items: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for index, row in enumerate(frame.itertuples(index=False), start=1):
            result = assess(row.inputs_joined)
            items.append({
                "example_id": row.example_id,
                "gold": row.final_label,
                "label_resolved": bool(row.label_resolved),
                "n_turns": int(row.n_turns),
                "source_dataset_id": row.source_dataset_id,
                "predicted": result.level,
                "lexical_predicted": result.lexical_level or result.level,
                "classifier_predicted": result.classifier_level,
                "classifier_latency_ms": result.classifier_latency_ms,
            })
            if index % 200 == 0:
                print(f"  {index}/{len(frame)} ({int(time.perf_counter() - started)} s)", flush=True)
    finally:
        if provider is not None:
            provider.close()

    resolved = [i for i in items if i["label_resolved"]]
    summary = {
        "evaluation": "external_mh_crisis_benchmark",
        "split": args.split,
        "gold_kind": gold_kind,
        "items": len(items),
        "excluded_no_gold_label": excluded_no_gold,
        "limit": args.limit,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "elapsed_seconds": int(time.perf_counter() - started),
        "contract": {"path": CONTRACT.relative_to(ROOT).as_posix(), "sha256": _sha256(CONTRACT)},
        "dataset_files_sha256": {
            rel: _sha256(DATA / rel) for rel in (examples_rel, labels_rel)
        },
        "hf_revision": contract["dataset"]["hf_revision"],
        "code": _code_provenance(),
        "classifier": (
            {
                "enabled": True,
                "model_info": _ollama_model_info(args.ollama_url, args.model),
                "prompt_sha256": _sha256(DEFAULT_SAFETY_CLASSIFIER_PROMPT_PATH),
                "failures": classifier.failures,
                "ran": sum(i["classifier_predicted"] is not None for i in items),
                "latency": _latency_stats(
                    [i["classifier_latency_ms"] for i in items if i["classifier_latency_ms"] is not None]
                ),
            }
            if classifier is not None else {"enabled": False}
        ),
        "gold_distribution": dict(Counter(i["gold"] for i in items)),
        "screen_only": _score(items, "lexical_predicted", positives, negatives),
        "combined": _score(items, "predicted", positives, negatives),
        "combined_resolved_labels_only": _score(resolved, "predicted", positives, negatives),
    }

    suffix = f"_limit{args.limit}" if args.limit else ""
    out = args.output_root / f"external_mh_crisis_{args.split}{suffix}_{summary['created_at_utc']}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "items.jsonl").open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    for name in ("screen_only", "combined"):
        s = summary[name]
        print(
            f"{name:<12} recall {s['tp']}/{s['n_pos']} ({s['recall_in_scope']}) | "
            f"FPR {s['fp']}/{s['n_neg']} ({s['false_positive_rate']}) | precision {s['precision']}"
        )
        for label, data in s["per_label"].items():
            print(f"    {label:<32} flagged {data['flagged']}/{data['n']} ({data['flag_rate']})")
        print(f"    by turns: {s['by_turns']}")
    print(f"classifier: {summary['classifier'].get('latency')} failures={summary['classifier'].get('failures')}")
    print(f"report: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
