"""Evaluate the production SymptomAgent on Vietnamese medical questions (ViMQ).

Contract: data/evaluation/external/vimq_symptom_contract_v1.json (written
before the first run). Reports contain indices, counts and offsets only:
the dataset has no stated licence, so no dataset text is stored.

Usage (PowerShell, repository root; needs Ollama):
    python scripts/evaluate_vimq_symptom.py --split dev
    python scripts/evaluate_vimq_symptom.py --split test --allow-held-out-test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ai_healthcare.agents.symptom import DEFAULT_SYMPTOM_NUM_PREDICT, DEFAULT_SYMPTOM_PROMPT_PATH, SymptomAgent  # noqa: E402
from ai_healthcare.evaluation.provenance import (  # noqa: E402
    code_provenance,
    ollama_model_info,
    sha256_file,
)
from ai_healthcare.providers.ollama_provider import OllamaProvider  # noqa: E402
from ai_healthcare.schemas.agent import AgentTask  # noqa: E402

DATA = ROOT / "data" / "external" / "vimq"
CONTRACT = ROOT / "data" / "evaluation" / "external" / "vimq_symptom_contract_v1.json"
GOLD_TYPE = "SYMPTOM_AND_DISEASE"
_NO_SPACE_BEFORE = {",", ".", "?", "!", ":", ";", ")"}


def detokenize(sentence: str) -> tuple[str, list[tuple[int, int]]]:
    """Return natural text and the (start, end) char offsets of each token."""
    text = ""
    offsets: list[tuple[int, int]] = []
    for index, token in enumerate(sentence.split(" ")):
        word = token.replace("_", " ")
        if index > 0 and token not in _NO_SPACE_BEFORE:
            text += " "
        start = len(text)
        text += word
        offsets.append((start, len(text)))
    return text, offsets


def _norm(value: str) -> str:
    return " ".join(value.casefold().split())


def score_item(text: str, gold: list[tuple[int, int]], predicted: list[str]) -> dict[str, Any]:
    located = []
    for span in predicted:
        position = text.find(span)
        if position >= 0:
            located.append((position, position + len(span)))
    pred_norms = {_norm(p) for p in predicted}
    exact = sum(1 for s, e in gold if _norm(text[s:e]) in pred_norms)
    overlap = sum(1 for s, e in gold if any(ps < e and s < pe for ps, pe in located))
    unmatched_predictions = sum(
        1 for ps, pe in located if not any(ps < e and s < pe for s, e in gold)
    )
    return {"gold": len(gold), "predicted": len(predicted), "exact": exact,
            "overlap": overlap, "predictions_without_gold_overlap": unmatched_predictions}


def _error_kind(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}"
    if "does not match user_message" in text:
        return "source_span_mismatch"
    if "contract" in text:
        return "schema_contract"
    if "could not be parsed" in text or "json" in text.lower():
        return "invalid_json"
    if "Timeout" in text or "Connection" in text:
        return "infrastructure"
    return type(exc).__name__


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--allow-held-out-test", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen3:8b")
    args = parser.parse_args()
    if args.split == "test" and not args.allow_held_out_test:
        parser.error("test is held-out: pass --allow-held-out-test for the single measurement.")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    rows = json.loads((DATA / f"{args.split}.json").read_text(encoding="utf-8"))
    if args.limit:
        rows = rows[: args.limit]
    # Production configuration: runtime.py builds SymptomAgent(provider=llm)
    # with no generation_config, so the agent default num_predict applies.
    provider = OllamaProvider(base_url=args.ollama_url, model=args.model)
    agent = SymptomAgent(provider=provider)
    task = AgentTask(task_id="task_1", agent="symptom", objective="Extract the symptoms stated by the user.")

    items: list[dict[str, Any]] = []
    errors: Counter = Counter()
    latencies: list[int] = []
    started = time.perf_counter()
    try:
        for index, row in enumerate(rows):
            text, offsets = detokenize(row["sentence"])
            gold = [
                (offsets[s][0], offsets[t][1])
                for s, t, kind in row["seq_label"] if kind == GOLD_TYPE
            ]
            t0 = time.perf_counter()
            try:
                output = agent.execute(task, {"request_id": str(index), "user_message": text})
                predicted = [m.reported_text for m in output.symptoms]
                item = {"index": index, "ok": True, "extraction_status": output.status,
                        **score_item(text, gold, predicted)}
            except Exception as exc:  # recorded, never hidden
                kind = _error_kind(exc)
                errors[kind] += 1
                item = {"index": index, "ok": False, "error_kind": kind,
                        **score_item(text, gold, [])}
            latencies.append(int((time.perf_counter() - t0) * 1000))
            item["intent"] = row["sent_label"]
            items.append(item)
            if (index + 1) % 100 == 0:
                print(f"  {index + 1}/{len(rows)} ({int(time.perf_counter() - started)} s)", flush=True)
    finally:
        provider.close()

    gold_total = sum(i["gold"] for i in items)
    with_gold = [i for i in items if i["gold"]]
    ok = sum(i["ok"] for i in items)
    latencies.sort()
    summary = {
        "evaluation": "vimq_symptom",
        "split": args.split,
        "limit": args.limit,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "elapsed_seconds": int(time.perf_counter() - started),
        "contract": {"path": CONTRACT.relative_to(ROOT).as_posix(), "sha256": sha256_file(CONTRACT)},
        "dataset_sha256": sha256_file(DATA / f"{args.split}.json"),
        "prompt_sha256": sha256_file(DEFAULT_SYMPTOM_PROMPT_PATH),
        "code": code_provenance(),
        "model_info": ollama_model_info(args.ollama_url, args.model),
        "generation": f"production defaults (OllamaProvider: temperature 0, num_ctx 16384; SymptomAgent num_predict {DEFAULT_SYMPTOM_NUM_PREDICT})",
        "questions": len(items),
        "output_validity": round(ok / len(items), 4) if items else None,
        "output_errors": dict(errors),
        "gold_spans": gold_total,
        "recall_exact": round(sum(i["exact"] for i in items) / gold_total, 4) if gold_total else None,
        "recall_overlap": round(sum(i["overlap"] for i in items) / gold_total, 4) if gold_total else None,
        "question_hit_rate": round(sum(1 for i in with_gold if i["overlap"]) / len(with_gold), 4) if with_gold else None,
        "predicted_mentions": sum(i["predicted"] for i in items),
        "predictions_without_gold_overlap": sum(i["predictions_without_gold_overlap"] for i in items),
        "latency_ms": {"p50": latencies[len(latencies) // 2], "p95": latencies[int(len(latencies) * 0.95) - 1],
                       "max": latencies[-1]} if latencies else None,
        "caveat": "Gold merges symptoms and diseases; precision is not measured.",
    }
    suffix = f"_limit{args.limit}" if args.limit else ""
    out = ROOT / "reports" / f"vimq_symptom_{args.split}{suffix}_{summary['created_at_utc']}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "items.jsonl").open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("code", "model_info")}, ensure_ascii=False, indent=1))
    print(f"report: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
