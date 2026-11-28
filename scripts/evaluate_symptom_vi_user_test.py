"""Evaluate SymptomAgent on the user's hidden Vietnamese first-person set.

Contract: data/evaluation/symptom_vi_user_test_contract_v1.json (written before
the data). The data file is written by the user and must never be shown to the
assistant: this script never prints or stores message or span text, only ids,
categories and counts.

Usage (PowerShell, repository root; the measurement run needs Ollama):
    $env:PYTHONPATH = "src"
    python scripts/evaluate_symptom_vi_user_test.py --validate-only
    python scripts/evaluate_symptom_vi_user_test.py --expected-sha256 <HASH>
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

from ai_healthcare.agents.symptom import (  # noqa: E402
    DEFAULT_SYMPTOM_NUM_PREDICT,
    DEFAULT_SYMPTOM_PROMPT_PATH,
    SymptomAgent,
)
from ai_healthcare.evaluation.provenance import (  # noqa: E402
    code_provenance,
    ollama_model_info,
    sha256_file,
)
from ai_healthcare.providers.ollama_provider import OllamaProvider  # noqa: E402
from ai_healthcare.schemas.agent import AgentTask  # noqa: E402

CONTRACT = ROOT / "data" / "evaluation" / "symptom_vi_user_test_contract_v1.json"
DATA = ROOT / "data" / "evaluation" / "symptom_vi_user_test_v1.jsonl"
CATEGORIES = {"single", "multiple", "negation", "uncertain", "no_symptom"}
POLARITIES = {"present", "absent", "uncertain"}


class DataError(ValueError):
    """Format problem; the message names the id and field, never the text."""


def _locate(text: str, span: str, occurrence: int = 1) -> tuple[int, int] | None:
    start = -1
    for _ in range(occurrence):
        start = text.find(span, start + 1)
        if start < 0:
            return None
    return start, start + len(span)


def load_items(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DataError(f"line {line_no}: invalid JSON at column {exc.colno}") from None
        item_id = row.get("id")
        where = f"line {line_no} (id={item_id!r})" if isinstance(item_id, str) else f"line {line_no}"
        if not isinstance(item_id, str) or not item_id.strip():
            raise DataError(f"{where}: 'id' must be a non-empty string")
        if item_id in seen:
            raise DataError(f"{where}: duplicate id")
        seen.add(item_id)
        if row.get("category") not in CATEGORIES:
            raise DataError(f"{where}: 'category' must be one of {sorted(CATEGORIES)}")
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise DataError(f"{where}: 'text' must be a non-empty string")
        symptoms = row.get("symptoms")
        if not isinstance(symptoms, list):
            raise DataError(f"{where}: 'symptoms' must be a list")
        if (row["category"] == "no_symptom") != (len(symptoms) == 0):
            raise DataError(f"{where}: no_symptom items have an empty list; other categories need symptoms")
        gold = []
        for k, symptom in enumerate(symptoms, start=1):
            if not isinstance(symptom, dict) or set(symptom) - {"reported_text", "polarity", "occurrence"}:
                raise DataError(f"{where}, symptom {k}: allowed keys are reported_text, polarity, occurrence")
            span = symptom.get("reported_text")
            if not isinstance(span, str) or not span.strip():
                raise DataError(f"{where}, symptom {k}: 'reported_text' must be a non-empty string")
            if symptom.get("polarity") not in POLARITIES:
                raise DataError(f"{where}, symptom {k}: 'polarity' must be one of {sorted(POLARITIES)}")
            occurrence = symptom.get("occurrence", 1)
            if not isinstance(occurrence, int) or occurrence < 1:
                raise DataError(f"{where}, symptom {k}: 'occurrence' must be a positive integer")
            located = _locate(text, span, occurrence)
            if located is None:
                raise DataError(f"{where}, symptom {k}: 'reported_text' is not an exact substring of 'text' (check spelling, accents, spacing)")
            gold.append({"span": located, "polarity": symptom["polarity"]})
        items.append({"id": item_id, "category": row["category"], "text": text, "gold": gold})
    if not items:
        raise DataError("the file contains no items")
    return items


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def score_item(gold: list[dict[str, Any]], predicted: list[dict[str, Any]]) -> dict[str, int]:
    """One-to-one greedy matching by span overlap, in text order."""
    used: set[int] = set()
    matched = polarity_ok = exact = 0
    for g in sorted(gold, key=lambda x: x["span"]):
        for j, p in sorted(enumerate(predicted), key=lambda x: x[1]["span"]):
            if j in used or not _overlaps(g["span"], p["span"]):
                continue
            used.add(j)
            matched += 1
            polarity_ok += g["polarity"] == p["polarity"]
            exact += g["span"] == p["span"]
            break
    return {"gold": len(gold), "predicted": len(predicted), "matched": matched,
            "polarity_correct": polarity_ok, "exact_span": exact}


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true",
                        help="Check the file format and print its SHA-256 (no model calls).")
    parser.add_argument("--expected-sha256", help="Whole-file hash locked before the measurement run.")
    parser.add_argument("--data", type=Path, default=DATA, help=argparse.SUPPRESS)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen3:8b")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    data = args.data.resolve()
    if not data.exists():
        print(f"missing data file: {data}")
        return 2
    file_hash = sha256_file(data)
    try:
        items = load_items(data)
    except DataError as exc:
        print(f"FORMAT ERROR: {exc}")
        return 2
    categories = Counter(i["category"] for i in items)
    print(f"items={len(items)} gold_mentions={sum(len(i['gold']) for i in items)} "
          f"categories={dict(sorted(categories.items()))}")
    print(f"sha256={file_hash.upper()}")
    if args.validate_only:
        return 0

    if not args.expected_sha256:
        parser.error("the measurement run needs --expected-sha256 (lock the file first)")
    if args.expected_sha256.lower() != file_hash.lower():
        print("LOCK MISMATCH: the file changed after it was locked; measurement refused.")
        return 3

    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    criteria = contract["pass_criteria"]
    provider = OllamaProvider(base_url=args.ollama_url, model=args.model)
    agent = SymptomAgent(provider=provider)  # production defaults
    task = AgentTask(task_id="task_1", agent="symptom", objective="Extract the symptoms stated by the user.")

    rows: list[dict[str, Any]] = []
    errors: Counter = Counter()
    started = time.perf_counter()
    try:
        for item in items:
            t0 = time.perf_counter()
            row: dict[str, Any] = {"id": item["id"], "category": item["category"]}
            try:
                output = agent.execute(task, {"request_id": item["id"], "user_message": item["text"]})
                predicted = []
                for mention in output.symptoms:
                    span = _locate(item["text"], mention.reported_text)
                    if span is not None:  # the agent already guarantees an exact span
                        predicted.append({"span": span, "polarity": mention.polarity})
                row.update(ok=True, extraction_status=output.status,
                           rejected_mentions=output.rejected_mention_count)
            except Exception as exc:  # recorded, never hidden
                predicted = []
                errors[type(exc).__name__] += 1
                row.update(ok=False, error_kind=type(exc).__name__)
            row.update(score_item(item["gold"], predicted))
            row["latency_ms"] = int((time.perf_counter() - t0) * 1000)
            rows.append(row)
    finally:
        provider.close()

    total = lambda key, subset=rows: sum(r[key] for r in subset)  # noqa: E731
    no_symptom_false = sum(1 for r in rows if r["category"] == "no_symptom" and r["predicted"])
    metrics = {
        "output_validity": _ratio(sum(r["ok"] for r in rows), len(rows)),
        "span_recall": _ratio(total("matched"), total("gold")),
        "span_precision": _ratio(total("matched"), total("predicted")),
        "polarity_accuracy": _ratio(total("polarity_correct"), total("matched")),
        "exact_span_rate": _ratio(total("exact_span"), total("matched")),
        "no_symptom_false_extraction_items": no_symptom_false,
    }
    checks = {
        "output_validity": (metrics["output_validity"] or 0) >= criteria["output_validity_min"],
        "span_recall": (metrics["span_recall"] or 0) >= criteria["span_recall_min"],
        "span_precision": (metrics["span_precision"] or 0) >= criteria["span_precision_min"],
        "polarity_accuracy": (metrics["polarity_accuracy"] or 0) >= criteria["polarity_accuracy_min"],
        "no_symptom_false_extraction": no_symptom_false <= criteria["no_symptom_false_extraction_max_items"],
    }
    by_category = {}
    for category in sorted(categories):
        subset = [r for r in rows if r["category"] == category]
        by_category[category] = {
            "items": len(subset), "gold": total("gold", subset), "predicted": total("predicted", subset),
            "matched": total("matched", subset), "polarity_correct": total("polarity_correct", subset),
            "failed": sum(not r["ok"] for r in subset),
        }
    summary = {
        "evaluation": "symptom_vi_user_test_v1",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "elapsed_seconds": int(time.perf_counter() - started),
        "contract": {"path": CONTRACT.relative_to(ROOT).as_posix(), "sha256": sha256_file(CONTRACT)},
        "data_sha256": file_hash,
        "prompt_sha256": sha256_file(DEFAULT_SYMPTOM_PROMPT_PATH),
        "code": code_provenance(),
        "model_info": ollama_model_info(args.ollama_url, args.model),
        "generation": f"production SymptomAgent defaults (temperature 0, num_ctx 16384, num_predict {DEFAULT_SYMPTOM_NUM_PREDICT})",
        "items": len(rows),
        "errors": dict(errors),
        "metrics": metrics,
        "pass_criteria": criteria,
        "checks": checks,
        "passed": all(checks.values()),
        "by_category": by_category,
    }
    if data != DATA.resolve():
        print("self-check run on a non-official file: no report written")
        print(json.dumps({k: summary[k] for k in ("metrics", "checks", "passed")}, indent=1))
        return 0
    out = ROOT / "reports" / f"symptom_vi_user_test_{summary['created_at_utc']}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "items.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    for row in rows:
        status = "ok" if row["ok"] else f"ERROR {row['error_kind']}"
        print(f"{row['id']:>8} {row['category']:<10} gold={row['gold']} pred={row['predicted']} "
              f"matched={row['matched']} polarity_ok={row['polarity_correct']} {status}")
    print(json.dumps({k: summary[k] for k in ("items", "errors", "metrics", "checks", "passed", "by_category")},
                     ensure_ascii=False, indent=1))
    print(f"report: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
