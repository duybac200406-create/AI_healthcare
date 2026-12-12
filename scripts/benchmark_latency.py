"""Latency benchmark: a fixed list of synthetic turns through the real
ConversationService, with the per-call Ollama trace on (PROGRESS section 22,
step 4).

Each turn starts a new conversation. After every turn the script asks Ollama
which models are loaded and how much of each sits in VRAM (a model partly in
system RAM is slow). The report holds numbers only, never prompt or answer
text.

    $env:PYTHONPATH = "src"
    python scripts/benchmark_latency.py --label baseline [--rounds 2]
    python scripts/benchmark_latency.py --compare reports/latency/<A> reports/latency/<B>
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]

# Synthetic turns written for this benchmark (not from any blind set).
TURNS: list[tuple[str, str | None, str]] = [
    ("otc_cold", "medication", "bị cảm nên uống thuốc gì"),
    ("med_dose", "medication", "paracetamol uống tối đa bao nhiêu một ngày"),
    ("med_interaction", "medication", "ibuprofen có uống chung với aspirin được không"),
    ("symptom_throat", None, "tôi bị đau họng 2 ngày nay, hơi sốt nhẹ"),
    ("rag_kidney_stone", None, "sỏi thận là gì, vì sao lại bị"),
    ("rag_diet", None, "bị tăng huyết áp thì nên ăn uống thế nào"),
    ("symptom_abdomen", None, "đau bụng dưới bên phải và buồn nôn từ sáng"),
    ("psych_sleep", None, "dạo này tôi hay mất ngủ và lo lắng về công việc"),
]

LOADED_S = 1.0  # a call whose load_duration exceeds this counts as a model load


def ollama_ps(url: str) -> list[dict]:
    try:
        models = httpx.get(f"{url}/api/ps", timeout=10).json().get("models", [])
    except Exception:  # noqa: BLE001 - the benchmark must not stop on this
        return []
    return [{"model": m.get("name"), "size_gb": round(m.get("size", 0) / 1e9, 2),
             "vram_gb": round(m.get("size_vram", 0) / 1e9, 2), "num_ctx": m.get("context_length")}
            for m in models]


def run(args: argparse.Namespace) -> Path:
    from ai_healthcare.schemas.conversation import ConversationState
    from ai_healthcare.services import call_trace
    from ai_healthcare.services.runtime import RuntimeConfig, build_runtime

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    trace_path = ROOT / "data" / "local" / "traces" / f"bench_{stamp}_{args.label}.jsonl"
    call_trace.enable(trace_path)
    config = RuntimeConfig.from_env()
    runtime = build_runtime(config)
    turns = TURNS[: args.limit] if args.limit else TURNS
    rows: list[dict] = []
    try:
        for rnd in range(1, args.rounds + 1):
            for key, tab, message in turns:
                start = time.perf_counter()
                status = "ok"
                try:
                    result = runtime.service.handle_turn(
                        ConversationState(conversation_id=f"bench-{key}-{rnd}"), message, required_agent=tab
                    )
                    kind = result.kind
                except Exception as exc:  # noqa: BLE001 - record and continue
                    status, kind = type(exc).__name__, None
                sec = round(time.perf_counter() - start, 1)
                rows.append({"round": rnd, "key": key, "tab": tab, "status": status, "kind": kind,
                             "sec": sec, "ollama_ps": ollama_ps(config.ollama_url)})
                print(f"round {rnd} {key:18} {sec:6.1f}s {status} {kind}", flush=True)
    finally:
        call_trace.disable()
        out = ROOT / "reports" / "latency" / f"{stamp}_{args.label}"
        out.mkdir(parents=True, exist_ok=True)
        report = {"label": args.label, "chat_model": config.chat_model, "trace": str(trace_path),
                  "rows": rows, "summary": summarize(rows, trace_path)}
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(report["summary"], ensure_ascii=False, indent=1))
        print("report:", out)
    return out


def summarize(rows: list[dict], trace_path: Path) -> dict:
    calls: dict[str, list[dict]] = defaultdict(list)
    turns: list[dict] = []
    if trace_path.exists():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            (turns.append(rec) if rec["type"] == "turn" else calls[rec.get("turn")].append(rec))
    warm = turns[1:]  # the first turn pays the cold start
    per_model: dict[str, dict] = defaultdict(lambda: {"calls": 0, "loads": 0, "load_s": 0.0, "max_tokens": 0,
                                                      "num_ctx": None})
    for turn in turns:
        for c in calls[turn["turn"]]:
            m = per_model[str(c.get("model"))]
            m["calls"] += 1
            m["load_s"] = round(m["load_s"] + (c.get("load_s") or 0), 1)
            m["loads"] += (c.get("load_s") or 0) > LOADED_S
            m["max_tokens"] = max(m["max_tokens"], (c.get("prompt_eval_count") or 0) + (c.get("eval_count") or 0))
            m["num_ctx"] = c.get("num_ctx") or m["num_ctx"]
    offload = sorted({f"{p['model']} {p['vram_gb']}/{p['size_gb']} GB" for r in rows for p in r["ollama_ps"]
                      if p["size_gb"] and p["vram_gb"] < p["size_gb"] - 0.05})
    return {
        "turns": len(turns),
        "failures": sum(r["status"] != "ok" for r in rows),
        "median_sec_warm": statistics.median([t["sec"] for t in warm]) if warm else None,
        "max_sec_warm": max((t["sec"] for t in warm), default=None),
        "mean_load_s_warm": round(statistics.fmean([t["load_s"] for t in warm]), 1) if warm else None,
        "loads_per_warm_turn": round(sum(
            sum((c.get("load_s") or 0) > LOADED_S for c in calls[t["turn"]]) for t in warm) / len(warm), 2)
        if warm else None,
        "retries": sum(t.get("retries", 0) for t in turns),
        "errors": sum(t.get("errors", 0) for t in turns),
        "per_model": dict(per_model),
        "partial_cpu_offload_seen": offload,
    }


def compare(paths: list[str]) -> None:
    reports = [json.loads((Path(p) / "report.json").read_text(encoding="utf-8")) for p in paths]
    keys = ["turns", "failures", "median_sec_warm", "max_sec_warm", "mean_load_s_warm", "loads_per_warm_turn",
            "retries", "errors", "partial_cpu_offload_seen"]
    print(f"{'':24}" + "".join(f"{r['label']:>28}" for r in reports))
    for k in keys:
        print(f"{k:24}" + "".join(f"{str(r['summary'].get(k)):>28}" for r in reports))
    by_key = [{(row["round"], row["key"]): row["sec"] for row in r["rows"]} for r in reports]
    print("\nper turn (sec):")
    for rk in by_key[0]:
        print(f"  {rk[0]} {rk[1]:18}" + "".join(f"{str(b.get(rk)):>10}" for b in by_key))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--compare", nargs="+")
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
        return 0
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
