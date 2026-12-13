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

# Latency/frame v2 set (contract latency_frame_v2_contract_v1, 2026-12-14): the
# 8 turns above plus 8 more answer-producing turns, synthetic, written for this
# benchmark only. `--set v2` runs all 16.
TURNS_V2_EXTRA: list[tuple[str, str | None, str]] = [
    ("rag_gallstone_danger", None, "sỏi mật có nguy hiểm không"),
    ("rag_gout_diet", None, "bệnh gút nên kiêng ăn những gì"),
    ("rag_iron_anemia", None, "thiếu máu do thiếu sắt là gì và điều trị thế nào"),
    ("rag_hepb", None, "viêm gan B lây qua những đường nào"),
    ("symptom_constipation", None, "tôi bị táo bón gần một tuần nay, nên làm gì"),
    ("symptom_heartburn", None, "sau bữa ăn tôi hay bị ợ nóng, rát sau xương ức, nên làm gì"),
    ("symptom_migraine", None, "tôi hay bị đau nửa đầu, làm sao để đỡ"),
    ("symptom_child_fever", None, "con tôi 4 tuổi sốt 38,5 độ từ tối qua thì xử lý thế nào"),
]

# Step name in the call trace -> stage of the answer pipeline.
STAGES = {
    "medical_translator": "translate_en_vi",
    "medical_rag": "rag_generate",
    "medication": "medication_generate",
    "medication_verifier": "medication_verify",
    "symptom": "symptom_extract",
    "clarifier": "clarifier",
    "commander": "commander",
    "safety_classifier": "safety_classifier",
    "red_flag_screen": "red_flag_classifier",
    "query_translation": "query_translate",
    "followup": "followup",
    "dense_retriever": "retrieval_embed",
    "consistency": "consistency_embed",
}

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
    turns = TURNS + TURNS_V2_EXTRA if args.set == "v2" else TURNS
    turns = turns[: args.limit] if args.limit else turns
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
                    agents = [name for name in ("symptom", "medical", "medication", "psychology", "red_flag")
                              if getattr(result, f"{name}_output", None) is not None]
                    rag = result.medical_output
                    if rag is not None:
                        agents.append(f"rag:{rag.status}:{len(rag.claims)}")
                except Exception as exc:  # noqa: BLE001 - record and continue
                    status, kind, agents = type(exc).__name__, None, []
                sec = round(time.perf_counter() - start, 1)
                # No progressive display yet: the first visible content arrives
                # with the whole answer, so it equals the turn time.
                rows.append({"round": rnd, "key": key, "tab": tab, "status": status, "kind": kind,
                             "agents": agents, "sec": sec, "first_content_sec": sec,
                             "ollama_ps": ollama_ps(config.ollama_url)})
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
    # Stage breakdown over warm turns: where the seconds go (contract
    # latency_frame_v2_contract_v1). "model_load" is counted apart from the
    # stage that paid it, so a reload is not mistaken for generation.
    stages: dict[str, dict] = defaultdict(lambda: {"calls": 0, "sec": 0.0, "out_tokens": 0})
    for turn in warm:
        for c in calls[turn["turn"]]:
            step = c.get("step", "").split(" < ")[0].rsplit("/", 1)[-1].split(".py")[0]
            stage = STAGES.get(step, f"other:{step}")
            load = c.get("load_s") or 0
            s = stages[stage]
            s["calls"] += 1
            s["sec"] = round(s["sec"] + max(0.0, (c.get("sec") or 0) - load), 1)
            s["out_tokens"] += c.get("eval_count") or 0
            stages["model_load"]["sec"] = round(stages["model_load"]["sec"] + load, 1)
            stages["model_load"]["calls"] += load > LOADED_S
    warm_total = sum(t["sec"] for t in warm) or 1.0
    for s in stages.values():
        s["share"] = round(s["sec"] / warm_total, 3)
    # Row i of `rows` is turn i of the trace when every turn wrote one record.
    aligned = len(turns) == len(rows)
    rag_rows = [r["sec"] for i, r in enumerate(rows) if i > 0 and any(a.startswith("rag:answered") for a in
                                                                      r.get("agents", []))]
    return {
        "median_sec_rag_answered_warm": statistics.median(rag_rows) if rag_rows else None,
        "rag_answered_warm_turns": len(rag_rows),
        "median_first_content_sec_warm": statistics.median([r["first_content_sec"] for r in rows[1:]])
        if len(rows) > 1 and "first_content_sec" in rows[0] else None,
        "trace_rows_aligned": aligned,
        "stages_warm": dict(sorted(stages.items(), key=lambda kv: -kv[1]["sec"])),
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
    keys = ["turns", "failures", "median_sec_warm", "max_sec_warm", "median_sec_rag_answered_warm",
            "median_first_content_sec_warm", "mean_load_s_warm", "loads_per_warm_turn",
            "retries", "errors", "partial_cpu_offload_seen"]
    print(f"{'':30}" + "".join(f"{r['label']:>28}" for r in reports))
    for k in keys:
        print(f"{k:30}" + "".join(f"{str(r['summary'].get(k)):>28}" for r in reports))
    names = list(dict.fromkeys(n for r in reports for n in r["summary"].get("stages_warm", {})))
    if names:
        print("\nwarm stage seconds (share):")
        for n in names:
            cells = []
            for r in reports:
                s = r["summary"].get("stages_warm", {}).get(n)
                cells.append(f"{s['sec']:.1f} ({s['share']:.0%})" if s else "-")
            print(f"  {n:28}" + "".join(f"{c:>28}" for c in cells))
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
    parser.add_argument("--set", choices=("v1", "v2"), default="v1",
                        help="v1: the 8 turns of 2026-12-12; v2: 16 turns (latency/frame v2 contract)")
    parser.add_argument("--compare", nargs="+")
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
        return 0
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
