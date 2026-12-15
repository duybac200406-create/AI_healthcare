"""Lever A (latency contract latency_frame_v2_contract_v1): time to the first
progress label and to the answer, through the real web server (streamed
endpoint), per turn of the latency benchmark set.

Needs a running server, ideally on its own scratch database:
    $env:PYTHONPATH = "src"; .\\.venv\\Scripts\\python.exe -m ai_healthcare.web.server --port 8010 --db <scratch>\\app.sqlite3
    python scripts/benchmark_web_stream.py --url http://127.0.0.1:8010 --label A1 [--rounds 2]

Registers a synthetic account. The report (reports/latency_web/) holds turn
names, labels and seconds only, never message or answer text.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_latency import TURNS, TURNS_V2_EXTRA  # noqa: E402

TAB = {"medication": "medication", None: "health"}


def one_turn(client: httpx.Client, url: str, tab: str, message: str) -> dict:
    cid = client.post(f"{url}/api/conversations", json={"tab": tab}).json()["id"]
    started = time.perf_counter()
    first = None
    labels: list[tuple[str, float]] = []
    done = None
    with client.stream("POST", f"{url}/api/conversations/{cid}/messages",
                       json={"message": message, "tab": tab, "stream": True}) as response:
        for line in response.iter_lines():
            if not line.strip():
                continue
            event = json.loads(line)
            t = round(time.perf_counter() - started, 2)
            if event["type"] == "progress":
                first = first if first is not None else t
                labels.append((event["label"], t))
            else:
                done = (event["type"], t, event.get("reply", {}).get("kind"))
    return {"first_progress_s": first, "answer_s": done[1] if done else None,
            "end": done[0] if done else "missing", "kind": done[2] if done else None, "labels": labels}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--label", default="run")
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    client = httpx.Client(timeout=600)
    user = f"bench_{uuid.uuid4().hex[:8]}"
    r = client.post(f"{args.url}/api/auth/register",
                    json={"username": user, "password": "bench-" + uuid.uuid4().hex[:12], "display_name": "Bench"})
    r.raise_for_status()
    rows = []
    for rnd in range(1, args.rounds + 1):
        for name, tab, message in TURNS + TURNS_V2_EXTRA:
            row = {"round": rnd, "turn": name, **one_turn(client, args.url, TAB[tab], message)}
            rows.append(row)
            print(f"round {rnd} {name:22} first {row['first_progress_s']}s answer {row['answer_s']}s "
                  f"{row['end']} {row['kind']} steps={len(row['labels'])}", flush=True)
    warm = [r for r in rows if r["round"] > 1] or rows
    summary = {"turns": len(rows), "warm_turns": len(warm),
               "median_first_progress_s_warm": statistics.median(r["first_progress_s"] for r in warm
                                                                if r["first_progress_s"] is not None),
               "max_first_progress_s_warm": max(r["first_progress_s"] or 0 for r in warm),
               "median_answer_s_warm": statistics.median(r["answer_s"] for r in warm if r["answer_s"]),
               "max_answer_s_warm": max(r["answer_s"] or 0 for r in warm),
               "failures": sum(r["end"] != "done" for r in rows)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "reports" / "latency_web" / f"{stamp}_{args.label}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"label": args.label, "summary": summary, "rows": rows},
                                                ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
