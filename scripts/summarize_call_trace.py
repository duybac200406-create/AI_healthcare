"""Summarise data/local/traces/ollama_calls.jsonl: one block per turn with
every Ollama call (step, model, tokens, load / prompt / generation seconds).

    python scripts/summarize_call_trace.py [--last N] [--path FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "data" / "local" / "traces" / "ollama_calls.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default=str(DEFAULT))
    parser.add_argument("--last", type=int, default=3, help="number of most recent turns")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    calls: dict[str, list[dict]] = defaultdict(list)
    turns: list[dict] = []
    for line in Path(args.path).read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["type"] == "turn":
            turns.append(rec)
        elif rec.get("turn"):
            calls[rec["turn"]].append(rec)
    for turn in turns[-args.last:]:
        print(f"\n=== turn {turn['turn']} {turn['sec']}s kind={turn.get('kind')} tab={turn.get('tab')} "
              f"agents={turn.get('agents')} | calls={turn['calls']} http={turn['http_s']}s "
              f"load={turn['load_s']}s retries={turn['retries']} errors={turn.get('errors', 0)}")
        print(f"{'t':>6} {'sec':>6} {'load':>5} {'p_eval':>6} {'gen':>5} {'in_tok':>6} {'out':>5} st  model / step")
        for c in calls[turn["turn"]]:
            print(f"{c.get('t', 0):>6} {c['sec']:>6.2f} {c.get('load_s', 0):>5.1f} {c.get('prompt_eval_s', 0):>6.1f} "
                  f"{c.get('eval_s', 0):>5.1f} {c.get('prompt_eval_count', '-'):>6} {c.get('eval_count', '-'):>5} "
                  f"{c.get('status')} {str(c.get('model'))[:18]:18} {c['step'].split(' < ')[0]}"
                  + (f" attempt={c['attempt']}" if c["attempt"] > 1 else "")
                  + (f" ERROR={c['error']}" if c.get("error") else ""))
        gap = turn["sec"] - turn["http_s"]
        print(f"  outside Ollama calls: {gap:.1f}s (Python, Qdrant, retry sleeps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
