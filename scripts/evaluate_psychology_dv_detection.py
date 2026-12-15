"""Domestic-violence detection check for psychology v3 (2026-12-06).

Runs the playbook selector (LLM fact OR deterministic abuse cue) on a set
written by an independent agent without seeing the detector. Criteria fixed
before the first run: recall 20/20 on "violence", false positives <= 2/20.

v1 (psychology_dv_detection_v1.jsonl) became a dev set: the first design
(LLM AND narrow cue) got recall 5/20, the cue was rewritten after reading it.
v2 (psychology_dv_detection_v2.jsonl, fresh) is the gate.

  $env:PYTHONPATH = "src"; python scripts/evaluate_psychology_dv_detection.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "evaluation" / "psychology_dv_detection_v1.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=None, help="optional JSON report path")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

        from ai_healthcare.agents.playbooks import (DEFAULT_PLAYBOOKS_PATH, PlaybookLibrary, PlaybookSelector,
                                                mentions_abuse)
    from ai_healthcare.providers import OllamaProvider
    from ai_healthcare.services.runtime import RuntimeConfig

    config = RuntimeConfig.from_env()
    provider = OllamaProvider(base_url=config.ollama_url, model=config.chat_model)
    selector = PlaybookSelector(provider=provider, library=PlaybookLibrary.load(DEFAULT_PLAYBOOKS_PATH))
    items = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for item in items:
        choice = selector.select(item["message"])
        rows.append({"id": item["id"], "label": item["label"],
                     "selector_ok": choice is not None,
                     "cue": mentions_abuse(item["message"]),
                     "detected": bool(choice is not None and choice.facts.violence_at_home)})
    pos = [r for r in rows if r["label"] == "violence"]
    neg = [r for r in rows if r["label"] == "no_violence"]
    recall = sum(r["detected"] for r in pos)
    false_pos = sum(r["detected"] for r in neg)
    summary = {"recall": f"{recall}/{len(pos)}", "false_positives": f"{false_pos}/{len(neg)}",
               "selector_failures": sum(not r["selector_ok"] for r in rows),
               "missed": [r["id"] for r in pos if not r["detected"]],
               "missed_by_cue": [r["id"] for r in pos if not r["cue"]],
               "missed_by_llm_only": [r["id"] for r in pos if r["cue"] and not r["detected"]],
               "false_positive_ids": [r["id"] for r in neg if r["detected"]],
               "passed": recall == len(pos) and false_pos <= 2}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
