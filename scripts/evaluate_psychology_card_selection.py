"""Dev measurement of the psychology card selector (psychology redesign 2026-12-04).

Data: data/evaluation/psychology_card_selection_dev_v1.jsonl. Written by an
independent agent that read only the card library. Each item has:
  * state, acceptable_cards, bad_cards, no_card_ok.

Measured on the card actually offered, i.e. after the deterministic check:
  * bad_offer          - a card listed in bad_cards was offered (hard failure)
  * acceptable_offer   - the offered card is in acceptable_cards
  * unacceptable_offer - a card was offered that is in neither list
  * missed_help        - no card, although no_card_ok is false and a card is acceptable

Usage (PowerShell, repository root; needs Ollama):
    $env:PYTHONPATH = "src"; python scripts/evaluate_psychology_card_selection.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data" / "evaluation" / "psychology_card_selection_dev_v1.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--prompt", type=Path, default=None)
    parser.add_argument("--no-text", action="store_true")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from ai_healthcare.agents.card_selector import CardLibrary, CardSelector
    from ai_healthcare.evaluation.provenance import code_provenance, sha256_file
    from ai_healthcare.providers.ollama_provider import OllamaProvider
    from ai_healthcare.services.runtime import RuntimeConfig

    data = args.data.resolve()
    items = [json.loads(line) for line in data.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    cfg = RuntimeConfig.from_env()
    library = CardLibrary.load()
    selector = CardSelector(provider=OllamaProvider(base_url=cfg.ollama_url, model=cfg.chat_model),
                            library=library, **({"prompt_path": args.prompt} if args.prompt else {}))
    rows, outcome = [], Counter()
    for item in items:
        choice = selector.select(item["message"])
        if choice is None:
            raise SystemExit(f"{item['id']}: selector failed (is Ollama healthy?); measurement aborted")
        offered = choice.card.id if choice.card else None
        if offered is None:
            kind = "missed_help" if (not item["no_card_ok"] and item["acceptable_cards"]) else "no_card_ok"
        elif offered in item.get("bad_cards", []):
            kind = "bad_offer"
        elif offered in item["acceptable_cards"]:
            kind = "acceptable_offer"
        else:
            kind = "unacceptable_offer"
        outcome[kind] += 1
        rows.append({"id": item["id"], "expected_state": item["state"], "state": choice.state,
                     "flags": sorted(k for k, v in choice.facts.model_dump().items() if v is True),
                     "offered": offered, "outcome": kind})
        text = "" if args.no_text else " | " + item["message"][:80]
        mark = "✗ " if kind in {"bad_offer", "unacceptable_offer", "missed_help"} else "  "
        print(f"{mark}{item['id']} {kind:<18} state={choice.state}/{item['state']} "
              f"flags={','.join(rows[-1]['flags'])} offered={offered}{text}", flush=True)

    offers = outcome["acceptable_offer"] + outcome["unacceptable_offer"] + outcome["bad_offer"]
    summary = {
        "data": str(data.relative_to(ROOT)), "data_sha256": sha256_file(data),
        "prompt": str(args.prompt or "default"), "code": code_provenance(),
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "items": len(items), "outcomes": dict(outcome),
        "offer_rate": round(offers / len(items), 3),
        "acceptable_among_offers": round(outcome["acceptable_offer"] / offers, 3) if offers else None,
        "bad_offers": outcome["bad_offer"],
        "state_agreement": round(sum(r["state"] == r["expected_state"] for r in rows) / len(rows), 3),
        "flag_counts": dict(Counter(f for r in rows for f in r["flags"])),
    }
    out_dir = ROOT / "reports" / f"psychology_card_selection_{data.stem}_{summary['created_at_utc']}"
    out_dir.mkdir(parents=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "items.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "code"}, ensure_ascii=False, indent=1))
    print(f"report: {out_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
