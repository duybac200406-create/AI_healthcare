"""Choose the semantic-consistency threshold (contract: medical_rag_depth_contract_v4.json).

Development data only: the labelled claims of depth blind v1-v3 (answers and
labels are kept outside the repository and passed as paths). Rule fixed in the
contract before this script ran: tau = the largest value that keeps at least
95% of the supported claims. Prints numbers only, never claim text.

Usage:
    python scripts/calibrate_rag_consistency.py --pair <answers.jsonl> <labels.jsonl> [--pair ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

KEEP_SUPPORTED = 0.95


def load(pairs: list[list[str]]) -> list[tuple[str, list[str], str]]:
    rows = []
    for answers_path, labels_path in pairs:
        answers = {json.loads(l)["id"]: json.loads(l) for l in Path(answers_path).read_text(encoding="utf-8").splitlines() if l.strip()}
        for line in Path(labels_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            label = json.loads(line)
            item, index = label["claim"].rsplit(":", 1)
            claim = answers[item]["claims"][int(index)]
            rows.append((claim["text"], [e["excerpt"] for e in claim["evidence"]], label["label"]))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pair", nargs=2, action="append", required=True, metavar=("ANSWERS", "LABELS"))
    args = parser.parse_args()

    from ai_healthcare.agents.consistency import SemanticConsistency
    from ai_healthcare.providers.ollama_embedding_provider import OllamaEmbeddingProvider

    rows = load(args.pair)
    with OllamaEmbeddingProvider(model="bge-m3", timeout=180.0) as embedder:
        checker = SemanticConsistency(embedder, threshold=0.0)
        scored = [(checker.score(text, evidence), label) for text, evidence, label in rows]

    by_label: dict[str, list[float]] = {}
    for score, label in scored:
        by_label.setdefault(label, []).append(score)
    supported = sorted(by_label.get("supported", []))
    tau = supported[int((1 - KEEP_SUPPORTED) * len(supported))] if supported else 0.0
    report = {"claims": len(scored), "tau": round(tau, 4)}
    for label, values in sorted(by_label.items()):
        values.sort()
        report[label] = {"n": len(values), "min": round(values[0], 3), "median": round(values[len(values) // 2], 3),
                         "removed_at_tau": sum(v < tau for v in values)}
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
