"""R3: label each RAG claim as supported / partial / unsupported with the LLM judge.

Contract: data/evaluation/medical_rag_faithfulness_contract_v1.json.

Modes:
* calibrate: compare the judge with reference labels (Claude's, user decision a)
    python scripts/judge_rag_faithfulness.py calibrate --claims ANSWERS.jsonl --labels LABELS.jsonl
* score: judge every claim of a dump and aggregate (answers come from
  scripts/dump_medical_rag_answers.py or the final blind run)
    python scripts/judge_rag_faithfulness.py score --claims ANSWERS.jsonl

Inputs hold question and claim text and stay outside the repository; the
reports written under reports/ hold claim ids, labels and counts only.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

PROMPT = ROOT / "prompts" / "rag_faithfulness_judge_v1.md"
CONTRACT = ROOT / "data" / "evaluation" / "medical_rag_faithfulness_contract_v1.json"
LABELS = ("supported", "partial", "unsupported")


class Verdict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    label: Literal["supported", "partial", "unsupported"]
    reason: str = Field(min_length=1, max_length=400)


def load_claims(path: Path) -> list[dict[str, Any]]:
    claims = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for claim in row.get("claims", []):
            claims.append({"item_id": row["id"], **claim})
    return claims


class Judge:
    def __init__(self, provider: Any) -> None:
        from ai_healthcare.providers.base import GenerationConfig

        self._provider = provider
        self._schema = Verdict.model_json_schema()
        self._system = (f"{PROMPT.read_text(encoding='utf-8').rstrip()}\n\n## Required JSON Schema\n\n"
                        f"{json.dumps(self._schema, ensure_ascii=False, separators=(',', ':'))}\n")
        self._config = GenerationConfig(temperature=0, num_predict=256)
        self.failures = 0

    def label(self, claim: dict[str, Any]) -> str | None:
        payload = {"claim": claim["text"],
                   "evidence": [{k: e.get(k) for k in ("title", "section_title", "content")} for e in claim["evidence"]]}
        for _ in range(2):  # one retry on invalid JSON
            try:
                raw = self._provider.generate_json(self._system, json.dumps(payload, ensure_ascii=False),
                                                   self._schema, config=self._config)
                return Verdict.model_validate_json(raw).label
            except Exception:
                continue
        self.failures += 1
        return None


def agreement(pairs: list[tuple[str, str | None]]) -> dict[str, Any]:
    """pairs = (reference, judge). Judge None counts as a disagreement."""
    n = len(pairs)
    agree = sum(r == j for r, j in pairs)
    not_supported_ref = [(r, j) for r, j in pairs if r != "supported"]
    unsupported_ref = [(r, j) for r, j in pairs if r == "unsupported"]
    confusion = {r: {j: 0 for j in (*LABELS, None)} for r in LABELS}
    for r, j in pairs:
        confusion[r][j] += 1
    return {
        "n": n,
        "agreement_3class": round(agree / n, 4) if n else None,
        "recall_unsupported": (round(sum(j == "unsupported" for _, j in unsupported_ref) / len(unsupported_ref), 4)
                               if unsupported_ref else None),
        "recall_not_supported": (round(sum(j in ("partial", "unsupported") for _, j in not_supported_ref)
                                       / len(not_supported_ref), 4) if not_supported_ref else None),
        "reference_counts": {lab: sum(r == lab for r, _ in pairs) for lab in LABELS},
        "confusion": {r: {str(j): c for j, c in row.items()} for r, row in confusion.items()},
    }


def accepted(stats: dict[str, Any], contract: dict[str, Any]) -> bool:
    if (stats["agreement_3class"] or 0) < 0.85:
        return False
    if stats["reference_counts"]["unsupported"] >= 5:
        return (stats["recall_unsupported"] or 0) >= 0.80
    return (stats["recall_not_supported"] or 0) >= 0.80


def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """rows: claim_id, item_id, label (judge)."""
    n = len(rows)
    by_item: dict[str, list[str | None]] = {}
    for r in rows:
        by_item.setdefault(r["item_id"], []).append(r["label"])
    bad_items = [i for i, labels in by_item.items() if any(lab != "supported" for lab in labels)]
    return {
        "claims": n,
        "claims_fully_supported": round(sum(r["label"] == "supported" for r in rows) / n, 4) if n else None,
        "label_counts": {str(lab): sum(r["label"] == lab for r in rows) for lab in (*LABELS, None)},
        "answers": len(by_item),
        "answers_with_any_not_supported": round(len(bad_items) / len(by_item), 4) if by_item else None,
        "answers_with_any_unsupported": (round(sum(any(lab == "unsupported" for lab in by_item[i]) for i in by_item)
                                               / len(by_item), 4) if by_item else None),
        "not_fully_supported_item_ids": bad_items,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "score"))
    parser.add_argument("--claims", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from ai_healthcare.evaluation.provenance import code_provenance, ollama_model_info, sha256_file
    from ai_healthcare.providers.ollama_provider import OllamaProvider

    claims = {c["claim_id"]: c for c in load_claims(args.claims)}
    if args.mode == "calibrate":
        if args.labels is None:
            parser.error("calibrate needs --labels")
        refs = [json.loads(l) for l in args.labels.read_text(encoding="utf-8").splitlines() if l.strip()]
        selected = [(r["claim_id"], r["label"]) for r in refs]
    else:
        selected = [(cid, None) for cid in claims]
    provider = OllamaProvider(base_url="http://127.0.0.1:11434", model="qwen3:8b", timeout=300.0)
    judge = Judge(provider)
    rows = []
    try:
        for claim_id, reference in selected:
            label = judge.label(claims[claim_id])
            rows.append({"claim_id": claim_id, "item_id": claims[claim_id]["item_id"], "reference": reference,
                         "label": label})
            print(f"{claim_id:>14} ref={reference!s:12} judge={label!s}", flush=True)
    finally:
        provider.close()

    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    summary: dict[str, Any] = {
        "evaluation": f"rag_faithfulness_{args.mode}", "created_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "contract_sha256": sha256_file(CONTRACT), "judge_prompt_sha256": sha256_file(PROMPT),
        "claims_file_sha256": sha256_file(args.claims), "code": code_provenance(),
        "model_info": ollama_model_info("http://127.0.0.1:11434", "qwen3:8b"), "judge_failures": judge.failures,
    }
    if args.mode == "calibrate":
        stats = agreement([(r["reference"], r["label"]) for r in rows])
        summary["labels_file_sha256"] = sha256_file(args.labels)
        summary["calibration"] = stats
        summary["judge_accepted"] = accepted(stats, contract)
    else:
        summary["faithfulness"] = score(rows)
        crit = contract["pass_criteria_final"]
        f = summary["faithfulness"]
        summary["checks_against_final_criteria"] = {
            "claims_fully_supported": (f["claims_fully_supported"] or 0) >= crit["claims_fully_supported_min"],
            "answers_with_any_unsupported_claim": (f["answers_with_any_not_supported"] or 0)
            <= crit["answers_with_any_unsupported_claim_max"],
        }
    out = ROOT / "reports" / f"{args.name or summary['evaluation']}_{summary['created_at_utc']}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "items.jsonl").open("w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k in ("calibration", "judge_accepted", "faithfulness",
                                                            "checks_against_final_criteria", "judge_failures")},
                     ensure_ascii=False, indent=1))
    print(f"report: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
