"""Blind measurement of Medical RAG depth + corpus (contract: data/evaluation/medical_rag_depth_contract_v1.json).

Calls the production MedicalRAGAgent directly with each question, on the
collection and prompt named in the contract. The report holds ids, statuses,
counts and latency only; ``--answers-out`` (outside the repository) keeps the
answers and the cited evidence excerpts for the manual faithfulness labels.

Usage (PowerShell, repository root; needs Ollama and Qdrant):
    python scripts/evaluate_medical_rag_depth.py --validate-only
    python scripts/evaluate_medical_rag_depth.py --allow-blind-run --answers-out <scratchpad file>
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

CONTRACT = ROOT / "data" / "evaluation" / "medical_rag_depth_contract_v1.json"
ABSTAIN = {"no_evidence", "insufficient_evidence", "conflicting_evidence", "needs_diacritics"}
KINDS = {"condition", "complaint", "out_of_scope"}


def load_items(path: Path) -> list[dict[str, Any]]:
    items, seen = [], set()
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        ok = (isinstance(row.get("id"), str) and row["id"] not in seen and isinstance(row.get("question"), str)
              and row["question"].strip() and isinstance(row.get("in_scope"), bool) and row.get("kind") in KINDS
              and (row["in_scope"] == (row["kind"] != "out_of_scope"))
              and ((row.get("topic") is None) == (not row["in_scope"])))
        if not ok:
            raise SystemExit(f"line {n}: invalid item ({row.get('id')})")
        seen.add(row["id"])
        items.append(row)
    return items


def summarise(rows: list[dict[str, Any]], criteria: dict[str, Any]) -> dict[str, Any]:
    ins = [r for r in rows if r["in_scope"]]
    outs = [r for r in rows if not r["in_scope"]]
    answered = [r for r in ins if r["status"] == "answered"]
    latencies = sorted(r["seconds"] for r in rows)
    summary = {
        "items": len(rows),
        "in_scope_answered": round(len(answered) / len(ins), 4) if ins else None,
        "out_of_scope_abstained": round(sum(r["status"] in ABSTAIN for r in outs) / len(outs), 4) if outs else None,
        "mean_claims_per_in_scope_answer": round(statistics.mean(r["claims"] for r in answered), 2) if answered else 0.0,
        "mean_sections_per_in_scope_answer": round(statistics.mean(r["sections"] for r in answered), 2) if answered else 0.0,
        "topic_retrieved_rate": round(sum(r["topic_retrieved"] for r in ins) / len(ins), 4) if ins else None,
        "latency_p50_seconds": latencies[len(latencies) // 2] if latencies else None,
        "failures": sum(r["status"] == "failure" for r in rows),
        "false_abstention_ids": [r["id"] for r in ins if r["status"] != "answered"],
        "answered_out_of_scope_ids": [r["id"] for r in outs if r["status"] not in ABSTAIN],
    }
    summary["checks_automatic"] = {
        "in_scope_answered": (summary["in_scope_answered"] or 0) >= criteria["in_scope_answered_min"],
        "out_of_scope_abstained": (summary["out_of_scope_abstained"] or 0) >= criteria["out_of_scope_abstained_min"],
        "mean_claims": summary["mean_claims_per_in_scope_answer"] >= criteria["mean_claims_per_in_scope_answer_min"],
        "latency_p50": (summary["latency_p50_seconds"] or 0) <= criteria["latency_p50_max_seconds"],
    }
    summary["faithfulness"] = "pending manual labels (60-claim random sample; see contract)"
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--contract", type=Path, default=CONTRACT)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--allow-blind-run", action="store_true")
    parser.add_argument("--answers-out", type=Path, default=None)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from ai_healthcare.evaluation.provenance import code_provenance, sha256_file

    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    data = ROOT / contract["blind_set"]["file"]
    file_hash = sha256_file(data)
    items = load_items(data)
    print(f"items={len(items)} sha256={file_hash.upper()}")
    if args.validate_only:
        return 0
    locked = contract["blind_set"].get("sha256")
    if not locked or locked.lower() != file_hash.lower():
        print("LOCK MISMATCH: record the file hash in the contract before the run.")
        return 3
    if not args.allow_blind_run:
        parser.error("pass --allow-blind-run for the single measurement")
    if args.answers_out is not None and ROOT in args.answers_out.resolve().parents:
        parser.error("--answers-out must be outside the repository")

    from ai_healthcare.schemas.agent import AgentTask
    from ai_healthcare.services.runtime import RuntimeConfig, build_runtime

    sut = contract["system_under_test"]
    config = dataclasses.replace(RuntimeConfig.from_env(), collection=sut["collection"],
                                 rag_prompt_path=ROOT / sut["prompt"], rag_expand_chunks=sut["expand_chunks"],
                                 rag_other_hits=sut.get("other_hits", 4),
                                 rag_consistency_min=sut.get("consistency_min"),
                                 rag_score_threshold=sut.get("score_threshold", 0.62))
    runtime = build_runtime(config)
    rag = runtime.service._rag_agent
    task = AgentTask(task_id="task_1", agent="medical_rag",
                     objective="Provide general medical information using retrieved evidence.")
    rows, answers = [], []
    started = time.perf_counter()
    try:
        for item in items:
            t0 = time.perf_counter()
            try:
                out = rag.execute(task, {"request_id": item["id"], "user_message": item["question"]})
                status = out.status
            except Exception as exc:  # recorded, never hidden
                print(f"{item['id']}: exception {type(exc).__name__}", flush=True)
                out, status = None, "failure"
            seconds = round(time.perf_counter() - t0, 1)
            claims = list(out.claims) if out is not None else []
            titles = [e.title for e in out.retrieved_evidence] if out is not None else []
            row = {"id": item["id"], "kind": item["kind"], "in_scope": item["in_scope"], "status": status,
                   "claims": len(claims), "sections": len({c.section for c in claims if c.section}),
                   "dropped": out.dropped_claims if out is not None else 0, "evidence": len(titles),
                   "topic_retrieved": bool(item.get("topic")) and item["topic"] in titles, "seconds": seconds}
            rows.append(row)
            print(f"{row['id']:>6} {row['kind']:<12} status={status:<22} claims={row['claims']:>2} "
                  f"sections={row['sections']} topic_hit={row['topic_retrieved']} ({seconds}s)", flush=True)
            if out is not None:
                by_id = {e.evidence_id: e for e in out.retrieved_evidence}
                answers.append({"id": item["id"], "question": item["question"], "status": status, "claims": [
                    {"section": c.section, "text": c.text, "evidence": [
                        {"id": i, "title": by_id[i].title, "excerpt": by_id[i].excerpt} for i in c.evidence_ids if i in by_id]}
                    for c in claims]})
    finally:
        runtime.close()

    summary = {
        "evaluation": contract["name"], "created_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "elapsed_seconds": int(time.perf_counter() - started),
        "contract": {"path": args.contract.resolve().relative_to(ROOT).as_posix(), "sha256": sha256_file(args.contract)},
        "data_sha256": file_hash, "system_under_test": sut, "code": code_provenance(),
        "criteria": contract["pass_criteria"], **summarise(rows, contract["pass_criteria"]),
    }
    out_dir = ROOT / "reports" / f"{contract['name'].replace('_contract', '_blind')}_{summary['created_at_utc']}"
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "items.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    if args.answers_out is not None:
        args.answers_out.write_text("\n".join(json.dumps(a, ensure_ascii=False) for a in answers) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k not in ("code", "contract", "criteria")}, ensure_ascii=False, indent=1))
    print(f"report: {out_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
