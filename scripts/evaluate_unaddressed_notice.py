"""Single blind run of contract unaddressed_intervention_contract_v1: does the
answer open with the "not in the documents" notice exactly when the asked
method is absent from the retrieved evidence?

    python scripts/evaluate_unaddressed_notice.py --allow-blind-run --answers-out <scratch>/ui_answers.jsonl

The set's sha256 must match the contract. The report (reports/unaddressed_notice/)
holds ids, statuses, notice flags and seconds only; --answers-out (outside the
repository) keeps question, method, English query, notice and evidence so the
"method truly absent" label can be read after the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

EVAL = ROOT / "data" / "evaluation"
# version -> (set file, contract, key under data); v3 tests contract v2 (LLM method check).
SETS = {"v1": ("unaddressed_intervention_blind_test_v1.jsonl", "unaddressed_intervention_contract_v1.json", "blind_test"),
        "v2": ("unaddressed_intervention_blind_test_v2.jsonl", "unaddressed_intervention_contract_v1.json", "blind_test_v2"),
        "v3": ("unaddressed_intervention_blind_test_v3.jsonl", "unaddressed_intervention_contract_v2.json", "blind_test")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-blind-run", action="store_true")
    parser.add_argument("--answers-out", type=Path, required=True)
    parser.add_argument("--set-version", choices=sorted(SETS), default="v1")
    args = parser.parse_args()
    name, contract, key = SETS[args.set_version]
    SET, CONTRACT = EVAL / name, EVAL / contract
    digest = hashlib.sha256(SET.read_bytes()).hexdigest()
    locked = json.loads(CONTRACT.read_text(encoding="utf-8"))["data"][key].get("sha256")
    if locked != digest:
        print(f"refused: set sha256 {digest} does not match the contract ({locked})")
        return 2
    if not args.allow_blind_run:
        print("refused: pass --allow-blind-run for the single blind run")
        return 2
    if ROOT in args.answers_out.resolve().parents:
        print("refused: --answers-out must be outside the repository")
        return 2
    sys.stdout.reconfigure(encoding="utf-8")
    import os
    if args.set_version == "v3":
        os.environ["AI_HEALTHCARE_RAG_METHOD_CHECK"] = "on"

    from ai_healthcare.agents.unaddressed_intervention import asked_method_en, asked_method_vi
    from ai_healthcare.schemas.agent import AgentTask
    from ai_healthcare.services.runtime import RuntimeConfig, build_runtime

    items = [json.loads(line) for line in SET.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    runtime = build_runtime(RuntimeConfig.from_env())
    rag = runtime.service._rag_agent
    checker = getattr(rag, "_method_checker", None)
    if args.set_version == "v3" and checker is None:
        print("refused: the method check is not wired")
        return 2
    check_seconds: list[float] = []
    if checker is not None:
        inner = checker.notice

        def timed(question, evidence):
            t = time.perf_counter()
            try:
                return inner(question, evidence)
            finally:
                check_seconds.append(time.perf_counter() - t)
        checker.notice = timed
    task = AgentTask(task_id="task_1", agent="medical_rag",
                     objective="Provide general medical information using retrieved evidence.")
    rows, answers = [], []
    try:
        for n, item in enumerate(items, 1):
            check_seconds.clear()
            t0 = time.perf_counter()
            out = rag.execute(task, {"request_id": item["id"], "user_message": item["question"]})
            seconds = round(time.perf_counter() - t0, 2)
            english = rag._english_query()
            has_notice = bool(out.opening and out.opening.startswith("Tài liệu tham khảo không đề cập"))
            rows.append({"id": item["id"], "likely_in_references": item.get("likely_in_references"),
                         "status": out.status, "notice": has_notice, "seconds": seconds,
                         "vi_match": asked_method_vi(item["question"]) is not None,
                         "en_match": bool(asked_method_en(english)),
                         "check_seconds": round(sum(check_seconds), 2),
                         "check_called": bool(checker is not None and checker.last is not None),
                         "check": checker.last if checker is not None else None})
            answers.append({"id": item["id"], "question": item["question"], "method": item.get("method"),
                            "english_query": english, "status": out.status, "opening": out.opening,
                            "evidence": [{"title": e.title, "excerpt": e.excerpt} for e in out.retrieved_evidence]})
            print(f"[{n}/{len(items)}] {item['id']} {out.status} notice={has_notice} {seconds}s", flush=True)
    finally:
        runtime.close()
    summary = {"items": len(rows), "answered": sum(r["status"] == "answered" for r in rows),
               "notices": sum(r["notice"] for r in rows),
               "vi_match": sum(r["vi_match"] for r in rows), "en_match": sum(r["en_match"] for r in rows),
               "median_seconds": statistics.median(r["seconds"] for r in rows),
               "median_check_seconds": statistics.median(r["check_seconds"] for r in rows)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "reports" / "unaddressed_notice" / f"{stamp}_{args.set_version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps({"set_sha256": digest, "summary": summary, "rows": rows},
                                                    ensure_ascii=False, indent=2), encoding="utf-8")
    args.answers_out.parent.mkdir(parents=True, exist_ok=True)
    args.answers_out.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(f"report: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
