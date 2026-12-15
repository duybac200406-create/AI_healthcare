"""Single blind run of the latency + answer frame v2 contract
(data/evaluation/latency_frame_v2_contract_v1.json): Medical RAG as it is
today (F0) versus segment selection (lever E), on a set written by an
independent subagent.

The set's sha256 must equal ``blind.sha256`` in the contract (recorded before
the run) and ``--allow-blind-run`` must be given: the set runs once, failures
are read only afterwards, nothing is tuned on it.

    python scripts/evaluate_latency_blind.py --system F0 --allow-blind-run --answers-out <scratch>/blind_F0.jsonl
    python scripts/evaluate_latency_blind.py --system E  --allow-blind-run --answers-out <scratch>/blind_E.jsonl

Blind v2 (contract ``blind_run_v2``: rule fix + corpus v3), lever E for every
system, the collection chosen by AI_HEALTHCARE_QDRANT_COLLECTION:

    python scripts/evaluate_latency_blind.py --set-version v2 --system E --label A_v2 --allow-blind-run --answers-out <scratch>/v2_A.jsonl

Calls the production MedicalRAGAgent directly, like evaluate_rag_stages.py.
The report under reports/latency_blind/ holds ids, statuses, section headings
and seconds only; ``--answers-out`` (outside the repository) keeps question,
claim text and evidence for the judges.
"""

from __future__ import annotations

import argparse
import dataclasses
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

CONTRACT = ROOT / "data" / "evaluation" / "latency_frame_v2_contract_v1.json"
SETS = {
    "v1": (ROOT / "data" / "evaluation" / "latency_frame_v2_blind_test_v1.jsonl", "blind_run"),
    "v2": (ROOT / "data" / "evaluation" / "latency_frame_v2_blind_test_v2.jsonl", "blind_run_v2"),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=("F0", "E"), required=True)
    parser.add_argument("--allow-blind-run", action="store_true")
    parser.add_argument("--answers-out", type=Path, required=True)
    parser.add_argument("--set-version", choices=sorted(SETS), default="v1")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    SET, key = SETS[args.set_version]

    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    digest = hashlib.sha256(SET.read_bytes()).hexdigest()
    locked = (contract.get(key) or {}).get("sha256")
    if locked != digest:
        print(f"refused: set sha256 {digest} does not match the contract ({locked})")
        return 2
    if not args.allow_blind_run:
        print("refused: pass --allow-blind-run for the single blind run")
        return 2
    if ROOT in args.answers_out.resolve().parents:
        print("refused: --answers-out must be outside the repository")
        return 2

    from ai_healthcare.agents.segment_selection import FRAME_V2_HEADINGS
    from ai_healthcare.schemas.agent import AgentTask
    from ai_healthcare.services.runtime import SELECTION_RAG_PROMPT, RuntimeConfig, build_runtime

    config = RuntimeConfig.from_env()
    if args.system == "E":
        config = dataclasses.replace(config, rag_selection=True, rag_prompt_path=SELECTION_RAG_PROMPT)
    else:
        config = dataclasses.replace(config, rag_selection=False)
    items = [json.loads(line) for line in SET.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    runtime = build_runtime(config)
    rag = runtime.service._rag_agent
    task = AgentTask(task_id="task_1", agent="medical_rag",
                     objective="Provide general medical information using retrieved evidence.")
    rows, answers = [], []
    try:
        for n, item in enumerate(items, 1):
            rag.last_audit = {}
            t0 = time.perf_counter()
            try:
                out = rag.execute(task, {"request_id": item["id"], "user_message": item["question"]})
                status, error = out.status, None
            except Exception as exc:  # recorded, never hidden
                out, status, error = None, "failure", type(exc).__name__
            seconds = round(time.perf_counter() - t0, 2)
            sections = [c.section for c in out.claims] if out else []
            order = [FRAME_V2_HEADINGS.index(s) for s in sections if s in FRAME_V2_HEADINGS]
            rows.append({"id": item["id"], "kind": item.get("kind"), "in_scope": item.get("in_scope"),
                         "status": status, "error": error, "seconds": seconds, "shown": len(sections),
                         "sections": sections, "audit": dict(rag.last_audit),
                         "section0": bool(sections) and sections[0] == FRAME_V2_HEADINGS[0],
                         "frame_order": order == sorted(order) and len(order) == len(sections)})
            if out is not None:
                evidence = {e.evidence_id: e for e in out.retrieved_evidence}
                answers.append({
                    "id": item["id"], "question": item["question"], "kind": item.get("kind"), "status": status,
                    "opening": out.opening, "closing": out.closing_note,
                    "claims": [{"claim_id": f"{item['id']}-{i}", "text": c.text, "section": c.section,
                                "evidence": [{"title": evidence[e].title,
                                              "section_title": getattr(evidence[e], "section_title", None),
                                              "content": evidence[e].excerpt}
                                             for e in c.evidence_ids if e in evidence]}
                               for i, c in enumerate(out.claims, 1)]})
            print(f"[{n}/{len(items)}] {item['id']} {status} shown={len(sections)} {seconds}s", flush=True)
    finally:
        runtime.close()

    answered = [r for r in rows if r["status"] == "answered"]
    summary = {
        "system": args.system, "set": args.set_version, "label": args.label,
        "collection": config.collection, "items": len(rows), "answered": len(answered),
        "in_scope_answered": sum(r["in_scope"] is True for r in answered),
        "out_of_scope_answered": sum(r["in_scope"] is False for r in answered),
        "failures": sum(r["status"] == "failure" for r in rows),
        "median_seconds_answered": statistics.median(r["seconds"] for r in answered) if answered else None,
        "max_seconds": max(r["seconds"] for r in rows),
        "claims_shown": sum(r["shown"] for r in rows),
        "answered_with_section0": (round(sum(r["section0"] for r in answered) / len(answered), 4)
                                   if answered else None),
        "frame_order": round(sum(r["frame_order"] for r in answered) / len(answered), 4) if answered else None,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "reports" / "latency_blind" / f"{stamp}_{args.set_version}_{args.label or args.system}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps({"set_sha256": digest, "summary": summary, "rows": rows},
                                                    ensure_ascii=False, indent=2), encoding="utf-8")
    args.answers_out.parent.mkdir(parents=True, exist_ok=True)
    with args.answers_out.open("w", encoding="utf-8") as fh:
        for a in answers:
            fh.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"report: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
