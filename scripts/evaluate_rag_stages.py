"""Measure Medical RAG retrieval and generation separately on the DEV sets
(never a blind set). Added 2026-12-12 after "bị cảm nên uống thuốc gì":
retrieval found the right page, generation lost the answer.

Per item:
* retrieval: which documents reached the model; document-level context recall
  where the item names expected documents (medical_rag_vi_dev_v2);
* generation: status, claims generated, claims removed per guard (reason codes
  from MedicalRAGAgent.last_audit), claims shown.

Calls the production MedicalRAGAgent directly (no Symptom-agent enrichment of
the query). The report under reports/rag_stages/ holds ids and counts only;
``--answers-out`` (outside the repository) keeps question, English quote and
Vietnamese text of every shown claim for the manual check.

    python scripts/evaluate_rag_stages.py --label before --text-from-quotes off --answers-out <scratch>/before.jsonl
    python scripts/evaluate_rag_stages.py --label after  --text-from-quotes on  --answers-out <scratch>/after.jsonl
    python scripts/evaluate_rag_stages.py --compare reports/rag_stages/<a> reports/rag_stages/<b>
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

EVAL = ROOT / "data" / "evaluation"
ANSWERED = "answered"
# The live probe that started this work; reported apart from the dev sets.
PROBES = [{"id": "probe-cold", "set": "probe", "question": "bị cảm nên uống thuốc gì", "in_scope": True,
           "expected_doc_ids": []}]


def load_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line in (EVAL / "medical_rag_vi_dev_v2.jsonl").read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            items.append({"id": row["id"], "set": "rag_dev_v2", "question": row["question"],
                          "in_scope": row.get("in_scope", True), "expected_doc_ids": row.get("expected_doc_ids", [])})
    for line in (EVAL / "symptom_otc_dev_v1.jsonl").read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            items.append({"id": row["id"], "set": "otc_dev_v1", "question": row["text"],
                          "in_scope": True, "expected_doc_ids": []})
    return items + PROBES


def run(args: argparse.Namespace) -> int:
    from ai_healthcare.schemas.agent import AgentTask
    from ai_healthcare.services.runtime import RuntimeConfig, build_runtime

    config = dataclasses.replace(RuntimeConfig.from_env(), rag_text_from_quotes=args.text_from_quotes == "on",
                                 rag_list_quotes=args.list_quotes == "on")
    runtime = build_runtime(config)
    rag = runtime.service._rag_agent
    task = AgentTask(task_id="task_1", agent="medical_rag",
                     objective="Provide general medical information using retrieved evidence.")
    raw_outputs: list[str] = []
    generate = rag._provider.generate_json

    def capture(*a: Any, **kw: Any) -> str:  # raw generator JSON, for --answers-out only
        text = generate(*a, **kw)
        raw_outputs.append(text)
        return text

    rag._provider.generate_json = capture  # instance attribute shadows the method
    items = load_items()
    if args.limit:
        items = items[: args.limit]
    rows, answers = [], []
    try:
        for n, item in enumerate(items, 1):
            t0 = time.perf_counter()
            rag.last_audit = {}
            raw_outputs.clear()
            try:
                out = rag.execute(task, {"request_id": item["id"], "user_message": item["question"]})
                status, error = out.status, None
            except Exception as exc:  # recorded, never hidden
                out, status, error = None, "failure", type(exc).__name__
            docs = list(dict.fromkeys(e.document_id for e in out.retrieved_evidence)) if out else []
            expected = set(item["expected_doc_ids"])
            row = {
                "id": item["id"], "set": item["set"], "in_scope": item.get("in_scope"), "status": status,
                "error": error, "seconds": round(time.perf_counter() - t0, 1),
                "evidence_chunks": len(out.retrieved_evidence) if out else 0, "evidence_docs": docs,
                "recall": (bool(expected & set(docs)) if expected else None),
                "audit": dict(rag.last_audit), "shown": len(out.claims) if out else 0,
            }
            rows.append(row)
            if out is not None:
                evidence = {e.evidence_id: e.excerpt for e in out.retrieved_evidence}
                answers.append({"id": item["id"], "question": item["question"], "status": status,
                                "evidence_titles": [e.title for e in out.retrieved_evidence],
                                "claims": [{"vi": c.text, "en": c.english_text, "section": c.section,
                                            "evidence_ids": list(c.evidence_ids)} for c in out.claims],
                                "unverified_quotes": unverified_quotes(raw_outputs, evidence)})
            print(f"[{n}/{len(items)}] {item['id']} {status} shown={row['shown']} audit={row['audit']} "
                  f"recall={row['recall']} {row['seconds']}s", flush=True)
    finally:
        runtime.close()
        # Written even when a later item crashed the loop: no run is lost.
        write_report(args, config, rows, answers)
    return 0


def write_report(args: argparse.Namespace, config: Any, rows: list, answers: list) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "reports" / "rag_stages" / f"{stamp}_{args.label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"label": args.label, "text_from_quotes": args.text_from_quotes, "list_quotes": args.list_quotes, "collection": config.collection,
              "prompt": str(config.rag_prompt_path.relative_to(ROOT)), "rows": rows, "summary": summarize(rows)}
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.answers_out:
        Path(args.answers_out).write_text("\n".join(json.dumps(a, ensure_ascii=False) for a in answers) + "\n",
                                          encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=1))
    print(f"report: {out_dir}")


def unverified_quotes(raw_outputs: list[str], evidence: dict[str, str]) -> list[dict[str, Any]]:
    """Quotes of the raw generation that are not verbatim in the evidence they cite."""
    from ai_healthcare.agents.medical_rag import _quote_key

    found = []
    for raw in raw_outputs:
        try:
            claims = json.loads(raw).get("claims", [])
        except ValueError:
            continue
        for claim in claims:
            keys = [_quote_key(evidence.get(e, "")) for e in claim.get("evidence_ids", [])]
            for quote in claim.get("source_quotes", []):
                key = _quote_key(quote)
                if len(key) < 20 or not any(key in k for k in keys):
                    elsewhere = [e for e, text in evidence.items() if key and key in _quote_key(text)]
                    found.append({"quote": quote, "cited": claim.get("evidence_ids"), "too_short": len(key) < 20,
                                  "found_in": elsewhere})
    return found


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in sorted({r["set"] for r in rows}):
        sub = [r for r in rows if r["set"] == name]
        # needs_diacritics never reaches retrieval: not a retrieval miss.
        with_gold = [r for r in sub if r["recall"] is not None and r["status"] != "needs_diacritics"]
        drops: Counter = Counter()
        for r in sub:
            for k, v in r["audit"].items():
                if k not in {"raw", "kept", "text_from_quotes"}:
                    drops[k] += v
        raw = sum(r["audit"].get("raw", 0) for r in sub)
        kept = sum(r["audit"].get("kept", 0) for r in sub)
        out[name] = {
            "items": len(sub),
            "context_recall_doc": (f"{sum(r['recall'] for r in with_gold)}/{len(with_gold)}" if with_gold else None),
            "answered": sum(r["status"] == ANSWERED for r in sub),
            "statuses": dict(Counter(r["status"] for r in sub)),
            "claims_generated": raw,
            "claims_shown": kept,
            "claim_survival": round(kept / raw, 3) if raw else None,
            "dropped_by": dict(drops.most_common()),
            "text_from_quotes": sum(r["audit"].get("text_from_quotes", 0) for r in sub),
            "answered_with_gold_doc_missing": sum(1 for r in with_gold if r["status"] == ANSWERED and not r["recall"]),
            "median_seconds": sorted(r["seconds"] for r in sub)[len(sub) // 2],
        }
    return out


def compare(a: Path, b: Path) -> int:
    ra, rb = (json.loads((p / "report.json").read_text(encoding="utf-8")) for p in (a, b))
    for tag, r in (("A", ra), ("B", rb)):
        print(f"{tag} = {r['label']} (text_from_quotes={r['text_from_quotes']}, list_quotes={r.get('list_quotes')})")
    suma, sumb = summarize(ra["rows"]), summarize(rb["rows"])
    for name in suma:
        sa, sb = suma[name], sumb.get(name, {})
        print(f"\n[{name}]")
        for key in sa:
            print(f"  {key:32} {str(sa[key]):40} {str(sb.get(key))}")
    by_id = {r["id"]: r for r in rb["rows"]}
    print("\nitems whose answered/shown changed:")
    for r in ra["rows"]:
        s = by_id.get(r["id"])
        if s and (r["status"], r["shown"]) != (s["status"], s["shown"]):
            print(f"  {r['id']:12} {r['status']}/{r['shown']} -> {s['status']}/{s['shown']}")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run")
    parser.add_argument("--text-from-quotes", choices=("on", "off"), default="on")
    parser.add_argument("--list-quotes", choices=("on", "off"), default="on")
    parser.add_argument("--answers-out", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--compare", nargs=2, type=Path)
    args = parser.parse_args()
    if args.compare:
        return compare(*args.compare)
    if args.answers_out is not None and ROOT in args.answers_out.resolve().parents:
        parser.error("--answers-out must be outside the repository")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
