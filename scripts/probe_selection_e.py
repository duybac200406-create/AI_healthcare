"""Day-2 probe of lever E (contract latency_frame_v2_contract_v1): qwen3 selects numbered
segments for frame v2. Dev questions only. Usage:
    python scripts/probe_selection_e.py <answers_out_outside_repo> prompts/medical_rag_system_v12_draft.md
"""
import json, re, sys, time
from pathlib import Path
from ai_healthcare.services import call_trace
from ai_healthcare.services.runtime import RuntimeConfig, build_runtime
from ai_healthcare.schemas.evidence import EvidenceReference

OUT = Path(sys.argv[1]); TRACE = OUT.with_suffix(".trace.jsonl")
if TRACE.exists(): TRACE.unlink()
SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
SECTIONS = ["direct_answer", "what_to_do", "when_to_see_doctor", "causes", "doctor_care", "more_info"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["status", "claims", "reason"],
          "properties": {
              "status": {"type": "string", "enum": ["answered", "insufficient_evidence", "conflicting_evidence"]},
              "claims": {"type": "array", "maxItems": 14, "items": {
                  "type": "object", "additionalProperties": False, "required": ["section", "segments"],
                  "properties": {"section": {"type": "string", "enum": SECTIONS},
                                 "segments": {"type": "array", "minItems": 1, "maxItems": 4,
                                              "items": {"type": "integer"}}}}},
              "reason": {"type": ["string", "null"]}}}
system = Path(sys.argv[2]).read_text(encoding="utf-8") + "\n\n# JSON Schema\n" + json.dumps(SCHEMA)

dev = [json.loads(l) for l in open("data/evaluation/medical_rag_vi_dev_v2.jsonl", encoding="utf-8")]
questions = [(d["id"], d["question"]) for d in dev[:12]] + [
    ("B-iron", "thiếu máu do thiếu sắt là gì và điều trị thế nào"), ("B-gout", "bệnh gút nên kiêng ăn những gì"),
    ("B-gall", "sỏi mật có nguy hiểm không"), ("B-hepb", "viêm gan B lây qua những đường nào")]

rt = build_runtime(RuntimeConfig.from_env())
rag = rt.service._rag_agent
provider = rag._provider
call_trace.enable(TRACE)
lines, rows = [], []
for qid, q in questions:
    hits = rag._retriever.retrieve(q, top_k=rag._top_k, filters=None, score_threshold=rag._score_threshold)
    evidence = [EvidenceReference.from_search_result(f"E{i}", h) for i, h in enumerate(hits, 1)]
    segs, payload, n = {}, [], 0
    for ev in evidence:
        items = []
        for s in SPLIT.split(ev.excerpt):
            if len(s.strip()) >= 3:
                n += 1; segs[n] = (ev.evidence_id, s.strip()); items.append(f"{n}: {s.strip()}")
        payload.append({"evidence_id": ev.evidence_id, "title": ev.title, "section_title": ev.section_title,
                        "segments": items})
    user = json.dumps({"user_question": q, "retrieved_evidence": payload}, ensure_ascii=False, separators=(",", ":"))
    t0 = time.perf_counter()
    raw = provider.generate_json(system, user, SCHEMA, config=rag._generation_config) if evidence else '{"status":"no_evidence","claims":[]}'
    sec = time.perf_counter() - t0
    d = json.loads(raw)
    ids = [s for c in d.get("claims", []) for s in c["segments"]]
    bad = [s for s in ids if s not in segs]
    cross = sum(len({segs[s][0] for s in c["segments"] if s in segs}) > 1 for c in d.get("claims", []))
    order_ok = [SECTIONS.index(c["section"]) for c in d.get("claims", [])] == sorted(SECTIONS.index(c["section"]) for c in d.get("claims", []))
    da = sum(c["section"] == "direct_answer" for c in d.get("claims", []))
    rows.append({"id": qid, "status": d.get("status"), "sec": round(sec, 1), "claims": len(d.get("claims", [])),
                 "ids": len(ids), "bad_ids": len(bad), "cross_item_claims": cross, "frame_order": order_ok,
                 "direct_answer": da, "segments_offered": n, "out_chars": len(raw)})
    print(rows[-1], flush=True)
    lines.append(f"\n=== {qid} {q}\n  titles: {list(dict.fromkeys(e.title for e in evidence))}\n  status: {d.get('status')} {d.get('reason') or ''}")
    for c in d.get("claims", []):
        lines.append(f"  [{c['section']}] " + " | ".join(segs[s][1] if s in segs else f"<BAD {s}>" for s in c["segments"]))
    OUT.write_text("\n".join(lines), encoding="utf-8")
call_trace.disable()
gen = [json.loads(l) for l in TRACE.read_text(encoding="utf-8").splitlines()]
gen = [r for r in gen if r.get("type") == "call" and "probe_select" in r.get("step", "") or (r.get("type") == "call" and r.get("model", "").startswith("qwen3") and r.get("eval_count", 0) > 40)]
print("generator calls", len(gen), "median eval tokens", sorted(r["eval_count"] for r in gen)[len(gen)//2] if gen else None,
      "median gen sec", sorted(r["sec"] for r in gen)[len(gen)//2] if gen else None)
rt.close()
