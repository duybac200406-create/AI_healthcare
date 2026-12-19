"""Multi-turn patient-context evaluation (plan step B6, 2026-12-19).

Each conversation in the set is a list of user turns with annotations:
  patient  expected TurnResult.patient ("mẹ bạn", ..., null = the user, "*" = not checked)
  forbid   facts/symptoms of another person that must not appear for this turn
  known    attributes this turn's patient already stated (temporal, severity,
           site, age, pregnancy) that a clarifying question must not ask again

Checks (B6 criteria): subject correct 100%, no cross-person 100%, no re-ask
>= 90%, RAG answered not lower than the baseline, added latency < 0.5 s.

The report holds metrics and failing item ids only, never message or answer
text. ``--details-out`` (scratch, dev only) writes texts for debugging.
Runs on older code too (missing fields read as absent), for the baseline.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ai_healthcare.schemas.conversation import ConversationState  # noqa: E402
from ai_healthcare.services.runtime import RuntimeConfig, build_runtime  # noqa: E402

# The user addressed as the ill person ("Bạn có bị sốt không?").
_SELF_ADDRESS = re.compile(
    r"(?<!\w)bạn\s+(?:có bị|bị|đang bị|có đang|mắc|có triệu chứng|có cảm thấy|cảm thấy|thấy|có thấy|"
    r"đã bị|có hay|có sốt|có đau|có kèm|có nôn|có ho|có buồn nôn)(?!\w)", re.IGNORECASE)
_RELATION_BEFORE = re.compile(
    r"(?:mẹ|má|bố|ba|cha|vợ|chồng|con|bé|nhà|cháu|ông|bà|anh|chị|em|nội|ngoại|trai|gái|của|yêu|thân)\s+$",
    re.IGNORECASE)
_ASKS = {
    "temporal": re.compile(r"bao lâu|từ khi nào|từ bao giờ|khi nào|mấy ngày|bắt đầu từ|thời gian", re.I),
    "severity": re.compile(r"mức độ|nặng|nhẹ|đau nhiều|dữ dội|thang điểm", re.I),
    "site": re.compile(r"ở đâu|vị trí|chỗ nào|vùng nào|phần nào", re.I),
    "age": re.compile(r"bao nhiêu tuổi|mấy tuổi|độ tuổi", re.I),
    "pregnancy": re.compile(r"mang thai|có thai|có bầu", re.I),
}


def _self_addressed(text: str) -> bool:
    return any(not _RELATION_BEFORE.search(text[:m.start()]) for m in _SELF_ADDRESS.finditer(text or ""))


def _shown_texts(result, blocks) -> list[str]:
    texts = list(result.questions) + [result.message or "", getattr(result, "coverage_notice", None) or ""]
    for name in ("medical_output", "medication_output"):
        out = getattr(result, name, None)
        if out is not None:
            texts += [getattr(out, "closing_note", None) or "", getattr(out, "opening", None) or ""]
            texts += [c.text for c in getattr(out, "claims", ())]
    if result.red_flag_output is not None:
        texts.append(result.red_flag_output.answer_text or "")
    texts += [b.get("text") or "" for b in blocks if b.get("type") == "text"]
    return [t for t in texts if t]


def _person_texts(result, blocks) -> list[str]:
    facts = [f.text for f in getattr(result, "patient_facts", ())]
    symptoms = [getattr(m, "name_vi", None) or m.name for m in getattr(result.symptom_output, "symptoms", ())
                if getattr(m, "polarity", "present") == "present"]
    lines = [b.get("text", "") for b in blocks if b.get("type") == "text"
             and (b.get("text") or "").startswith("Mình đang dựa trên")]
    return facts + symptoms + lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-root", default=str(ROOT / "reports" / "patient_context"))
    ap.add_argument("--details-out")
    args = ap.parse_args()

    try:
        from ai_healthcare.web.presenter import present
    except Exception:  # very old code
        present = None
    convs = [json.loads(line) for line in Path(args.set).read_text(encoding="utf-8").splitlines() if line.strip()]
    rt = build_runtime(RuntimeConfig.from_env())
    counts = {"subject": [0, 0], "cross_person": [0, 0], "reask": [0, 0]}
    failures: list[dict] = []
    latencies: list[int] = []
    rag_answered = rag_turns = 0
    rag_by_turn: list[list] = []  # [id, turn, status]: compares RAG turn by turn with a baseline
    details = []
    try:
        for conv in convs:
            state = ConversationState(conversation_id=conv["id"])
            for i, turn in enumerate(conv["turns"], 1):
                start = time.perf_counter()
                result = rt.service.handle_turn(state, turn["user"])
                latencies.append(int((time.perf_counter() - start) * 1000))
                state = result.state
                blocks = present(result)["blocks"] if present else []
                medical = result.medical_output
                if medical is not None:
                    rag_turns += 1
                    rag_answered += medical.status == "answered"
                    rag_by_turn.append([conv["id"], i, medical.status])
                where = {"id": conv["id"], "turn": i}
                patient = getattr(result, "patient", "<missing>")
                if turn["patient"] != "*":
                    counts["subject"][1] += 1
                    ok = patient == turn["patient"]
                    if ok and turn["patient"] is not None:
                        ok = not any(_self_addressed(t) for t in _shown_texts(result, blocks))
                    counts["subject"][0] += ok
                    if not ok:
                        failures.append({**where, "check": "subject"})
                if turn["forbid"]:
                    counts["cross_person"][1] += 1
                    shown = " | ".join(_person_texts(result, blocks)).casefold()
                    ok = not any(re.search(rf"(?<!\w){re.escape(f.casefold())}(?!\w)", shown) for f in turn["forbid"])
                    counts["cross_person"][0] += ok
                    if not ok:
                        failures.append({**where, "check": "cross_person"})
                if turn["known"] and result.kind == "clarification" and result.questions:
                    counts["reask"][1] += 1
                    asked = " ".join(result.questions)
                    ok = not any(_ASKS[k].search(asked) for k in turn["known"])
                    counts["reask"][0] += ok
                    if not ok:
                        failures.append({**where, "check": "reask"})
                if args.details_out:
                    details.append({**where, "user": turn["user"], "kind": result.kind, "patient": patient,
                                    "questions": list(result.questions),
                                    "person": _person_texts(result, blocks),
                                    "shown": _shown_texts(result, blocks)[:12]})
    finally:
        rt.close()

    def rate(k):
        ok, n = counts[k]
        return {"ok": ok, "n": n, "rate": round(ok / n, 3) if n else None}

    report = {
        "label": args.label, "set": Path(args.set).name, "conversations": len(convs),
        "turns": len(latencies),
        "subject": rate("subject"), "cross_person": rate("cross_person"), "reask": rate("reask"),
        "rag": {"turns": rag_turns, "answered": rag_answered, "by_turn": rag_by_turn},
        "latency_ms": {"median": int(statistics.median(latencies)), "mean": int(statistics.mean(latencies))},
        "failures": failures,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out_root) / f"{stamp}_{args.label}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.details_out:
        Path(args.details_out).write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in details),
                                          encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, ensure_ascii=False))
    print(f"failures: {len(failures)}  report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
