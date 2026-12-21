"""Multi-turn patient-context evaluation (plan step B6, 2026-12-19).

Each conversation in the set is a list of user turns with annotations:
  patient  expected TurnResult.patient ("mẹ bạn", ..., null = the user, "*" = not checked)
  forbid   facts/symptoms of another person that must not appear for this turn
  known    attributes this turn's patient already stated (temporal, severity,
           site, age, pregnancy) that a clarifying question must not ask again

Checks (B6 criteria): subject correct 100%, no cross-person 100%, no re-ask
>= 90%, RAG answered not lower than the baseline, added latency < 0.5 s.

Criteria from 2026-12-20 (user decision after blind v3, fixed before blind v4):
  cross_person   no fact, extracted symptom or context line of another person
                 (what the system USED) = 100%
  subject_clear  first turns and turns whose patient changes: the right person
                 (same person under another label counts) or "cho ai?" = 100%
  subject_all    every checked turn: the right person and no text addressing
                 the user as the ill person, or "cho ai?" >= 97%
  asks           "cho ai?" questions <= 15% of turns, never two in a row
  reask >= 90%, RAG answered on paired turns >= baseline, latency < 0.5 s.
Reported apart (2026-12-21): "neutral" turns (patient "người bệnh", unsure:
the answer names nobody) and both subject rates with neutral counted correct.
When the system asks "cho ai?", the simulated user answers from the label
("cho tôi" / "cho mẹ tôi") and the answer's result is scored for the turn.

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


_SYNONYMS = {"má bạn": "mẹ bạn", "ba bạn": "bố bạn", "cha bạn": "bố bạn"}
# A generic label and a specific one name the same person ("ông" / "ông nội").
_GENERIC = {"ông của bạn": "ông", "bà của bạn": "bà", "chị của bạn": "chị", "anh của bạn": "anh",
            "em của bạn": "em", "con bạn": "con", "bạn của bạn": "bạn", "người yêu của bạn": "người yêu"}
_FAMILY = {"ông nội của bạn": "ông", "ông ngoại của bạn": "ông", "bà nội của bạn": "bà",
           "bà ngoại của bạn": "bà", "chị gái bạn": "chị", "anh trai bạn": "anh", "em gái bạn": "em",
           "em trai bạn": "em", "con trai bạn": "con", "con gái bạn": "con", "bé nhà bạn": "con",
           "bạn thân của bạn": "bạn", "bạn trai của bạn": "người yêu", "bạn gái của bạn": "người yêu"}


def same_person(got, expected) -> bool:
    if got == expected:
        return True
    if got is None or expected is None or not isinstance(got, str):
        return False
    got, expected = _SYNONYMS.get(got, got), _SYNONYMS.get(expected, expected)
    if got == expected:
        return True
    family = lambda label: _GENERIC.get(label) or _FAMILY.get(label)  # noqa: E731
    generic = got in _GENERIC or expected in _GENERIC
    return generic and family(got) is not None and family(got) == family(expected)


def answer_for(label) -> str:
    """What the simulated user answers to "cho ai?"."""
    if not isinstance(label, str) or label == "*":
        return "cho tôi"
    label = _SYNONYMS.get(label, label)
    if label == "bé nhà bạn":
        return "cho bé nhà tôi"
    return "cho " + label.replace(" của bạn", " tôi").replace(" bạn", " tôi")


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
    counts = {"subject": [0, 0], "cross_person": [0, 0], "reask": [0, 0],
              "subject_clear": [0, 0], "subject_all": [0, 0],
              "subject_clear_neutral_ok": [0, 0], "subject_all_neutral_ok": [0, 0], "neutral": [0, 0]}
    asks = consecutive_asks = 0
    failures: list[dict] = []
    latencies: list[int] = []
    rag_answered = rag_turns = 0
    rag_by_turn: list[list] = []  # [id, turn, status]: compares RAG turn by turn with a baseline
    details = []
    try:
        for conv in convs:
            state = ConversationState(conversation_id=conv["id"])
            last_label = "<start>"
            asked_before = False
            for i, turn in enumerate(conv["turns"], 1):
                start = time.perf_counter()
                result = rt.service.handle_turn(state, turn["user"])
                latencies.append(int((time.perf_counter() - start) * 1000))
                state = result.state
                asked = getattr(state, "patient_question", None) is not None
                if asked:
                    asks += 1
                    consecutive_asks += asked_before
                    result = rt.service.handle_turn(state, answer_for(turn["patient"]))
                    state = result.state
                asked_before = asked
                blocks = present(result)["blocks"] if present else []
                medical = result.medical_output
                if medical is not None:
                    rag_turns += 1
                    rag_answered += medical.status == "answered"
                    rag_by_turn.append([conv["id"], i, medical.status])
                where = {"id": conv["id"], "turn": i}
                patient = getattr(result, "patient", "<missing>")
                if turn["patient"] != "*":
                    person = asked or same_person(patient, turn["patient"])
                    clear = last_label == "<start>" or not same_person(turn["patient"], last_label)
                    last_label = turn["patient"]
                    if clear:
                        counts["subject_clear"][1] += 1
                        counts["subject_clear"][0] += person
                        if not person:
                            failures.append({**where, "check": "subject_clear"})
                    named_ok = asked or not (turn["patient"] is not None and
                                             any(_self_addressed(t) for t in _shown_texts(result, blocks)))
                    # Neutral wording (user decision 2026-12-21): the answer names
                    # nobody. Reported apart; the criteria above stay as written.
                    neutral = patient == "người bệnh" and getattr(result, "patient_sure", True) is False
                    counts["neutral"][1] += 1
                    counts["neutral"][0] += neutral
                    k = "subject_clear_neutral_ok"
                    if clear:
                        counts[k][1] += 1
                        counts[k][0] += person or neutral
                    counts["subject_all_neutral_ok"][1] += 1
                    counts["subject_all_neutral_ok"][0] += (person or neutral) and named_ok
                    counts["subject_all"][1] += 1
                    counts["subject_all"][0] += person and named_ok
                    if not (person and named_ok):
                        failures.append({**where, "check": "subject_all"})
                    counts["subject"][1] += 1
                    ok = patient == turn["patient"]
                    if ok and turn["patient"] is not None:
                        ok = not any(_self_addressed(t) for t in _shown_texts(result, blocks))
                    counts["subject"][0] += ok
                    if not ok:
                        failures.append({**where, "check": "subject_exact"})
                if turn["forbid"]:
                    counts["cross_person"][1] += 1
                    shown = " | ".join(_person_texts(result, blocks)).casefold()
                    ok = not any(re.search(rf"(?<!\w){re.escape(f.casefold())}(?!\w)", shown) for f in turn["forbid"])
                    counts["cross_person"][0] += ok
                    if not ok:
                        failures.append({**where, "check": "cross_person"})
                if turn["known"] and result.kind == "clarification" and result.questions:
                    counts["reask"][1] += 1
                    questions = " ".join(result.questions)
                    ok = not any(_ASKS[k].search(questions) for k in turn["known"])
                    counts["reask"][0] += ok
                    if not ok:
                        failures.append({**where, "check": "reask"})
                if args.details_out:
                    details.append({**where, "user": turn["user"], "kind": result.kind, "patient": patient,
                                    "questions": list(result.questions), "asked": asked,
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
        "subject_clear": rate("subject_clear"), "subject_all": rate("subject_all"),
        "cross_person": rate("cross_person"), "reask": rate("reask"),
        "asks": {"n": asks, "rate": round(asks / max(len(latencies), 1), 3), "consecutive": consecutive_asks},
        "subject": rate("subject"),
        "neutral": rate("neutral"), "subject_clear_neutral_ok": rate("subject_clear_neutral_ok"),
        "subject_all_neutral_ok": rate("subject_all_neutral_ok"),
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
