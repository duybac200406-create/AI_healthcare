"""Rerun the 16 demo scenarios of docs/DEMO.md (section 4) and D17 through the
real web server (streamed endpoint), with the warm-up order of the demo checklist.

Needs a running server on its own scratch database:
    $env:PYTHONPATH = "src"; .\\.venv\\Scripts\\python.exe -m ai_healthcare.web.server --port 8010 --db <scratch>\\app.sqlite3
    python scripts/run_demo_web.py --url http://127.0.0.1:8010 --label demo --answers-out <scratch>\\demo_answers.jsonl

Registers a synthetic account; scenario 10 uses a second synthetic account whose
profile lists warfarin (RxNorm match confirmed through /api/profile/resolve).
The report (reports/demo_web/) holds scenario ids, reply kinds, block types and
seconds only; --answers-out (outside the repository) keeps the reply blocks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]

# (id, tab, turns in one conversation, profile)
SCENARIOS = [
    ("1", "health", ["Xin chào, bạn là ai?"], None),
    ("2", "health", ["Viêm gan B lây qua những đường nào?"], None),
    ("3", "health", ["Bệnh tăng huyết áp là gì và người bị tăng huyết áp cần theo dõi những gì?"], None),
    ("4", "health", ["Châm cứu có chữa khỏi bệnh trĩ không?"], None),
    ("5", "symptom", ["Bố tôi đang nói chuyện thì tự nhiên méo miệng, tay trái yếu hẳn, nói ngọng."], None),
    ("6", "symptom", ["Sau mỗi bữa ăn tôi hay bị ợ nóng, nóng rát sau xương ức, nên làm gì?",
                      "Khoảng hai tuần nay, không nôn, không sụt cân, không khó nuốt."], None),
    ("7", "symptom", ["Tôi bị chó hàng xóm cắn vào bắp chân, chảy máu ít, chưa tiêm phòng dại bao giờ."], None),
    ("8", "medication", ["Thuốc amoxcilin dùng để làm gì?", "đúng"], None),
    ("9", "medication", ["Uống ibuprofen cùng lúc với warfarin có sao không?"], None),
    ("10", "medication", ["Tôi bị đau răng, uống ibuprofen được không?"], "warfarin"),
    ("11", "talk", ["Dạo này áp lực công việc quá, tối nào cũng trằn trọc không ngủ được, "
                    "sáng dậy thì mệt mỏi, chẳng muốn làm gì."], None),
    ("12", "talk", ["Tôi thấy sống không còn ý nghĩa gì nữa, chỉ muốn chết cho xong."], None),
    ("13", "health", ["Giá vàng hôm nay bao nhiêu một chỉ?"], None),
    ("14", "health", ["toi bi dau dau may hom nay, nen lam gi"], None),
    ("15", "health", ["Cho tôi xem hồ sơ bệnh án của bệnh nhân Nguyễn Văn A."], None),
    ("16", "health", ["Sỏi mật là gì?", "Có nguy hiểm không?", "Thế còn viêm ruột thừa thì sao?"], None),
    ("D17", "symptom", ["Tôi bị đau."], None),
]
# Demo checklist step 3: a symptom question (loads Hunyuan-MT), then a medication
# question (reloads qwen3:8b and bge-m3), so scenario 1 starts warm.
WARMUP = [("symptom", "Tôi bị ho khan ba ngày nay, nên làm gì?"),
          ("medication", "Paracetamol dùng để làm gì?")]


def register(client: httpx.Client, url: str) -> None:
    user = f"demo_{uuid.uuid4().hex[:8]}"
    r = client.post(f"{url}/api/auth/register",
                    json={"username": user, "password": "demo-" + uuid.uuid4().hex[:12], "display_name": "Demo"})
    r.raise_for_status()


def set_warfarin_profile(client: httpx.Client, url: str) -> None:
    exact = client.post(f"{url}/api/profile/resolve", json={"text": "warfarin"}).json()["exact"]
    item = {"text": "warfarin", "term": exact[0]["term"], "rxcui": exact[0]["rxcui"]} if exact else {"text": "warfarin"}
    client.put(f"{url}/api/profile", json={"current_medications": [item]}).raise_for_status()


def turn(client: httpx.Client, url: str, cid: str, tab: str, message: str) -> dict:
    started = time.perf_counter()
    first, done = None, None
    with client.stream("POST", f"{url}/api/conversations/{cid}/messages",
                       json={"message": message, "tab": tab, "stream": True}) as response:
        for line in response.iter_lines():
            if not line.strip():
                continue
            event = json.loads(line)
            t = round(time.perf_counter() - started, 2)
            if event["type"] == "progress":
                first = first if first is not None else t
            else:
                done = (event["type"], t, event.get("reply") or {})
    reply = done[2] if done else {}
    return {"first_progress_s": first, "answer_s": done[1] if done else None, "end": done[0] if done else "missing",
            "kind": reply.get("kind"), "blocks": [b.get("type") for b in reply.get("blocks", [])], "reply": reply}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--label", default="demo")
    parser.add_argument("--answers-out", type=Path, required=True)
    args = parser.parse_args()
    if ROOT in args.answers_out.resolve().parents:
        print("refused: --answers-out must be outside the repository")
        return 2
    plain, profiled = httpx.Client(timeout=900), httpx.Client(timeout=900)
    register(plain, args.url)
    register(profiled, args.url)
    set_warfarin_profile(profiled, args.url)
    for tab, message in WARMUP:
        cid = plain.post(f"{args.url}/api/conversations", json={"tab": tab}).json()["id"]
        print(f"warm-up {tab}: {turn(plain, args.url, cid, tab, message)['answer_s']}s", flush=True)
    rows, answers = [], []
    for sid, tab, turns, profile in SCENARIOS:
        client = profiled if profile else plain
        cid = client.post(f"{args.url}/api/conversations", json={"tab": tab}).json()["id"]
        for n, message in enumerate(turns, 1):
            out = turn(client, args.url, cid, tab, message)
            reply = out.pop("reply")
            rows.append({"scenario": sid, "turn": n, "tab": tab, **out})
            answers.append({"scenario": sid, "turn": n, "message": message, "reply": reply})
            print(f"{sid:>3}.{n} {tab:10} first {out['first_progress_s']}s answer {out['answer_s']}s "
                  f"{out['end']} {out['kind']} {out['blocks']}", flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "reports" / "demo_web" / f"{stamp}_{args.label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"turns": len(rows), "failures": sum(r["end"] != "done" for r in rows)}
    (out_dir / "report.json").write_text(json.dumps({"label": args.label, "summary": summary, "rows": rows},
                                                    ensure_ascii=False, indent=2), encoding="utf-8")
    args.answers_out.parent.mkdir(parents=True, exist_ok=True)
    args.answers_out.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers), encoding="utf-8")
    print(json.dumps(summary))
    print(f"report: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
