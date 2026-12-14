"""Probe (2026-12-15, dev only): can code choose the "Trả lời ngắn gọn" sentence
better than the generator?

For every dev item (medical_rag_vi_dev_v2 + symptom_otc_dev_v1) the production
Medical RAG runs once (segment selection, prompt v13); the numbered segments
it saw and its own direct answer are captured. Two code pickers rank the same
segments against the user's question:
* bge-m3 cosine (the embedder already loaded for the consistency check);
* bge-reranker-v2-m3 cross-encoder on CPU (data/local/models, off in the app).

Writes, outside the repository, a blinded judge file: per item the question,
the top candidates of both rankers (to estimate the ceiling: does the
retrieved evidence contain an answering sentence at all?) and the three picks
under shuffled labels, plus the key. Nothing is changed in the app.

    python scripts/probe_direct_answer.py --out <scratch>/probe_da
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

TOP = 6  # candidates per ranker shown to the judge


def candidates(segments: list[dict]) -> list[dict]:
    """Answer candidates: sentences, and a list lead together with its items."""
    out, i = [], 0
    while i < len(segments):
        seg = segments[i]
        text = seg["text"]
        if seg["bullet"]:
            i += 1
            continue
        if text.rstrip().endswith("?") or text.lower().startswith("also called"):
            i += 1
            continue
        if seg["lead"]:
            items = []
            j = i + 1
            while j < len(segments) and segments[j]["bullet"]:
                items.append(segments[j]["text"])
                j += 1
            if items:
                out.append({"numbers": [s["number"] for s in segments[i:j]], "text": " ".join([text, *items])})
            i = j
            continue
        if len(text) >= 25:
            out.append({"numbers": [seg["number"]], "text": text})
        i += 1
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if ROOT in args.out.resolve().parents:
        print("refused: --out must be outside the repository")
        return 2

    import numpy as np

    from evaluate_rag_stages import load_items
    from ai_healthcare.agents.segment_selection import FRAME_V2_KEYS, SelectionGeneration, assemble
    from ai_healthcare.retrieval.reranker import CrossEncoderReranker
    from ai_healthcare.schemas.agent import AgentTask
    from ai_healthcare.services.runtime import DEFAULT_RERANKER_PATH, RuntimeConfig, build_runtime

    runtime = build_runtime(RuntimeConfig.from_env())
    rag = runtime.service._rag_agent
    embedder = rag._consistency._embedder
    reranker = CrossEncoderReranker(DEFAULT_RERANKER_PATH)
    seen: dict = {}

    import ai_healthcare.agents.medical_rag as mr

    real_number = mr.number_segments

    def spy(evidence):
        numbered = real_number(evidence)
        seen["numbered"] = numbered
        return numbered

    mr.number_segments = spy
    generate = rag._provider.generate_json

    def capture(*a, **kw):
        raw = generate(*a, **kw)
        seen["raw"] = raw
        return raw

    rag._provider.generate_json = capture
    task = AgentTask(task_id="task_1", agent="medical_rag",
                     objective="Provide general medical information using retrieved evidence.")
    items = load_items()[: args.limit or None]
    rng = random.Random(20261215)
    judge_rows, key_rows, timing = [], [], {"bge": [], "rerank": []}
    try:
        for n, item in enumerate(items, 1):
            seen.clear()
            try:
                rag.execute(task, {"request_id": item["id"], "user_message": item["question"]})
            except Exception as exc:  # noqa: BLE001
                print(f"[{n}] {item['id']} failed {type(exc).__name__}")
                continue
            numbered = seen.get("numbered")
            if numbered is None or not seen.get("raw"):
                print(f"[{n}] {item['id']} no generation (abstained before selection)")
                continue
            segs = [{"number": s.number, "text": s.text, "bullet": s.bullet, "lead": s.lead}
                    for s in numbered.segments.values()]
            cands = candidates(segs)
            if not cands:
                continue
            model_pick = None
            try:
                gen = SelectionGeneration.model_validate_json(seen["raw"])
                claims = assemble(gen, numbered) if gen.status == "answered" else []
                direct = [c for c in claims if c.section == FRAME_V2_KEYS[0]]
                if direct:
                    model_pick = " ".join(s.text for s in direct[0].segments)
            except Exception:  # noqa: BLE001
                pass
            q = item["question"]
            t0 = time.perf_counter()
            vecs = np.array(embedder.embed_many([q, *[c["text"] for c in cands]]), dtype=float)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            cos = vecs[1:] @ vecs[0]
            timing["bge"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            rr = np.array(reranker.score(q, [c["text"] for c in cands]))
            timing["rerank"].append(time.perf_counter() - t0)
            top_b = list(np.argsort(-cos)[:TOP])
            top_r = list(np.argsort(-rr)[:TOP])
            pool = list(dict.fromkeys(top_b + top_r))
            rng.shuffle(pool)
            picks = {"model": model_pick or "(không có câu trả lời ngắn)",
                     "bge": cands[top_b[0]]["text"], "rerank": cands[top_r[0]]["text"]}
            labels = ["X", "Y", "Z"]
            rng.shuffle(labels)
            mapping = dict(zip(labels, ["model", "bge", "rerank"]))
            judge_rows.append({"id": item["id"], "question": q,
                               "candidates": [{"c": f"c{i + 1}", "text": cands[k]["text"]} for i, k in enumerate(pool)],
                               "picks": {lab: picks[mapping[lab]] for lab in sorted(mapping)}})
            key_rows.append({"id": item["id"], "map": mapping, "n_candidates": len(cands)})
            print(f"[{n}/{len(items)}] {item['id']} cands={len(cands)} bge {timing['bge'][-1]:.2f}s "
                  f"rerank {timing['rerank'][-1]:.2f}s", flush=True)
    finally:
        runtime.close()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "judge_input.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in judge_rows), encoding="utf-8")
    (args.out / "key.json").write_text(json.dumps(key_rows, indent=1), encoding="utf-8")
    med = {k: round(float(np.median(v)), 3) if v else None for k, v in timing.items()}
    (args.out / "timing.json").write_text(json.dumps({"items": len(judge_rows), "median_s": med}), encoding="utf-8")
    print(json.dumps({"items": len(judge_rows), "median_s": med}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
