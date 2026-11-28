"""Evaluate SymptomAgent on the user's Vietnamese entity/relation set (S5).

Contract: data/evaluation/symptom_vi_user_test_contract_v2.json (written
before the agent run). Gold SYMPTOM entities are matched to agent mentions in
three tiers: folded string equality, then a qwen3:8b pair judge over the top-3
bge-m3 candidates. Polarity and attribute relations (body site, severity,
time) are scored on matched pairs.

Usage (PowerShell, repository root; needs Ollama with qwen3:8b and bge-m3):
    python scripts/evaluate_symptom_vi_user_test.py --validate-only
    python scripts/evaluate_symptom_vi_user_test.py
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

CONTRACT = ROOT / "data" / "evaluation" / "symptom_vi_user_test_contract_v2.json"
DATA = ROOT / "data" / "evaluation" / "symptom_vi_user_test_v1.jsonl"
JUDGE_PROMPT = ROOT / "prompts" / "symptom_match_judge_v1.md"
JUDGE_SCHEMA = {"type": "object", "properties": {"same_entity": {"type": "boolean"}},
                "required": ["same_entity"], "additionalProperties": False}
ATTRIBUTE_FIELDS = {
    "location": ("body_site_text",), "severity": ("severity_text",),
    "duration": ("duration_text", "onset_text"), "time": ("onset_text", "duration_text"),
    "onset": ("onset_text", "duration_text"), "trigger": ("onset_text", "duration_text"),
}
TOP_K = 3

Judge = Callable[[str, str], bool]
Similarity = Callable[[str, list[str]], list[float]]


def fold(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


_NEGATION = re.compile(r"^(khong phai la|khong phai|khong he|khong con|khong bi|khong co|chua bi|chua|khong|ko|k) ")


def unnegate(text: str) -> str:
    """Folded text without a leading negation (polarity is scored separately)."""
    folded = fold(text)
    return _NEGATION.sub("", folded, count=1) or folded


def load_items(path: Path) -> list[dict[str, Any]]:
    items = []
    seen = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("id"), str) or row["id"] in seen:
            raise ValueError(f"line {line_no}: missing or duplicate id")
        seen.add(row["id"])
        if not isinstance(row.get("text"), str) or not isinstance(row.get("entities"), list):
            raise ValueError(f"{row['id']}: needs 'text' and 'entities'")
        for entity in row["entities"]:
            if not entity.get("type") or not entity.get("text"):
                raise ValueError(f"{row['id']}: every entity needs 'type' and 'text'")
        items.append(row)
    return items


def match_item(gold: list[dict[str, Any]], mentions: list[dict[str, Any]],
               judge: Judge, similarity: Similarity) -> tuple[dict[int, int], list[dict[str, Any]]]:
    """Return {gold index: mention index} and the judged pairs."""
    pairs: dict[int, int] = {}
    used: set[int] = set()
    judged: list[dict[str, Any]] = []
    for gi, g in enumerate(gold):  # tier 1
        target = fold(g["text"])
        for mi, m in enumerate(mentions):
            labels = (fold(m["name"]), unnegate(m.get("name_vi") or ""), unnegate(m["reported_text"]))
            if mi not in used and target in labels:
                pairs[gi] = mi
                used.add(mi)
                break
    for gi, g in enumerate(gold):  # tier 2
        free = [mi for mi in range(len(mentions)) if mi not in used]
        if gi in pairs or not free:
            continue
        scores = similarity(g["text"], [mentions[mi]["name"] for mi in free])
        ranked = [mi for _, mi in sorted(zip(scores, free), key=lambda x: -x[0])][:TOP_K]
        for mi in ranked:
            m = mentions[mi]
            phrases = list(dict.fromkeys(p for p in (m.get("name_vi"), m["name"], m["reported_text"]) if p))
            verdict = any(judge(g["text"], phrase) for phrase in phrases)
            judged.append({"gold": g["text"], "name": m["name"], "reported_text": m["reported_text"],
                           "same_entity": verdict})
            if verdict:
                pairs[gi] = mi
                used.add(mi)
                break
    return pairs, judged


def attribute_hits(g: dict[str, Any], m: dict[str, Any]) -> list[dict[str, Any]]:
    hits = []
    for key, fields in ATTRIBUTE_FIELDS.items():
        if key not in g:
            continue
        value = fold(str(g[key]))
        strict = any(m.get(f) and (value in fold(m[f]) or fold(m[f]) in value) for f in fields)
        lenient = strict or value in fold(m["reported_text"])
        hits.append({"attribute": key, "strict": strict, "lenient": lenient})
    return hits


def polarity_scored(g: dict[str, Any]) -> bool:
    return "current_status" not in g and "confidence" not in g


def score_item(item: dict[str, Any], mentions: list[dict[str, Any]],
               judge: Judge, similarity: Similarity) -> dict[str, Any]:
    gold = [e for e in item["entities"] if e["type"] == "SYMPTOM"]
    other = [e for e in item["entities"] if e["type"] != "SYMPTOM"]
    pairs, judged = match_item(gold, mentions, judge, similarity)
    polarity_total = polarity_ok = negated_total = negated_found = 0
    attributes: list[dict[str, Any]] = []
    missed = []
    for gi, g in enumerate(gold):
        if g.get("negation"):
            negated_total += 1
        if gi not in pairs:
            missed.append(g["text"])
            continue
        m = mentions[pairs[gi]]
        if g.get("negation") and m["polarity"] == "absent":
            negated_found += 1
        if polarity_scored(g):
            polarity_total += 1
            polarity_ok += bool(g.get("negation")) == (m["polarity"] == "absent")
        attributes.extend(attribute_hits(g, m))
    unmatched = [m for mi, m in enumerate(mentions) if mi not in pairs.values()]
    out_of_scope = []
    if other and unmatched:
        o_pairs, o_judged = match_item(other, unmatched, judge, similarity)
        judged.extend(o_judged)
        out_of_scope = [f"{other[oi]['type']}:{other[oi]['text']}" for oi in o_pairs]
    return {
        "gold": len(gold), "predicted": len(mentions), "matched": len(pairs),
        "polarity_total": polarity_total, "polarity_correct": polarity_ok,
        "negated_total": negated_total, "negated_found": negated_found,
        "name_vi_missing": sum(not m.get("name_vi") for m in mentions),
        "attributes": attributes, "missed_gold": missed,
        "unmatched_predictions": [m["name"] for mi, m in enumerate(mentions) if mi not in pairs.values()],
        "out_of_scope_extractions": out_of_scope,
        "present_predictions": sum(m["polarity"] != "absent" for m in mentions),
        "relations": len(item.get("relations", [])), "judged_pairs": judged,
    }


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = lambda key: sum(r[key] for r in rows)  # noqa: E731
    attributes = [a for r in rows for a in r["attributes"]]
    return {
        "items": len(rows),
        "output_validity": _ratio(sum(r["ok"] for r in rows), len(rows)),
        "gold_symptoms": total("gold"), "predicted": total("predicted"), "matched": total("matched"),
        "entity_recall": _ratio(total("matched"), total("gold")),
        "entity_precision": _ratio(total("matched"), total("predicted")),
        "polarity_accuracy": _ratio(total("polarity_correct"), total("polarity_total")),
        "polarity_scored_pairs": total("polarity_total"),
        "negated_recall": _ratio(total("negated_found"), total("negated_total")),
        "negated_found": f"{total('negated_found')}/{total('negated_total')}",
        "mentions_without_name_vi": total("name_vi_missing"),
        "attribute_relations": len(attributes),
        "attribute_recall_strict": _ratio(sum(a["strict"] for a in attributes), len(attributes)),
        "attribute_recall_lenient": _ratio(sum(a["lenient"] for a in attributes), len(attributes)),
        "attribute_recall_by_type": {
            key: _ratio(sum(a["lenient"] for a in attributes if a["attribute"] == key),
                        sum(a["attribute"] == key for a in attributes))
            for key in sorted({a["attribute"] for a in attributes})},
        "out_of_scope_extractions": sum(len(r["out_of_scope_extractions"]) for r in rows),
        "no_symptom_false_extraction_items": sum(1 for r in rows if r["gold"] == 0 and r["present_predictions"]),
        "failed_items": [r["id"] for r in rows if not r["ok"]],
    }


def build_matchers(provider: Any, embedder: Any) -> tuple[Judge, Similarity, dict[tuple[str, str], bool]]:
    """qwen3:8b pair judge (cached) and bge-m3 cosine ranking."""
    judge_prompt = JUDGE_PROMPT.read_text(encoding="utf-8")
    cache: dict[tuple[str, str], bool] = {}

    def judge(a: str, b: str) -> bool:
        if (a, b) not in cache:
            raw = provider.generate_json(judge_prompt, json.dumps({"phrase_a": a, "phrase_b": b},
                                                                  ensure_ascii=False), JUDGE_SCHEMA)
            cache[(a, b)] = bool(json.loads(raw)["same_entity"])
        return cache[(a, b)]

    def similarity(text: str, candidates: list[str]) -> list[float]:
        vectors = embedder.embed_many([text, *candidates])
        q = vectors[0]
        qn = math.sqrt(sum(x * x for x in q))
        return [sum(a * b for a, b in zip(q, v)) / (qn * math.sqrt(sum(x * x for x in v))) for v in vectors[1:]]

    return judge, similarity, cache


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--label", default="", help="Report name suffix, e.g. s6_dev.")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from ai_healthcare.evaluation.provenance import code_provenance, ollama_model_info, sha256_file

    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    file_hash = sha256_file(DATA)
    items = load_items(DATA)
    print(f"items={len(items)} gold_symptoms="
          f"{sum(e['type'] == 'SYMPTOM' for i in items for e in i['entities'])} sha256={file_hash.upper()}")
    if args.validate_only:
        return 0
    if contract["data_sha256"].lower() != file_hash.lower():
        print("LOCK MISMATCH: data differs from the hash in the contract; measurement refused.")
        return 3

    from ai_healthcare.agents.symptom import DEFAULT_SYMPTOM_PROMPT_PATH, SymptomAgent
    from ai_healthcare.providers.ollama_embedding_provider import OllamaEmbeddingProvider
    from ai_healthcare.providers.ollama_provider import OllamaProvider
    from ai_healthcare.schemas.agent import AgentTask

    provider = OllamaProvider(base_url=args.ollama_url, model=args.model)
    embedder = OllamaEmbeddingProvider(base_url=args.ollama_url, model="bge-m3")
    agent = SymptomAgent(provider=provider)  # production defaults
    task = AgentTask(task_id="task_1", agent="symptom", objective="Extract the symptoms stated by the user.")
    judge, similarity, cache = build_matchers(provider, embedder)

    third_party = set(contract["scope"]["third_party_ids"])
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for item in items:
            t0 = time.perf_counter()
            try:
                output = agent.execute(task, {"request_id": item["id"], "user_message": item["text"]})
                mentions = [m.model_dump() for m in output.symptoms]
                base = {"ok": True, "extraction_status": output.status,
                        "rejected_mentions": output.rejected_mention_count}
            except Exception as exc:  # recorded, never hidden
                mentions = []
                base = {"ok": False, "error_kind": type(exc).__name__}
            latency = int((time.perf_counter() - t0) * 1000)
            row = {"id": item["id"], "third_party": item["id"] in third_party, **base,
                   "latency_ms": latency, "mentions": mentions}
            row.update(score_item(item, mentions, judge, similarity))
            rows.append(row)
            print(f"{row['id']:>7} gold={row['gold']} pred={row['predicted']} matched={row['matched']} "
                  f"polarity={row['polarity_correct']}/{row['polarity_total']} "
                  f"{'ok' if row['ok'] else 'ERROR ' + row['error_kind']}", flush=True)
    finally:
        provider.close()
        embedder.close()

    first_person = aggregate([r for r in rows if not r["third_party"]])
    criteria = contract["pass_criteria"]
    checks = {
        "output_validity": (first_person["output_validity"] or 0) >= criteria["output_validity_min"],
        "entity_recall": (first_person["entity_recall"] or 0) >= criteria["entity_recall_min"],
        "entity_precision": (first_person["entity_precision"] or 0) >= criteria["entity_precision_min"],
        "polarity_accuracy": (first_person["polarity_accuracy"] or 0) >= criteria["polarity_accuracy_min"],
        "attribute_recall_lenient": (first_person["attribute_recall_lenient"] or 0)
        >= criteria["attribute_recall_lenient_min"],
        "no_symptom_false_extraction": first_person["no_symptom_false_extraction_items"]
        <= criteria["no_symptom_false_extraction_max_items"],
    }
    summary = {
        "evaluation": "symptom_vi_user_test_v2",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "elapsed_seconds": int(time.perf_counter() - started),
        "contract": {"path": CONTRACT.relative_to(ROOT).as_posix(), "sha256": sha256_file(CONTRACT)},
        "data_sha256": file_hash,
        "prompt_sha256": sha256_file(DEFAULT_SYMPTOM_PROMPT_PATH),
        "judge_prompt_sha256": sha256_file(JUDGE_PROMPT),
        "code": code_provenance(),
        "model_info": ollama_model_info(args.ollama_url, args.model),
        "first_person": first_person,
        "third_party": aggregate([r for r in rows if r["third_party"]]),
        "all_items": aggregate(rows),
        "relations_out_of_scope": sum(r["relations"] for r in rows),
        "judge_calls": len(cache),
        "pass_criteria": criteria,
        "checks": checks,
        "passed": all(checks.values()),
    }
    suffix = f"_{args.label}" if args.label else ""
    out = ROOT / "reports" / f"symptom_vi_user_test{suffix}_{summary['created_at_utc']}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "items.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({k: summary[k] for k in ("first_person", "third_party", "relations_out_of_scope",
                                              "checks", "passed")}, ensure_ascii=False, indent=1))
    print(f"report: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
