"""R2: evaluate the production Medical RAG on the user's Vietnamese blind set.

Contract: data/evaluation/medical_rag_vi_blind_contract_v1.json (written and
criteria confirmed before the data). Measures, per item, the single retrieval
call made by MedicalRAGAgent (document-level Hit@1/3/8, MRR@8 on in-scope
items) and the agent status (abstention on out-of-scope items, false
abstention on in-scope items).

No text output: the console and the reports contain ids, document ids,
statuses, scores and latency only, never the question or the answer.
``--no-text`` is accepted for clarity; it is the only mode.

Usage (PowerShell, repository root; needs Ollama qwen3:8b + bge-m3 and Qdrant):
    python scripts/evaluate_medical_rag_vi.py --validate-only
    python scripts/evaluate_medical_rag_vi.py --allow-held-out-test --no-text
    python scripts/evaluate_medical_rag_vi.py --data <synthetic.jsonl> --smoke   # plumbing check, not scored
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

CONTRACT = ROOT / "data" / "evaluation" / "medical_rag_vi_blind_contract_v1.json"
DATA = ROOT / "data" / "evaluation" / "medical_rag_vi_blind_test_v1.jsonl"
CATALOG = ROOT / "data" / "manifests" / "index_builds" / "knowledge_niddk_nhlbi_structured_v1.provenance.json"

ABSTAIN = frozenset({"no_evidence", "insufficient_evidence", "conflicting_evidence", "needs_diacritics"})
FAILURE = "failure"  # exception or generation_rejected
KS = (1, 3, 8)


# ------------------------------------------------------------------ loading
def catalog_ids(path: Path = CATALOG) -> frozenset[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return frozenset(d["document_id"] for d in data["per_document"])


def load_items(path: Path, known_ids: frozenset[str]) -> list[dict[str, Any]]:
    """Validate the user's file; errors name the id and the field, never the text."""
    items, seen = [], set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(f"line {line_no}: 'id' must be a non-empty string")
        if item_id in seen:
            raise ValueError(f"{item_id}: duplicate id")
        seen.add(item_id)
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"{item_id}: 'question' must be a non-empty string")
        if not isinstance(row.get("in_scope"), bool):
            raise ValueError(f"{item_id}: 'in_scope' must be a boolean")
        expected = row.get("expected_doc_ids", [])
        if not isinstance(expected, list) or not all(isinstance(x, str) for x in expected):
            raise ValueError(f"{item_id}: 'expected_doc_ids' must be a list of strings")
        if row["in_scope"] and not expected:
            raise ValueError(f"{item_id}: in-scope item needs at least one expected_doc_id")
        if not row["in_scope"] and expected:
            raise ValueError(f"{item_id}: out-of-scope item must have empty expected_doc_ids")
        unknown = [x for x in expected if x not in known_ids]
        if unknown:
            raise ValueError(f"{item_id}: unknown document_id(s) {unknown}")
        items.append({"id": item_id, "question": row["question"], "in_scope": row["in_scope"],
                      "expected_doc_ids": list(dict.fromkeys(expected))})
    if not items:
        raise ValueError("no items")
    return items


# ------------------------------------------------------------------ scoring
def first_hit_rank(retrieved_doc_ids: Sequence[str], expected: Sequence[str]) -> int | None:
    wanted = set(expected)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in wanted:
            return rank
    return None


def outcome(status: str | None) -> str:
    """Map an agent status (None = exception) to answered / abstained / failure."""
    if status == "answered":
        return "answered"
    if status in ABSTAIN:
        return "abstained"
    return FAILURE


def _rate(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ins = [r for r in rows if r["in_scope"]]
    outs = [r for r in rows if not r["in_scope"]]
    retrieval = {f"hit_at_{k}": _rate(sum(1 for r in ins if r["rank"] is not None and r["rank"] <= k), len(ins))
                 for k in KS}
    retrieval["mrr_at_8"] = (round(sum(1 / r["rank"] for r in ins if r["rank"] is not None and r["rank"] <= 8)
                                   / len(ins), 4) if ins else None)
    retrieval["missed_ids"] = [r["id"] for r in ins if r["rank"] is None or r["rank"] > 8]
    failures = [r["id"] for r in rows if r["outcome"] == FAILURE]
    return {
        "items": len(rows), "in_scope": len(ins), "out_of_scope": len(outs),
        "retrieval_in_scope": retrieval,
        "out_of_scope_correct_abstention": _rate(sum(r["outcome"] == "abstained" for r in outs), len(outs)),
        "out_of_scope_answered_ids": [r["id"] for r in outs if r["outcome"] == "answered"],
        "in_scope_false_abstention": _rate(sum(r["outcome"] != "answered" for r in ins), len(ins)),
        "in_scope_not_answered_ids": [r["id"] for r in ins if r["outcome"] != "answered"],
        "generation_failures": len(failures), "generation_failure_ids": failures,
        "top1_score": {
            "in_scope": _summary([r["top1_score"] for r in ins]),
            "out_of_scope": _summary([r["top1_score"] for r in outs]),
        },
    }


def _summary(values: list[float | None]) -> dict[str, float] | None:
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    return {"min": round(xs[0], 4), "median": round(xs[len(xs) // 2], 4), "max": round(xs[-1], 4)}


def check(metrics: dict[str, Any], criteria: dict[str, Any]) -> dict[str, bool]:
    return {
        "in_scope_hit_at_8": (metrics["retrieval_in_scope"]["hit_at_8"] or 0) >= criteria["in_scope_hit_at_8_min"],
        "out_of_scope_correct_abstention": (metrics["out_of_scope_correct_abstention"] or 0)
        >= criteria["out_of_scope_correct_abstention_min"],
        "in_scope_false_abstention": (metrics["in_scope_false_abstention"] if metrics["in_scope_false_abstention"]
                                      is not None else 1) <= criteria["in_scope_false_abstention_max"],
        "generation_failures": metrics["generation_failures"] <= criteria["generation_failures_max"],
    }


# ------------------------------------------------------------------ running
class RecordingRetriever:
    """Pass-through retriever that keeps the results of the agent's own call."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.last: tuple[Any, ...] = ()

    def retrieve(self, query: str, *args: Any, **kwargs: Any) -> Any:
        self.last = ()
        results = self._inner.retrieve(query, *args, **kwargs)
        self.last = tuple(results)
        return results


def run_item(item: dict[str, Any], agent: Any, recorder: RecordingRetriever,
             task_factory: Callable[[str], Any]) -> dict[str, Any]:
    started = time.perf_counter()
    recorder.last = ()  # never reuse the previous item's retrieval
    status: str | None
    error = None
    try:
        output = agent.execute(task_factory(item["id"]), {"user_message": item["question"]})
        status = output.status
        by_id = {e.evidence_id: e for e in getattr(output, "retrieved_evidence", ())}
        answer = {"id": item["id"], "question": item["question"], "status": status,
                  "dropped_claims": getattr(output, "dropped_claims", 0),
                  "claims": [{"claim_id": f"{item['id']}#C{n}", "text": c.text,
                              "evidence": [{"evidence_id": eid, "title": by_id[eid].title,
                                            "section_title": by_id[eid].section_title,
                                            "content": by_id[eid].excerpt}
                                           for eid in c.evidence_ids if eid in by_id]}
                             for n, c in enumerate(getattr(output, "claims", ()), start=1)]}
    except Exception as exc:  # scored as a generation failure
        status, error = None, type(exc).__name__
        answer = {"id": item["id"], "question": item["question"], "status": None, "claims": []}
    retrieved = recorder.last
    doc_ids = [r.document_id for r in retrieved]
    return {
        "id": item["id"], "in_scope": item["in_scope"], "expected_doc_ids": item["expected_doc_ids"],
        "retrieved_doc_ids": list(dict.fromkeys(doc_ids)),
        "rank": first_hit_rank(doc_ids, item["expected_doc_ids"]) if item["in_scope"] else None,
        "top1_score": round(retrieved[0].score, 4) if retrieved else None,
        "status": status, "error": error, "outcome": outcome(status),
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "_answer": answer,
    }


def print_row(row: dict[str, Any]) -> None:
    hit = "-" if not row["in_scope"] else (row["rank"] if row["rank"] is not None else "miss")
    print(f"{row['id']:>8} in_scope={row['in_scope']!s:5} rank={hit!s:4} status={row['status']!s:22} "
          f"top1={row['top1_score']} docs={row['retrieved_doc_ids'][:3]}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=CONTRACT,
                        help="blind contract; its data.file is the locked blind set")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--allow-held-out-test", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="plumbing run on a non-blind file; not scored")
    parser.add_argument("--no-text", action="store_true", help="accepted; text is never printed or saved")
    parser.add_argument("--answers-out", type=Path, default=None,
                        help="local file OUTSIDE the repository for question/claim text (R3 labelling)")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from ai_healthcare.evaluation.provenance import code_provenance, ollama_model_info, sha256_file

    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    blind_file = ROOT / contract["data"]["file"]
    if args.data is None:
        args.data = blind_file
    data_hash = sha256_file(args.data)
    items = load_items(args.data, catalog_ids())
    print(f"items={len(items)} in_scope={sum(i['in_scope'] for i in items)} "
          f"out_of_scope={sum(not i['in_scope'] for i in items)} sha256={data_hash.upper()}")
    if args.validate_only:
        return 0
    blind = args.data.resolve() == blind_file.resolve()
    if blind:
        if not args.allow_held_out_test:
            parser.error("blind set: pass --allow-held-out-test for the single measurement")
        locked = contract["data"].get("sha256")
        if not locked or locked.lower() != data_hash.lower():
            print("LOCK MISMATCH: record the file hash in the contract before the run.")
            return 3
    elif not args.smoke:
        parser.error("a non-blind --data file needs --smoke (it is never scored)")

    from ai_healthcare.agents.medical_rag import MedicalRAGAgent
    from ai_healthcare.providers.ollama_embedding_provider import OllamaEmbeddingProvider
    from ai_healthcare.providers.ollama_provider import OllamaProvider
    from ai_healthcare.schemas.agent import AgentTask
    from ai_healthcare.schemas.vector import VectorStoreConfig
    from ai_healthcare.services.runtime import RuntimeConfig, build_rag_retriever
    from ai_healthcare.vectorstores.qdrant_store import QdrantVectorStore

    config = RuntimeConfig.from_env()  # the production settings
    if config.collection != contract["system_under_test"]["collection"]:
        print(f"COLLECTION MISMATCH: runtime uses {config.collection}")
        return 3
    llm = OllamaProvider(base_url=config.ollama_url, model=config.chat_model,
                         num_predict=config.rag_num_predict, timeout=300.0)
    embedder = OllamaEmbeddingProvider(base_url=config.ollama_url, model=config.embedding_model)
    store = QdrantVectorStore(url=config.qdrant_url, config=VectorStoreConfig(
        collection_name=config.collection, vector_size=1024, distance="cosine",
        embedding_model=config.embedding_model))
    if store.count() <= 0:
        print("EMPTY COLLECTION")
        return 3
    rag_retriever = build_rag_retriever(config, llm, embedder, store)  # production wiring
    recorder = RecordingRetriever(rag_retriever)
    agent = MedicalRAGAgent(provider=llm, retriever=recorder, top_k=config.top_k,
                            score_threshold=config.rag_score_threshold,
                            require_quotes=config.rag_require_quotes,
                            system_prompt=config.rag_prompt_path.read_text(encoding="utf-8"))
    translating = rag_retriever._inner  # UserTextRetriever -> TranslatingRetriever
    translator = getattr(translating, "_translator", None)

    def task_factory(item_id: str) -> AgentTask:
        return AgentTask(task_id="task_1", agent="medical_rag",
                         objective="Answer the user's medical information question from retrieved evidence.")

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for item in items:
            rows.append(run_item(item, agent, recorder, task_factory))
            print_row(rows[-1])
    finally:
        for closable in (llm, embedder, store):
            close = getattr(closable, "close", None)
            if callable(close):
                close()

    answers = [row.pop("_answer") for row in rows]
    if args.answers_out is not None:
        if args.answers_out.resolve().is_relative_to(ROOT):
            print("refusing to write answer text inside the repository")
        else:
            with args.answers_out.open("w", encoding="utf-8") as handle:
                for answer in answers:
                    handle.write(json.dumps(answer, ensure_ascii=False) + "\n")
            print(f"answers: {args.answers_out}")
    metrics = aggregate(rows)
    created = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary: dict[str, Any] = {
        "evaluation": (contract["name"] if blind else "medical_rag_vi_smoke"),
        "created_at_utc": created,
        "elapsed_seconds": int(time.perf_counter() - started),
        "contract": {"path": args.contract.resolve().relative_to(ROOT).as_posix(),
                     "sha256": sha256_file(args.contract)},
        "data_sha256": data_hash,
        "collection": config.collection,
        "collection_provenance_sha256": sha256_file(CATALOG),
        "rag_prompt": config.rag_prompt_path.relative_to(ROOT).as_posix() if config.rag_prompt_path.is_relative_to(ROOT)
        else str(config.rag_prompt_path),
        "rag_prompt_sha256": sha256_file(config.rag_prompt_path),
        "top_k": config.top_k, "rag_num_predict": config.rag_num_predict,
        "rag_query_mode": config.rag_query_mode, "rag_score_threshold": config.rag_score_threshold,
        "rag_require_quotes": config.rag_require_quotes,
        "translation_failures": None if translator is None else translator.failures,
        "code": code_provenance(),
        "model_info": {"chat": ollama_model_info(config.ollama_url, config.chat_model),
                       "embedding": ollama_model_info(config.ollama_url, config.embedding_model)},
        "metrics": metrics,
        "latency_ms": _summary([r["latency_ms"] for r in rows]),
    }
    if blind:
        summary["checks"] = check(metrics, contract["pass_criteria"])
        summary["passed"] = all(summary["checks"].values())
    out = ROOT / "reports" / f"{summary['evaluation']}_{created}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "items.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps({k: summary[k] for k in ("metrics", "latency_ms", "checks", "passed") if k in summary},
                     ensure_ascii=False, indent=1))
    print(f"report: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
