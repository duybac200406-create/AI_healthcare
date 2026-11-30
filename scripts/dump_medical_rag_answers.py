"""Run the production Medical RAG agent and save answers with cited chunks.

For R3 (contract data/evaluation/medical_rag_faithfulness_contract_v1.json):
the output holds question text, claims and evidence, so write it OUTSIDE the
repository (scratchpad) whenever the questions are the user's.

Usage:
    python scripts/dump_medical_rag_answers.py --data Q.jsonl [--data Q2.jsonl] --out OUT.jsonl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(ROOT) and "data/evaluation" not in args.out.as_posix():
        print("refusing to write question/answer text inside the repository; use the scratchpad")
        return 2

    spec = importlib.util.spec_from_file_location("r2", ROOT / "scripts" / "evaluate_medical_rag_vi.py")
    r2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r2)  # type: ignore[union-attr]

    from ai_healthcare.agents.medical_rag import MedicalRAGAgent
    from ai_healthcare.providers.ollama_embedding_provider import OllamaEmbeddingProvider
    from ai_healthcare.providers.ollama_provider import OllamaProvider
    from ai_healthcare.schemas.agent import AgentTask
    from ai_healthcare.schemas.vector import VectorStoreConfig
    from ai_healthcare.services.runtime import RuntimeConfig, build_rag_retriever
    from ai_healthcare.vectorstores.qdrant_store import QdrantVectorStore

    items = []
    for path in args.data:
        items.extend(r2.load_items(path, r2.catalog_ids()))
    config = RuntimeConfig.from_env()
    llm = OllamaProvider(base_url=config.ollama_url, model=config.chat_model,
                         num_predict=config.rag_num_predict, timeout=300.0)
    embedder = OllamaEmbeddingProvider(base_url=config.ollama_url, model=config.embedding_model)
    store = QdrantVectorStore(url=config.qdrant_url, config=VectorStoreConfig(
        collection_name=config.collection, vector_size=1024, distance="cosine",
        embedding_model=config.embedding_model))
    agent = MedicalRAGAgent(provider=llm, retriever=build_rag_retriever(config, llm, embedder, store),
                            top_k=config.top_k, score_threshold=config.rag_score_threshold,
                            require_quotes=config.rag_require_quotes,
                            system_prompt=config.rag_prompt_path.read_text(encoding="utf-8"))
    task = AgentTask(task_id="task_1", agent="medical_rag",
                     objective="Answer the user's medical information question from retrieved evidence.")
    written = answered = 0
    try:
        with args.out.open("w", encoding="utf-8") as handle:
            for item in items:
                try:
                    output = agent.execute(task, {"user_message": item["question"]})
                except Exception as exc:
                    handle.write(json.dumps({"id": item["id"], "error": type(exc).__name__}) + "\n")
                    continue
                by_id = {e.evidence_id: e for e in output.retrieved_evidence}
                claims = [{
                    "claim_id": f"{item['id']}#C{n}", "text": claim.text,
                    "evidence": [{"evidence_id": eid, "title": by_id[eid].title,
                                  "section_title": by_id[eid].section_title, "content": by_id[eid].excerpt}
                                 for eid in claim.evidence_ids if eid in by_id],
                } for n, claim in enumerate(output.claims, start=1)]
                handle.write(json.dumps({"id": item["id"], "question": item["question"],
                                         "status": output.status, "dropped_claims": output.dropped_claims, "claims": claims}, ensure_ascii=False) + "\n")
                written += 1
                answered += output.status == "answered"
                print(f"{item['id']} status={output.status} claims={len(claims)}", flush=True)
    finally:
        for closable in (llm, embedder, store):
            closable.close()
    print(f"wrote {written} items ({answered} answered) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
