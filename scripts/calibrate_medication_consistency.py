"""Calibration data for the medication consistency guard (contract medication_vi_blind_v5).

Runs the candidate Medication Agent with the consistency guard OFF on the dev
set and the spent blind sets v2-v4, and records every generated claim that
passes the other guards with its bge-m3 score, its quotes and the cited
evidence text, for labelling. Output goes to data/local (git-ignored): it
contains question and answer text and is never committed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("AI_HEALTHCARE_MEDICATION_RETURN", "on")

import ai_healthcare.agents.medication as M  # noqa: E402
from ai_healthcare.agents.consistency import SemanticConsistency  # noqa: E402
from ai_healthcare.agents.medication import MedicationAgent  # noqa: E402
from ai_healthcare.providers.ollama_embedding_provider import OllamaEmbeddingProvider  # noqa: E402
from ai_healthcare.providers.ollama_provider import OllamaProvider  # noqa: E402
from ai_healthcare.schemas.agent import AgentTask  # noqa: E402
from ai_healthcare.schemas.medication import MedicationGeneratedClaim  # noqa: E402
from ai_healthcare.services.medication_data_store import MedicationDataStore  # noqa: E402
from ai_healthcare.services.medication_label_sections import LabelSections  # noqa: E402
from ai_healthcare.services.runtime import RuntimeConfig  # noqa: E402

SETS = (
    "data/evaluation/medication_vi_dev_v1.jsonl",
    "data/evaluation/medication_vi_blind_test_v2.jsonl",
    "data/evaluation/medication_vi_blind_test_v3.jsonl",
    "data/evaluation/medication_vi_blind_test_v4.jsonl",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/local/medication_calibration/claims_v1.jsonl"))
    parser.add_argument("--sets", nargs="+", default=list(SETS), help="subset, e.g. the dev set only")
    args = parser.parse_args()
    cfg = RuntimeConfig.from_env()
    llm = OllamaProvider(base_url=cfg.ollama_url, model=cfg.chat_model, num_predict=cfg.rag_num_predict,
                         timeout=300.0)
    scorer = SemanticConsistency(OllamaEmbeddingProvider(base_url=cfg.ollama_url, model=cfg.embedding_model), 0.0)
    agent = MedicationAgent(provider=llm, data_store=MedicationDataStore(cfg.medication_db_path),
                            require_quotes=True, label_sections=LabelSections(cfg.medication_label_sections),
                            consistency=None, prompt_path=cfg.medication_prompt_path,
                            interaction_label_claims=True)
    generations: list[str] = []
    original = llm.generate_json

    def recording(*a, **k):
        raw = original(*a, **k)
        generations.append(raw)
        return raw

    llm.generate_json = recording
    args.out.parent.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    with args.out.open("w", encoding="utf-8") as sink:
        sink.write(json.dumps({"meta": {"commit": commit, "model": cfg.chat_model, "sets": args.sets,
                                        "prompt": str(cfg.medication_prompt_path)}}) + "\n")
        for path in args.sets:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                generations.clear()
                start = time.time()
                try:
                    out = agent.execute(AgentTask(task_id="task_1", agent="medication",
                                                  objective="answer a medication question"),
                                        {"user_message": item["question"]})
                except Exception as exc:  # recorded, never hidden
                    sink.write(json.dumps({"id": item["id"], "error": type(exc).__name__}) + "\n")
                    continue
                evmap = {e.evidence_id: e for e in out.retrieved_evidence}
                items = agent._question_items(item["question"], out.medication_mentions)
                record = {"id": item["id"], "set": path, "status": out.status,
                          "expected_status": item.get("expected_status"),
                          "seconds": round(time.time() - start, 1), "claims": []}
                for raw in generations:
                    try:
                        claims = json.loads(raw).get("claims") or []
                    except ValueError:
                        continue
                    for c in claims:
                        try:
                            claim = MedicationGeneratedClaim.model_validate(c)
                        except ValueError:
                            continue
                        if not set(claim.evidence_ids) <= set(evmap):
                            continue
                        passes = (M._medication_quotes_verified(claim, evmap)
                                  and not M._unsupported_advice(claim)
                                  and not M._unsupported_directive(claim)
                                  and not M._echoes_question(claim)
                                  and M._named_items_grounded(claim, evmap, items))
                        record["claims"].append({
                            "text": claim.text, "quotes": list(claim.source_quotes),
                            "evidence": {eid: json.dumps(evmap[eid].content, ensure_ascii=False)[:3000]
                                         for eid in claim.evidence_ids},
                            "passes_other_guards": passes,
                            "score": round(scorer.score(claim.text, list(claim.source_quotes)), 4),
                        })
                record["question"] = item["question"]
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                sink.flush()
                print(item["id"], out.status, record["seconds"], len(record["claims"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
