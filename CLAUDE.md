# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Safety-first Vietnamese healthcare assistant prototype (research project). Multi-agent pipeline: a Commander LLM routes user messages to specialist agents (symptom extraction, medical RAG, medication, psychology support). Uses **synthetic data only** — never put real patient data in the repo. User-facing text is mostly Vietnamese; prompts live in `prompts/*.md`.

`PROGRESS.md` tracks stage status and verified results; it explicitly separates "designed" from "verified" — keep that distinction when reporting results (a retrieval metric is not proof of answer correctness).

## Commands (Windows / PowerShell, Python 3.12, venv at `.venv`)

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest                                   # all tests (pyproject sets pythonpath = [".", "src"])
.\.venv\Scripts\python.exe -m pytest tests/unit/test_commander.py      # one file
.\.venv\Scripts\python.exe -m pytest tests/unit/test_commander.py -k "name"  # one test
python -m compileall -q src frontend scripts                           # syntax check (no linter configured)
$env:PYTHONPATH = "src"; .\.venv\Scripts\python.exe -m ai_healthcare.web.server   # VẠN PHÚC web UI at http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py            # older Streamlit chat UI (technical details panel)
python scripts/smoke_conversation.py [--collection <name>]             # terminal multi-turn smoke test (/new, /quit)
```

Scripts run outside pytest generally need `$env:PYTHONPATH = "src"`.

External services needed by the app/smoke scripts (not by unit tests):
- **Ollama** at `127.0.0.1:11434` — chat model `qwen3:8b`, embeddings `bge-m3` (1024-dim).
- **Qdrant** via `docker compose up -d` (port 6333; uses an *external* volume `ai-healthcare-qdrant-data`).
- Medication SQLite store at `data/local/medication_sources/medication_store.sqlite3` (built once by `scripts/build_medication_store.py`; don't rebuild unless asked).

Qdrant integration tests are skipped unless `$env:RUN_QDRANT_INTEGRATION = "1"` (optional `QDRANT_URL`).

Runtime env overrides (see `RuntimeConfig.from_env` in `src/ai_healthcare/services/runtime.py`): `AI_HEALTHCARE_OLLAMA_URL`, `AI_HEALTHCARE_CHAT_MODEL`, `AI_HEALTHCARE_QDRANT_URL`, `AI_HEALTHCARE_QDRANT_COLLECTION`, `AI_HEALTHCARE_RAG_PROMPT_PATH`, `AI_HEALTHCARE_TOP_K`, `AI_HEALTHCARE_RAG_NUM_PREDICT`, `AI_HEALTHCARE_CLARIFIER` (on/off; prompt `prompts/clarifier_system_v2.md` since 2026-12-11), `AI_HEALTHCARE_SAFETY_CLASSIFIER` (on/off), `AI_HEALTHCARE_RED_FLAG_CLASSIFIER` (on/off), `AI_HEALTHCARE_MEDICATION_DB`, `AI_HEALTHCARE_RAG_QUERY_MODE` (original/english/both, default english), `AI_HEALTHCARE_RAG_SCORE_THRESHOLD` (default 0.62, `off` disables), `AI_HEALTHCARE_RAG_REQUIRE_QUOTES` (on/off, default on), `AI_HEALTHCARE_MEDICATION_REQUIRE_QUOTES` (on/off, default on), `AI_HEALTHCARE_RAG_EXPAND_CHUNKS` (chunks of the best document, default 8, 0 = off), `AI_HEALTHCARE_RAG_OTHER_HITS` (hits from other documents kept after expansion, default 0), `AI_HEALTHCARE_RAG_CONSISTENCY_MIN` (semantic-consistency threshold, default 0.6559, `off` disables), `AI_HEALTHCARE_SYMPTOM_LEXICON` (on/off, default on since 2026-12-09: lexicon v2 + answer frame + prompt v11), `AI_HEALTHCARE_RAG_TRANSLATOR` (Hunyuan-MT EN->VI, default on in symptom mode), `AI_HEALTHCARE_RAG_TEXT_FROM_QUOTES` (on/off, default on: claims show the translation of their verified English quotes), `AI_HEALTHCARE_RAG_LIST_QUOTES` (on/off, default on: a list lead joined to an item of the same list counts as verbatim), `AI_HEALTHCARE_RAG_RERANKER` (off/on/model path, default off: bge-reranker-v2-m3 on CPU chooses the best document), `AI_HEALTHCARE_RAG_RERANK_DOCS` (documents re-read by the reranker, default 5), `AI_HEALTHCARE_FOLLOWUP` (off/on/all, default all since 2026-12-13: qwen3 copies the subject each user message names, code carries the most recent one into a follow-up that names none), `AI_HEALTHCARE_RAG_SELECTION` (on/off, default on in symptom mode since 2026-12-15: lever E, qwen3 selects numbered evidence segments with prompt `medical_rag_system_v13.md`, Vietnamese from the offline cache), `AI_HEALTHCARE_RAG_METHOD_CHECK` (on/off, default on since 2026-12-15: one qwen3 call opens a yes/no answer with the "documents do not mention X" notice when the asked method is absent; off = pattern notice), `AI_HEALTHCARE_RAG_SUBJECT_REWRITE` (on/off, default on since 2026-12-19: display-only glossary "bác sĩ" for health care provider, and for a relative patient "bạn" → "mẹ bạn" in translated RAG claims, `orchestration/translated_subject.py`), `AI_HEALTHCARE_TRANSLATION_CACHE` (default `data/local/translation_cache/segments_hunyuan_v1.sqlite3`, built by `scripts/build_translation_cache.py`), `AI_HEALTHCARE_TRACE` (path or `off`; per-call Ollama trace, enabled by the web server).

## Architecture

Package: `src/ai_healthcare/`.

**Web UI** — `src/ai_healthcare/web/` (Starlette). `server.py` keeps conversations in memory only (never on disk) and runs every turn on one worker thread, because the medication SQLite connection is thread-bound. `presenter.py` turns a `TurnResult` into display blocks. `static/` is plain HTML/CSS/JS that inserts text with `textContent` only. Tabs set placeholders and examples; routing stays with the Commander, except the Thuốc tab (user decision 2026-12-11): each message carries its tab, and in that tab the Medication agent always takes part, first — with no medicine named, a complaint question becomes a deterministic OTC lookup (`agents/otc_lookup.py`, `services/otc_suggestions.py`, `data/otc_reference/`) followed by symptom + RAG information.

**Request flow** — `frontend/app.py` and the web UI only render; all logic is in `services/conversation_service.py::ConversationService.handle_turn(state, message) -> TurnResult`. The service is stateless: `ConversationState` (schemas/conversation.py) is passed in and returned, held by Streamlit `session_state`. Order of checks in `_handle`:
1. normalize text → social/greeting classification (`services/social.py`) → patient-record requests rejected
2. psychology agent `screen_message` runs **before** Commander for deterministic self-harm handling
3. resume multi-turn episodes based on `state.phase` (`awaiting_symptom_details`, `awaiting_routing_clarification`, `awaiting_medication_clarification`); medication spelling-suggestion confirmations ("đúng"/"không") are handled here
4. otherwise `Commander.plan()` produces a `CommanderPlan` (schemas/agent.py); on Commander failure/unsupported it falls back to the medication workflow if `MedicationAgent.is_medication_question` matches
5. symptom-only plans go through the sufficiency gate (`orchestration/sufficiency_gate.py`) and optional evidence-grounded clarifier before Medical RAG; `orchestration/response_assembler.py` builds the final answer

**Wiring** — `services/runtime.py::build_runtime` constructs everything (Ollama providers, Qdrant store, agents, registry, orchestrator) for both the Streamlit app and smoke scripts. It refuses to run if the Qdrant collection is missing or empty and never creates collections — preserve that behavior.

**Agents** — `agents/` implement `BaseAgent` (`name`, `execute`). Allowed agent names are the `AgentName` literal / `SUPPORTED_AGENTS` in `schemas/agent.py`; adding an agent requires updating that literal, `_AGENT_CONTEXT_ALLOWLIST` in `orchestration/orchestrator.py` (per-agent context allowlist), the registry wiring in `runtime.py`, and the Commander prompt. The orchestrator validates plans, derives dependency order, and dispatches via `AgentRegistry`.

**LLM output contracts** — agents ask the model for JSON matching Pydantic schemas (`schemas/`), and the schema JSON is appended to the system prompt at construction (e.g. Commander, MedicalRAG). Changing a schema changes the prompt the model sees. Commander has typed error classes (`CommanderInvalidJSONError`, `CommanderSchemaError`, `CommanderPolicyError`) that the conversation service branches on.

**Retrieval** — `retrieval/user_text_retriever.py` wraps `DenseRetriever` so searches use only the user's own words, never system clarification questions. Default collection: `medical_knowledge_bge_m3_niddk_nhlbi_medlineplus_selfcare_v3` (NIDDK/NHLBI + 982 MedlinePlus topics + 12 NIH and 6 CDC self-care pages + 55 CDC/NEI/NIDCD/FDA pages, user decision 2026-12-15 after blind v2; the previous `..._selfcare_v2`, `..._selfcare_v1`, `..._medlineplus_v1` and older collections are kept). Default RAG prompt `prompts/medical_rag_system_v5.md` (topic check, quote-then-translate). In symptom mode with segment selection (default) the generator picks segment numbers (`agents/segment_selection.py`), answers follow frame v2, and the web UI streams fixed progress labels (`web/progress.py`) before the checked answer. The RAG query is translated to English; chunks below cosine 0.62 are dropped; then `retrieval/document_expansion.py` gives the model up to 8 chunks of the single best document. Claims are dropped when their `source_quotes` are not verbatim in the cited evidence, when they contain a number absent from their quotes, when they weaken an emergency instruction, or when bge-m3 cosine to every cited evidence sentence is below 0.6559 (`agents/consistency.py`). Configuration adopted by user decision after depth blind v4 (PROGRESS section 16). `orchestration/language_guard.py` checks answer language matches the user's.

**Medication agent** — grounded in a local SQLite store (`services/medication_data_store.py`) built from RxNorm / OnSIDES / FDA labels / DDInter. Rules: fuzzy RxNorm matches are only *suggestions* that the user must confirm; OnSIDES is restricted to the AR section and single-ingredient products; a missing DDInter row is not evidence of no interaction.

**Ingestion / indexing** — `ingestion/` (normalizer, chunker, structured chunker, indexers) feeds Qdrant via `scripts/index_*.py`. Indexed collections are frozen for comparison with provenance sidecars in `data/manifests/index_builds/`; don't re-index or modify existing collections unless asked.

**Evaluation** — `evaluation/` + `scripts/evaluate_*.py`. CADEC v2 symptom-span benchmark (`evaluation/benchmarks/cadec_v2.py`, `scripts/evaluate_cadec_v2.py`) writes timestamped run directories under `reports/`. Commander and multidomain-retrieval evaluations live alongside.

## Notes

- `README.md` is the project overview (2026-12-13); the old Medication Agent Phase 3 package README is `docs/medication_phase3_upgrade.md`. `docs/DEMO.md` is the Vietnamese demo script and results summary; `docs/architecture/` holds the MVP scope and orchestrator contract, `docs/research/` the master process plans.
- Root-level `*.patch` files are integration packages delivered separately; check whether they're already applied before applying.
