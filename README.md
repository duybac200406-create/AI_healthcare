# VẠN PHÚC — Vietnamese healthcare assistant (research prototype)

VẠN PHÚC (formerly DUY BẮC) is a safety-first Vietnamese healthcare assistant. A Commander LLM routes each message to specialist agents. Answers are grounded in public sources: MedlinePlus, NIDDK, NHLBI, NIH and CDC self-care pages, FDA labels, RxNorm, OnSIDES, DDInter, WHO and NIMH.

The system does **not** diagnose, prescribe or replace a clinician. It runs entirely on a local machine and uses **synthetic data only**; there is no real patient data in this repository.

- Demo script, setup and measured results, in Vietnamese: [docs/DEMO.md](docs/DEMO.md)
- Stage history and every verified or failed evaluation: [PROGRESS.md](PROGRESS.md)
- Engineering rules: [ANTI-PATTERNS.md](ANTI-PATTERNS.md)
- Code map, commands and runtime switches: [CLAUDE.md](CLAUDE.md)

## What it does

| Web tab | Behaviour |
|---|---|
| Hỏi đáp sức khỏe | Medical questions answered from one best document, with quotes that must be verbatim in the source; honest refusal when the sources do not cover the question |
| Triệu chứng | Deterministic red-flag screen (115 / see a doctor within 24 h), evidence-grounded clarifying question, then a 4-part answer frame |
| Thuốc | Medicine information, side effects and interactions from a local SQLite store; misspelt names are only *suggested* and must be confirmed; complaint questions with no medicine named get an OTC lookup |
| Tâm sự | Deterministic self-harm screen before any LLM, then support from a vetted card library (WHO, NIMH…) |

The web UI shows the assistant as a doctor character whose pose follows the selected tab; the emergency 115 block is never animated.

A simulated medical profile (allergies, current medicines, pregnancy…) can only **add** deterministic warnings; it never changes an answer. Follow-up questions that leave their topic out ("Có nguy hiểm không?") are resolved to the topic of an earlier message.

## Architecture

```
message → normalize → social / record-request checks
        → psychology safety screen (deterministic, before any LLM)
        → red-flag screen (lexicon + escalate-only classifier)
        → Commander (qwen3:8b) plan → Medical RAG | Symptom | Medication | Psychology
        → checks: verbatim quotes, numbers present in quotes, no weakened emergency
          instruction, semantic consistency with evidence, answer language
        → web UI (Starlette, plain JS)
```

All logic is in `ConversationService.handle_turn` (`src/ai_healthcare/services/conversation_service.py`); the UIs only render. `services/runtime.py::build_runtime` wires every component and refuses to start if the Qdrant collection is missing or empty.

## Requirements

- Windows, Python 3.12, Docker Desktop, Ollama; a GPU with about 12 GB (tested on an RTX 3060 12 GB).
- Ollama models: `qwen3:8b`, `bge-m3`, `hf.co/mradermacher/Hunyuan-MT-7B-GGUF:Q4_K_M`.
- Local data that is not in git and is not rebuilt: the Qdrant volume `ai-healthcare-qdrant-data` and the medication SQLite stores under `data/local/medication_sources/`. See [docs/DEMO.md](docs/DEMO.md) section 2.

## Run

First time only:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

Each time (Ollama must be running):

```powershell
docker compose up -d
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m ai_healthcare.web.server
```

Then open http://127.0.0.1:8000 (Ctrl+F5 if the browser shows an older page).

Every default can be switched off with an environment variable; the list is in [CLAUDE.md](CLAUDE.md).

## Limits

- A research prototype evaluated by independent blind sets written by AI agents, and by AI judges. There has been no evaluation by clinicians.
- Several components are in use by the project owner's decision although they failed their blind criteria; [docs/DEMO.md](docs/DEMO.md) section 5.2 lists each one.
- A cited answer takes a median of about 5 s on a 12 GB GPU (blind v2 of the latency work, 40 items); deterministic safety alerts take under 2 s.
- The red-flag screen errs towards over-calling 115 for low blood sugar in diabetes (blind v6 specificity 0.68, kept by the project owner's decision).
- Medicine labels are US FDA labels; strengths and directions can differ from products sold in Vietnam.

The previous README, describing the Medication Agent Phase 3 upgrade package, is kept at [docs/medication_phase3_upgrade.md](docs/medication_phase3_upgrade.md).
