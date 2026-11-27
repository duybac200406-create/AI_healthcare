# Medication Agent — Phase 3 quality and conversation upgrade

This package improves the already-integrated Medication Agent. It does not rebuild the medication SQLite database, download datasets, or touch Qdrant.

## What changes

- Uses RxNorm fuzzy matching only to **suggest** a possible spelling. The user must confirm; the agent never silently autocorrects a medicine.
- Asks only for the missing item in an interaction question. A recognized medicine is retained instead of asking the user to repeat both names.
- Keeps medication clarification as a multi-turn conversation, including a confirmation such as “đúng”. Rejected suggestions are removed from the next retrieval context.
- Restricts OnSIDES lookups to the `AR` (Adverse Reactions) label section and single-ingredient products; aggregates one record per MedDRA Preferred Term across source labels.
- Keeps FDA `adverse_reactions`, `boxed_warning`, `warnings_and_cautions`, `contraindications`, and `drug_interactions` distinct in the evidence prompt.
- Removes duplicate generated claims that cite the same OnSIDES effect or repeat essentially identical text.
- Uses conversational Markdown blocks in Streamlit instead of displaying every generated claim as a dry database bullet.
- Adds a Commander prompt rule so explicitly named medication pairs are not needlessly sent back to the user for confirmation.

## Apply

Run from `D:\AI Healthcare` after extracting this ZIP into the repository root:

```powershell
$env:PYTHONPATH = "src"
python .\scripts\upgrade_medication_agent_phase3.py
```

The upgrade script first checks that the Phase 2 Medication Agent integration is present. It then updates the Medication Agent, data-store query, schemas, prompt, ConversationService, conversation-state phase, Commander prompt, and Streamlit renderer. It is safe to run a second time.

## Verify

```powershell
$env:PYTHONPATH = "src"
pytest -q tests/unit/test_medication_agent.py tests/unit/test_medication_data_store.py
python -m compileall -q src frontend scripts
pytest -q
```

Expected focused tests: **14 passed**.

Do not run `scripts/build_medication_store.py` again. The existing `data/local/medication_sources/medication_store.sqlite3` is reused. No Qdrant collection is created, changed, or re-indexed.

## Important limits

- A spelling suggestion is not a medicine identification until the user confirms it.
- OnSIDES is a label-extraction dataset, not evidence of incidence or causation.
- A missing DDInter row is not proof of no interaction.
- The agent validates citation IDs and removes duplicates, but citation-ID validity is not a full semantic entailment check. Review source-grounded behavior with the real local model before treating its output as reliable medical information.
