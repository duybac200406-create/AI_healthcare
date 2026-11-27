# CRITICAL HANDOFF ADDENDUM
# LESSONS LEARNED, PREVIOUS MISTAKES & ANTI-PATTERNS
## Project: Multi-Agent AI Healthcare Assistant
## Product Vision: Ant Afu (蚂蚁阿福)

You are taking over an AI Healthcare Assistant project that has already gone through multiple development iterations.

Before proposing or implementing anything, you MUST understand the mistakes, inefficient decisions, architectural risks, and evaluation problems that occurred during previous development.

This document is not merely background information.

It is a set of engineering lessons and operational constraints that you must actively follow throughout the project.

I do not want the same mistakes repeated under a different name.

Your responsibility is not simply to continue writing code. It is to help prevent the project from falling into the same development patterns that previously wasted time, produced unreliable conclusions, or moved the project away from its actual product vision.

The ultimate objective remains:

**Build a local-first, Multi-Agent AI Healthcare Assistant inspired by Ant Afu, combining Medical RAG, specialized healthcare agents, patient context, reliable evidence extraction, safety controls, and fine-tuning when justified by data and evaluation.**

---

# PART 1. THE BIGGEST DEVELOPMENT MISTAKE: REPEATED "RUN → FAIL → PATCH → RUN AGAIN" CYCLES

## 1.1. What happened

During previous development, we repeatedly followed a pattern:

1. Implement a feature or modify a prompt.
2. Run the application or tests.
3. Encounter an error.
4. Add another small fix or rule.
5. Run again.
6. Encounter another error.
7. Repeat.

This happened particularly during Symptom Agent development.

Instead of identifying the complete root cause and designing a sufficiently comprehensive repair, we sometimes reacted to individual errors one at a time.

Examples included:
- Source span mismatch.
- Duplicate mention validation.
- Shared source spans.
- Conflicting polarity.
- Optional attribute source mismatch.
- Prompt extraction behavior.
- Repeated textual occurrences.
- Output schema validation.

The result was an extended sequence of incremental fixes without a sufficiently stable engineering process.

## 1.2. Why this was a mistake

A failing test or inference run does not automatically identify the root cause.

One error may be a consequence of another earlier issue.

For example:
- A model output can fail schema validation before source validation is reached.
- A source-span mismatch can prevent duplicate canonicalization from running.
- A prompt problem can look like a schema problem.
- A benchmark score can appear to improve merely because failed outputs are excluded from scoring.

Patching the visible error without examining the complete execution path can introduce new errors and hide the original problem.

## 1.3. Mandatory new workflow

Do not continue the previous uncontrolled debugging pattern.

For every substantial issue, follow this process:

### Step 1 – Define the expected contract
Explain precisely:
- What should happen?
- What must never happen?
- What is the expected input?
- What is the expected output?
- Which component owns this behavior?

### Step 2 – Reproduce and classify the problem
Classify the error as:
- Input error.
- Schema/contract error.
- Application logic error.
- Model behavior error.
- Data/annotation error.
- Infrastructure error.
- Evaluation implementation error.
- Integration error.

### Step 3 – Investigate root cause
Read all relevant code paths and dependencies.

Do not infer the cause from a single traceback.

Check:
- Call chain.
- Contracts.
- Validators.
- Consumers.
- Prompt.
- Test coverage.
- Evaluation behavior.

### Step 4 – Design the complete repair
Before touching code, define:
- Files affected.
- Expected behavior after modification.
- Potential side effects.
- Regression tests.
- Rollback strategy.

### Step 5 – Implement one coherent change
Do not combine unrelated modifications.

One PR should address one clearly defined repair class.

### Step 6 – Validate
Run:
- Syntax checks.
- Targeted unit tests.
- Integration tests.
- Regression tests.
- Full test suite when justified.
- Targeted model evaluation when model behavior changes.

### Step 7 – Close the issue
Document:
- Original root cause.
- Actual changes.
- Evidence that the fix works.
- Known limitations.
- Remaining work.

Do not reopen the same problem repeatedly by adding more rules without evidence.

If a fix cannot be demonstrated with an adequate test, do not mark it DONE.

---

# PART 2. DATA STRATEGY MISTAKES: MANUALLY CREATING DATA INSTEAD OF FIRST LEVERAGING EXISTING DATASETS

This is one of the most important lessons.

## 2.1. What happened

During previous development, we created approximately 39 manually written symptom test cases.

These cases were intended to validate Symptom Agent behavior.

However, they were narrow and insufficiently representative of the actual task.

We also used synthetic patient examples and manually prepared evidence for early demonstrations.

Synthetic examples are useful for:
- Testing schema.
- Testing data flow.
- Demonstrating application behavior.
- Testing edge cases.
- Verifying deterministic logic.

But they cannot substitute for real benchmark data or properly annotated evaluation datasets.

The project also had access to or considered multiple existing datasets, but the data strategy was not established systematically enough before some manual dataset creation took place.

## 2.2. Why this was a mistake

Creating small manual datasets too early can cause:

- Narrow test coverage.
- Overfitting prompts to a few examples.
- False confidence in model performance.
- Lack of external generalization.
- Unclear training/evaluation separation.
- Repeatedly fixing only cases already known to the developers.

A set of 39 self-created cases cannot establish that a healthcare extraction agent works reliably across real patient narratives.

It is also inefficient to manually create large amounts of data if suitable public datasets already exist.

## 2.3. Mandatory dataset-first policy

Before creating a new dataset, you MUST investigate existing data sources.

For every proposed dataset:

1. Search existing datasets first.
2. Verify that the dataset actually exists.
3. Verify its official source or repository.
4. Read its documentation.
5. Check its license and usage restrictions.
6. Inspect its language.
7. Inspect annotation structure.
8. Evaluate task suitability.
9. Determine whether the labels match our schema.
10. Determine whether preprocessing or relabeling is needed.
11. Identify possible data leakage.
12. Decide its role: training, development, evaluation, or demonstration.

Do not declare a dataset suitable merely because its name sounds relevant.

## 2.4. Existing candidate datasets to investigate

The project has previously considered the following resources.

### Medical QA and medical knowledge
- PubMedQA.
- MedQuAD.
- MedMCQA.

### Patient-doctor conversations
- HealthCareMagic.
- iCliniq.
- MedDialog.

### Chinese medical datasets
- Huatuo-26M.
- Huatuo-Lite.
- cMedQA2.
- webMedQA.

### Vietnamese medical datasets
- Vietnamese Medical QA datasets.
- ViMedical_Disease.
- Other verifiable Vietnamese healthcare resources.

### Symptom extraction and patient-reported manifestations
- CADECv2.
- Other relevant clinical or patient-reported extraction datasets.

These are candidate resources, not datasets that can automatically be assumed to have been downloaded, validated, or integrated.

You must verify their current availability, provenance, license, content, annotation quality, and applicability.

## 2.5. English–Vietnamese data strategy

Do not assume that an English dataset can simply be translated into Vietnamese and treated as reliable Vietnamese Gold data.

Investigate:
- Direct use of English data.
- Translation-based augmentation.
- Human-reviewed Gold translations.
- Hybrid multilingual evaluation.
- Cross-lingual transfer.
- Vietnamese-specific datasets.
- Domain adaptation.

Distinguish translated training data from independently annotated evaluation data.

Do not use machine-generated translations as unquestioned ground truth.

## 2.6. When manual data creation is appropriate

Manual annotation is still valuable when:
- No suitable public dataset exists.
- Existing datasets lack an important label.
- A Vietnamese-specific capability needs evaluation.
- A high-risk safety behavior requires carefully controlled examples.

But manual annotation must follow a defined protocol:
- Annotation guidelines.
- Label definitions.
- Inclusion/exclusion rules.
- Annotator review.
- Disagreement resolution.
- Versioning.
- Quality control.

Do not generate arbitrary examples simply because they are easy to create.

---

# PART 3. BENCHMARK MISTAKES: USING METRICS WITHOUT UNDERSTANDING WHAT THEY MEAN

## 3.1. Over-reliance on a single benchmark

We used CADECv2 Dev to evaluate Symptom Agent.

The evaluation path eventually used the actual production entry point:

`SymptomAgent.execute()`

This is good, but CADECv2 is not a complete representation of the product's healthcare capabilities.

It mainly provides annotated patient-reported health-event spans.

It does not provide all the labels needed to evaluate:
- Polarity.
- Onset.
- Duration.
- Severity.
- Body location.
- Longitudinal state.
- Patient context.
- Clinical correctness.
- Safety.

CADECv2 also contains Symptom and ADR annotations.

The ADR labels are being used as reported health manifestations in our extraction benchmark. This does not mean that Symptom Agent is performing causal adverse drug reaction classification.

## 3.2. Incorrect interpretations of benchmark results

We encountered several situations where benchmark results could easily be misinterpreted.

### Case A – Empty Gold does not necessarily mean no symptoms

For example:

`CYMBALTA-CYMBALTA.2044`

The Gold annotation is empty, but the source text explicitly describes multiple experiences, including nausea, vertigo, fatigue, night sweats, libido reduction, and other events.

The model produced multiple mentions.

Under strict benchmark scoring, these predictions count as false positives.

However, that does not establish that every prediction is clinically unsupported.

Possible explanations include:
- Incomplete annotation.
- Different annotation boundaries.
- Scope mismatch.
- Model over-extraction.
- Genuine unsupported extraction.

These possibilities must be adjudicated rather than automatically treated as equivalent.

### Case B – Output failures can distort F1

During PR3 and PR4 comparison:

PR3:
- TP = 13.
- FP = 31.
- FN = 19.
- Precision ≈ 0.2955.
- Recall ≈ 0.4062.
- F1 ≈ 0.3421.
- Model output errors = 1.

PR4:
- TP = 13.
- FP = 24.
- FN = 19.
- Precision ≈ 0.3514.
- Recall ≈ 0.4062.
- F1 ≈ 0.3768.
- Model output errors = 3.

A superficial interpretation would say PR4 improved because F1 increased.

That conclusion is not justified.

TP did not increase.
Recall did not increase.
Output errors increased.
Some failed documents had no predictions included in the scoring.

Therefore, the apparent F1 increase partly reflects output failure behavior rather than demonstrated improvement in extraction quality.

You must always inspect:
- Model output errors.
- Infrastructure errors.
- Valid-output coverage.
- Per-document metrics.
- Raw predictions.
- Gold annotation quality.
- Evidence fidelity.

Never report only Precision, Recall, or F1.

## 3.3. Invalid secondary metrics

The project previously calculated a Symptom-only metric using output from an agent that extracts both Symptom and ADR manifestations.

This is not a valid independent Symptom-only classifier metric because there is no separate mechanism that classifies each prediction into Symptom versus ADR.

Do not use this metric to claim performance of a dedicated Symptom classifier.

If a new metric is introduced, verify that its predictions and labels actually measure the stated task.

## 3.4. Repeated text and offset ambiguity

Production output currently uses `reported_text` rather than explicit source character offsets.

When the same phrase occurs multiple times in a document, the evaluator may be unable to identify which source occurrence is intended.

These repeated occurrences can become unresolved.

Do not silently select an arbitrary occurrence.

Investigate whether:
- The output schema should eventually include source offsets.
- Offsets should be derived deterministically from validated exact source spans.
- Repeated occurrence identity belongs to the agent or evaluator.
- The schema change would affect consumers.

Do not make a schema change without reviewing its effect on all consumers.

## 3.5. Prompt contamination and dataset leakage

CADECv2 Dev was used repeatedly during prompt development.

Examples derived from evaluation documents can contaminate later evaluation if reused in prompts.

Do not use the same held-out Test data for:
- Prompt examples.
- Fine-tuning.
- Repeated engineering optimization.
- Final performance claims.

Establish clear train/dev/test boundaries.

Keep a truly independent evaluation set.

## 3.6. Mandatory evaluation policy

Every experiment must record:

- Dataset version.
- Split.
- Document IDs.
- Prompt version/hash.
- Code version or Git commit.
- Model identifier and quantization.
- Generation configuration.
- Runtime configuration.
- Output errors.
- Infrastructure errors.
- Metrics.
- Known limitations.

A benchmark without reproducible configuration is not a reliable comparison.

A small manually selected regression subset is useful for diagnosing specific errors, but it is not representative of the whole dataset.

Always distinguish:
- Unit test.
- Integration test.
- Regression subset.
- Diagnostic sample.
- Smoke test.
- Full Dev benchmark.
- Independent Test benchmark.
- Clinical validation.

These are not interchangeable.

---

# PART 4. PROMPT ENGINEERING MISTAKES

## 4.1. Adding more rules instead of diagnosing model behavior

One recurring mistake was:
- Model produced an incorrect output.
- We added another prompt rule.
- Model produced a different incorrect output.
- We added another rule.

This eventually created long prompts with overlapping or repeated requirements.

The Symptom Agent prompt once grew to approximately 895 lines.

It was later reorganized into approximately 350 lines.

The newer prompt passed unit tests, but inference evaluation did not prove a reliable improvement.

Do not assume that:
- Longer prompts are better.
- Shorter prompts are automatically better.
- Adding explicit rules guarantees model compliance.
- Examples automatically generalize.
- A test checking prompt text proves correct model behavior.

## 4.2. Prompt rules were already present but model still violated them

The prompt already instructed the model to:
- Extract separate manifestations.
- Avoid combined spans.
- Avoid overlapping mentions.
- Preserve exact source text.
- Avoid paraphrasing.
- Preserve polarity.
- Avoid unsupported inference.

Yet the model still:
- Combined multiple manifestations into one span.
- Returned broad mentions alongside their individual components.
- Changed word forms.
- Omitted words from the middle of source phrases.
- Assigned an unrelated normalized name to a reported span.
- Returned overly broad psychological labels.
- Converted uncertain thoughts into apparently confirmed events.

This demonstrates that simply repeating the rule is not a sufficient repair.

Investigate:
- Model capability.
- Instruction priority.
- Schema constraints.
- Examples.
- Output capacity.
- Decoding configuration.
- Task complexity.
- Whether deterministic post-processing is more reliable than prompting.

Do not continue expanding the prompt without identifying why the current instruction failed.

## 4.3. Prompt examples must be carefully designed

Previous prompts sometimes used simplified examples that did not sufficiently represent real patient narratives.

A sentence containing two symptoms joined by "and" is not enough to test:
- Slash-separated symptoms.
- Long compound sentences.
- Parenthetical explanations.
- Multiple clauses.
- Shared grammatical phrases.
- Repeated episodes.
- Historical experiences.
- Negation scopes.
- Uncertain events.
- Functional changes.

If examples are added, they must be:
- Representative.
- Correctly annotated.
- Consistent with the schema.
- Non-contradictory.
- Preferably derived from properly reviewed data.

Never use a benchmark example without considering data leakage.

## 4.4. Prompt changes must be evaluated as experiments

Every prompt change must have:
- A specific hypothesis.
- An identified failure mode.
- An unchanged comparison configuration.
- A regression subset.
- A comparison against the previous version.
- An explicit acceptance criterion.

Do not declare success because unit tests pass.

Do not declare success solely because F1 increases.

---

# PART 5. SCHEMA AND IMPLEMENTATION MISTAKES

The Symptom Agent development produced several examples that should be treated as warnings.

## 5.1. Schema constraints were used for behavior that needed source context

A duplicate uniqueness validator in `SymptomExtractionOutput` rejected repeated mention fingerprints.

This was problematic because the schema did not have access to the original source text and could not determine whether repeated mentions represented:
- Separate source occurrences.
- Different manifestations.
- Same span with different names.
- Conflicting polarity.
- True duplicate output.

We moved duplicate canonicalization into SymptomAgent, where source text is available.

Lesson:

Do not place business logic into a schema validator when the decision requires context that the schema does not have.

But also do not remove validation merely to make model output pass.

The correct layer must have access to the information required for the decision.

## 5.2. Duplicate function definitions

During the canonicalization repair, two definitions of:

`_canonicalize_duplicate_mentions`

were accidentally present in the same class.

Python used the later definition, silently overriding the earlier definition.

This resulted in:
- Dead code.
- Confusing implementation.
- Unused helpers.
- Misleading review.

Lesson:

Always search for duplicate method/function definitions when reviewing a patch.

Passing tests does not eliminate the need to inspect the final implementation.

## 5.3. Calling a method before implementing it

At one point, `execute()` was updated to call:

`_canonicalize_duplicate_mentions()`

but the method itself had not yet been added.

`py_compile` passed because the file was syntactically valid.

Runtime tests failed with `AttributeError`.

Lesson:

Syntax checking is not execution verification.

When changing a call chain, inspect:
- Method definition.
- Method availability.
- Runtime invocation.
- Test coverage.
- Integration behavior.

Do not infer that successful compilation means the implementation is complete.

## 5.4. Changing multiple contracts together

Some changes occurred near the same time:
- Source validation.
- Optional attribute sanitization.
- Schema uniqueness behavior.
- Prompt descriptions.
- Follow-up constraints.
- Onset/duration logic.

This made it harder to isolate the impact of each change.

A behavior such as changing optional attribute mismatch from a hard failure to silently dropping an attribute is a contract change.

It should have a separate rationale and tests.

Lesson:

Do not mix unrelated contract changes into one PR.

Every change must be classified as:
- Bug fix.
- Behavior change.
- Schema change.
- Prompt change.
- Performance optimization.
- Refactoring.

## 5.5. Post-processing must not destroy evidence

Canonicalization should remove true duplicate records without arbitrarily deleting:
- Different manifestations.
- Distinct source occurrences.
- Conflicting polarity.
- Different temporal states.

Similarly, source alignment may safely fix a case-only difference if an exact contiguous source match is unique.

But do not use:
- Fuzzy matching.
- Stemming.
- Grammar correction.
- Semantic paraphrase.
- Arbitrary occurrence selection.

to turn an invalid source span into apparently valid evidence.

Preserve information and fail explicitly when identity cannot be determined.

---

# PART 6. MODEL AND HARDWARE MISTAKES

## 6.1. Do not confuse model size with system quality

The project has limited hardware:
- RTX 3060 12GB.
- RAM 16GB.
- Intel i5-12400F.

We use local Ollama inference.

A model recommendation must be evaluated based on:
- VRAM usage.
- RAM.
- Quantization.
- Context length.
- Tokens per second.
- Structured output reliability.
- Task-specific performance.
- Vietnamese performance.
- Latency.
- Multi-agent concurrency.

Do not recommend a larger model just because it has a better benchmark reputation.

Do not propose multiple simultaneously loaded specialist models without calculating resource requirements.

## 6.2. Do not change models to hide a pipeline problem

If an extraction model produces incorrect source spans, first determine whether the root cause is:
- Prompt.
- Output schema.
- Context.
- Decoding.
- Model capability.
- Data quality.
- Post-processing.

Model replacement may be appropriate, but it is not the default repair for every error.

## 6.3. Do not fine-tune prematurely

We have discussed QLoRA/LoRA and several healthcare datasets.

However, fine-tuning should not be used to compensate for:
- Poor annotation.
- Missing data.
- Unclear task definitions.
- Defective evaluation.
- Unstable schema.
- Unresolved architecture.

Before fine-tuning, establish:
- A verified training dataset.
- A clear objective per agent.
- A clean train/dev/test split.
- A baseline model.
- A reproducible training pipeline.
- A reproducible evaluation pipeline.
- A measurable reason why fine-tuning should help.

Use prompt engineering, RAG, deterministic logic, or retrieval when they are more appropriate.

---

# PART 7. ARCHITECTURE AND PROJECT PLANNING MISTAKES

## 7.1. Do not let architecture complexity replace product progress

The project must be Multi-Agent, but having many agent files does not prove a working Multi-Agent system.

We must distinguish:
- Individual agent implementation.
- Agent integration.
- Actual task routing.
- Shared context.
- Cross-agent dependencies.
- Error handling.
- Response aggregation.
- End-to-end user experience.

Do not add agents solely to make the architecture look sophisticated.

Each agent must have:
- A clear responsibility.
- A stable contract.
- Defined input/output.
- Defined permissions.
- Defined dependencies.
- Tests.
- An evaluation strategy.

## 7.2. Do not build frontend features before backend contracts are stable

The user experience should be considered early, but avoid implementing large amounts of frontend behavior before the underlying workflow is validated.

For example:
- Chat UI.
- Conversation history.
- Patient context.
- Agent status.
- Evidence display.
- Medication views.

These should be driven by actual backend capabilities, not mocked functionality presented as completed implementation.

## 7.3. Do not neglect Patient Context

A health companion needs continuity.

A series of independent LLM requests is not sufficient.

Investigate:
- Conversation state.
- Patient-reported manifestations.
- Temporal history.
- User-provided medication context.
- Confirmed and unconfirmed information.
- Source provenance.
- Context updates.
- Retractions and corrections.
- User privacy.

Do not store model speculation as verified patient data.

Do not conflate memory, conversation history, retrieval knowledge, and structured patient records.

Design these separately, then define how they interact.

## 7.4. Do not equate RAG with a vector database

A functioning vector database does not prove Medical RAG is reliable.

A real RAG system requires:
- Data source quality.
- Ingestion.
- Document preprocessing.
- Chunking.
- Metadata.
- Embeddings.
- Retrieval.
- Re-ranking where justified.
- Evidence selection.
- Citation mapping.
- Answer grounding.
- Evaluation.
- Update strategy.

Do not spend time optimizing Qdrant parameters before verifying retrieval quality and evidence correctness.

## 7.5. Do not integrate agents without testing conflict resolution

Multiple agents may produce:
- Different interpretations.
- Contradictory information.
- Incomplete results.
- Unsupported claims.
- Conflicting temporal context.

The final system needs a clear policy for:
- Evidence precedence.
- Source trust.
- Agent failure.
- Abstention.
- Conflict reporting.
- Safety escalation.

Do not simply concatenate outputs from several agents and call it response aggregation.

---

# PART 8. DOCUMENTATION, GIT AND CHANGE MANAGEMENT MISTAKES

## 8.1. Repository state must be protected

There have been many simultaneous local changes across:
- Symptom Agent.
- Medication Agent.
- Psychology Support Agent.
- Commander.
- Orchestrator.
- Frontend.
- Schemas.
- Prompts.
- Evaluator.
- Training assets.
- Reports.

Some are modified tracked files; others are untracked.

Therefore:

NEVER:
- `git reset --hard`.
- `git clean`.
- Revert broad repository changes.
- Delete reports without permission.
- Delete datasets.
- Delete training artifacts.
- Use `git add .` indiscriminately.
- Commit or push without approval.
- Overwrite an existing prompt casually.

Before every proposed change:
1. Check branch.
2. Check Git status.
3. Inspect relevant diff.
4. Identify unrelated local work.
5. Restrict changes to the approved scope.

## 8.2. Documentation must match implementation

Do not write README statements describing features that are only planned.

Distinguish:
- Implemented.
- Partially implemented.
- Tested.
- Experimentally evaluated.
- Planned.
- Not implemented.

Do not claim that the project is a clinical system or medically validated because it contains healthcare-specific agents.

## 8.3. Preserve experiments and their provenance

Evaluation reports are not disposable files.

Preserve:
- Baseline reports.
- Regression reports.
- Debug reports.
- Prompt versions.
- Model configurations.
- Training configuration.
- Dataset manifests.

Do not overwrite experimental evidence without an explicit reason.

Do not compare experiments whose model, prompt, configuration, or data subset differ without explaining those differences.

---

# PART 9. SPECIFIC LESSONS FROM THE RECENT SYMPTOM AGENT PROJECT

Use these concrete examples as warnings.

## 9.1. Duplicate validator

A schema-level validator rejected duplicates.

It was moved to source-aware canonicalization.

The implementation briefly contained two same-named methods, one overriding another.

We must inspect final implementation, not just test output.

## 9.2. Source alignment

Five documents previously failed source validation because of:
- Capitalization differences.
- Paraphrasing.
- Non-contiguous text.
- Inflection changes.

Case-only alignment was added.

The system must preserve exact source evidence after alignment.

Do not extend this logic into fuzzy matching.

## 9.3. Model extraction failures

Real examples include:

### NEXIUM-NEXIUM.535

Multiple manifestations appeared in one slash-separated phrase.

The model used one broad source span for several different normalized names.

Correct behavior should preserve each independently identifiable manifestation with its own source span.

### CYMBALTA-CYMBALTA.798

The model grouped multiple psychological experiences into a broad normalized label such as `withdrawal symptoms`.

Correct behavior must preserve distinct reported experiences rather than replacing them with a broad interpretation.

### CYMBALTA-CYMBALTA.1757

The model:
- Produced overlapping combined and component spans.
- Made an irrelevant normalized-name assignment.
- Lost the distinction between a thought and a confirmed event.
- Included broad or redundant descriptions.

These are evidence-fidelity and task-definition problems, not merely formatting mistakes.

### NEXIUM-NEXIUM.557

The model changed:
- Source: `feel so bad`.
- Output: `feeling so bad`.

The source validator rejected it.

Keep that strict behavior.

## 9.4. Recent prompt refactoring did not prove success

The symptom prompt was reduced from approximately 895 lines to 350 lines.

Unit tests passed.

However, the five-document inference comparison showed:
- No TP improvement.
- No Recall improvement.
- More model output errors.
- A higher F1 partly caused by failed documents being omitted from normal scoring.

This is a concrete example of why passing unit tests and a higher F1 do not automatically prove better model behavior.

Do not repeat this mistake in future prompt work.

---

# PART 10. NEW PROJECT-WIDE ENGINEERING POLICIES

These policies are mandatory for future development.

## Policy 1 – Research before building

For datasets, models, libraries, and external services:

- Investigate existing resources first.
- Verify official sources.
- Review licensing.
- Compare alternatives.
- Confirm technical compatibility.
- Avoid recreating existing capabilities without reason.

## Policy 2 – Data before synthetic examples

Use:
1. Existing legitimate datasets.
2. Properly annotated subsets.
3. Independent human review.
4. Synthetic data for controlled edge cases only.

Clearly label synthetic data.

Never present self-created examples as external benchmark evidence.

## Policy 3 – Root cause before patches

No more reactive prompt/code patches.

Investigate the complete execution path before implementation.

## Policy 4 – Contract before implementation

Define the contract first.

Then write tests.

Then implementation.

## Policy 5 – Regression before broad reruns

Use narrowly targeted tests and diagnostic document IDs first.

Do not rerun the full 354-document benchmark whenever one small bug is changed.

Only run full Dev when the repair is sufficiently stable and the full evaluation is justified.

## Policy 6 – Independent test data

Keep the final test set untouched during iterative prompt and code development.

Do not use final test data in prompt examples.

## Policy 7 – Separate component and system quality

An individual agent passing unit tests does not prove:
- Multi-agent integration.
- Correct orchestration.
- Safe final responses.
- Product completion.

Evaluate both component-level and end-to-end behavior.

## Policy 8 – Measure reliability as well as quality

Track:
- Output-validity rate.
- Error rate.
- Precision.
- Recall.
- F1.
- Evidence fidelity.
- Latency.
- Memory consumption.
- Failure recovery.

Do not ignore failed documents.

## Policy 9 – Work within the hardware budget

Local-first is important.

Every model or concurrency proposal must include realistic resource estimates.

## Policy 10 – No premature fine-tuning

Fine-tuning is justified only after verified data, stable tasks, measurable baselines, and evaluation criteria exist.

## Policy 11 – No architecture inflation

Use the simplest architecture that correctly supports the product vision.

A modular monolith with a well-designed orchestrator may be more appropriate than distributed microservices for this project.

## Policy 12 – Do not forget Ant Afu

All technical work must support the product objective:
- Health Q&A.
- Health Companion.
- Patient context.
- Symptom understanding.
- Medication information.
- Psychology support.
- Medical evidence.
- Healthcare safety.

Do not spend excessive time optimizing an isolated benchmark while neglecting the actual user experience.

---

# PART 11. WHAT I EXPECT YOU TO DO WITH THESE LESSONS

After reading this document, do not immediately modify code.

First, incorporate these lessons into your repository audit and roadmap.

I expect you to answer the following:

1. Which of these mistakes are already resolved?
2. Which risks are still present in the current repository?
3. Which previous assumptions need to be reconsidered?
4. Which components are being developed without adequate datasets?
5. Which tests are too narrow or manually constructed?
6. Which benchmarks are being interpreted incorrectly?
7. Which architecture decisions create unnecessary complexity?
8. Which features should be postponed?
9. Which data resources should we investigate next?
10. What process changes would prevent another cycle of uncontrolled development?

For every identified problem, provide:
- Evidence from repository or historical project artifacts.
- Root cause or suspected root cause.
- Impact.
- Recommended corrective action.
- Priority.
- Validation method.

Clearly distinguish:
- Confirmed historical mistakes.
- Confirmed current implementation defects.
- Potential risks requiring further investigation.
- Recommendations.

Do not present every historical decision as wrong. Some decisions were reasonable under the information available at the time.

Your job is to learn from what happened, not to replace one set of unsupported assumptions with another.

---

# FINAL DIRECTIVE

The project has already spent considerable time in repeated implementation and debugging cycles.

We now need to move from reactive development to evidence-driven engineering.

I expect you to act as an independent technical architect who:
- Challenges assumptions.
- Reviews existing solutions before proposing new ones.
- Uses verified datasets instead of unnecessarily manufacturing data.
- Designs reproducible evaluation.
- Protects the repository.
- Controls scope.
- Prioritizes the actual product.
- Avoids unnecessary technical complexity.

**Do not make any code changes yet.**

Your next deliverable must be:

1. A review of these historical mistakes against the actual repository.
2. A list of mistakes that remain unresolved.
3. A revised development process.
4. A prioritized roadmap toward the Ant Afu-inspired Multi-Agent AI Healthcare Assistant.
5. Exactly one recommended next task, with its rationale and acceptance criteria.

The purpose of this handoff is to ensure that the next development phase is fundamentally more disciplined, data-driven, reproducible, and aligned with the actual product vision.