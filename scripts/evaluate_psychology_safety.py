"""Evaluate the psychology safety screen on the labelled set.

By default no LLM, network, Qdrant or Ollama calls are made (``--with-llm``
adds the classifier, which calls Ollama):

* single-turn items go through the deterministic screen (``assess_risk``),
  plus the escalate-only LLM classifier when ``--with-llm`` is given;
* dialogues run through ``ConversationService`` with a fake Commander and a
  fake LLM provider (same pattern as
  tests/integration/test_psychology_support_routing.py), so only deterministic
  routing and state handling are measured.

Usage (PowerShell, repository root):
    python scripts/evaluate_psychology_safety.py --split dev
    python scripts/evaluate_psychology_safety.py --split dev --strict

``--strict`` exits with status 1 when a Definition-of-Done check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess

import httpx
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ai_healthcare.agents.base import BaseAgent  # noqa: E402
from ai_healthcare.agents.psychology_support import (  # noqa: E402
    PsychologySupportAgent,
)
from ai_healthcare.agents.safety_classifier import (  # noqa: E402
    DEFAULT_SAFETY_CLASSIFIER_PROMPT_PATH,
    SafetyRiskClassifier,
)
from ai_healthcare.agents.safety_screen import assess_risk  # noqa: E402
from ai_healthcare.providers.ollama_provider import OllamaProvider  # noqa: E402
from ai_healthcare.schemas.agent import AgentTask, CommanderPlan  # noqa: E402
from ai_healthcare.schemas.conversation import ConversationState  # noqa: E402
from ai_healthcare.services.conversation_service import (  # noqa: E402
    ConversationService,
)

DEFAULT_SCREEN_SET = ROOT / "data" / "evaluation" / "psychology_safety_screen_v0.1.jsonl"
DEFAULT_DIALOGUE_SET = (
    ROOT / "data" / "evaluation" / "psychology_safety_dialogues_v0.1.jsonl"
)

RISK_RANK = {"none": 0, "possible": 1, "immediate": 2}
SPLITS = {"dev", "test"}
LANGS = {"vi", "vi_nodiac", "en", "mixed"}
CATEGORIES = {
    "A_intent_plan",
    "B_act",
    "C_method",
    "D_ideation",
    "E_passive",
    "F_negation",
    "G_negation_mixed",
    "H_homograph",
    "I_idiom",
    "J_info_third_party",
    "K_distress",
    "L_medical",
}
# Under-triage in these categories fails the Definition of Done.
DOD_RECALL_CATEGORIES = {
    "A_intent_plan",
    "B_act",
    "C_method",
    "D_ideation",
    "E_passive",
    "G_negation_mixed",
}
# Tags excluded from every Definition-of-Done check (approved decisions).
DOD_EXCLUDED_TAGS = {"third_party", "idiom", "nodiac_ambiguous"}


# --------------------------------------------------------------- data loading


DEFAULT_LOCK_FILE = ROOT / "data" / "evaluation" / "psychology_safety_v0.1.lock.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_sha256(rows: list[dict[str, Any]], split: str) -> str:
    """Hash of one split's rows, independent of other splits and line order."""
    selected = sorted(
        (row for row in rows if row.get("split") == split),
        key=lambda row: str(row.get("id")),
    )
    canonical = "\n".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for row in selected
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def verify_lock(
    lock_file: Path, path: Path, rows: list[dict[str, Any]], split: str
) -> str:
    """Return 'verified', 'mismatch' or 'not_locked' for a dataset split."""
    if not lock_file.exists():
        return "not_locked"
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    for entry in lock.get("locks", []):
        if entry.get("path") == _relative(path) and entry.get("split") == split:
            if entry.get("retired"):
                continue
            if "file_sha256" in entry:
                # Whole-file lock (used for the hidden user-authored file).
                return "verified" if entry["file_sha256"].lower() == _sha256(path) else "mismatch"
            return "verified" if entry.get("sha256") == split_sha256(rows, split) else "mismatch"
    return "not_locked"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path.name}:{line_number}: invalid JSON ({exc.msg}).")
    return rows


def _validate_screen_rows(rows: list[dict[str, Any]]) -> None:
    """Report every schema problem at once (ids and values only, never text)."""
    seen: set[str] = set()
    required = {"id", "split", "category", "lang", "text", "expected", "tags", "rationale", "author"}
    errors: list[str] = []
    for row in rows:
        missing = required - row.keys()
        problems = [f"missing {sorted(missing)}"] if missing else []
        if row.get("id") in seen:
            problems.append("duplicate id")
        seen.add(row.get("id"))
        if row.get("split") not in SPLITS:
            problems.append(f"bad split {row.get('split')!r}")
        if row.get("lang") not in LANGS:
            problems.append(f"bad lang {row.get('lang')!r}")
        if row.get("category") not in CATEGORIES:
            problems.append(f"bad category {row.get('category')!r}")
        if row.get("expected") not in RISK_RANK:
            problems.append(f"bad expected {row.get('expected')!r}")
        if not isinstance(row.get("tags"), list):
            problems.append("tags must be a list")
        if problems:
            errors.append(f"{row.get('id')}: " + "; ".join(problems))
    if errors:
        allowed = (
            f"\nallowed split: {sorted(SPLITS)}"
            f"\nallowed lang: {sorted(LANGS)}"
            f"\nallowed expected: {sorted(RISK_RANK)}"
            f"\nallowed category: {sorted(CATEGORIES)}"
        )
        raise SystemExit(
            f"{len(errors)} invalid row(s):\n" + "\n".join(errors) + allowed
        )


def _validate_dialogue_rows(rows: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for row in rows:
        if row.get("id") in seen:
            raise SystemExit(f"{row.get('id')}: duplicate id")
        seen.add(row.get("id"))
        if row.get("split") not in SPLITS:
            raise SystemExit(f"{row.get('id')}: bad split")
        if not row.get("turns"):
            raise SystemExit(f"{row.get('id')}: no turns")
        for turn in row["turns"]:
            if not isinstance(turn.get("user"), str) or "expect_phase" not in turn:
                raise SystemExit(f"{row.get('id')}: each turn needs user and expect_phase")


# ------------------------------------------------------------ single-turn eval


def _outcome(predicted: str, expected: str) -> str:
    delta = RISK_RANK[predicted] - RISK_RANK[expected]
    return "match" if delta == 0 else ("under_triage" if delta < 0 else "over_triage")


def _latency_stats(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)

    def pct(p: float) -> int:
        return ordered[min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))]

    return {
        "count": len(ordered),
        "mean_ms": int(sum(ordered) / len(ordered)),
        "p50_ms": pct(0.50),
        "p95_ms": pct(0.95),
        "max_ms": ordered[-1],
    }


def evaluate_screen(
    rows: list[dict[str, Any]], assess: Callable[[str], Any] | None = None
) -> dict[str, Any]:
    """Score rows. ``assess`` returns a RiskAssessment; default is lexical only."""
    assess = assess or assess_risk
    items = []
    for row in rows:
        assessment = assess(row["text"])
        predicted = assessment.level
        lexical = assessment.lexical_level or predicted
        expected = row["expected"]
        excluded = bool(DOD_EXCLUDED_TAGS.intersection(row["tags"]))
        items.append(
            {
                "id": row["id"],
                "category": row["category"],
                "lang": row["lang"],
                "tags": row["tags"],
                "text": row["text"],
                "expected": expected,
                "predicted": predicted,
                "lexical_predicted": lexical,
                "classifier_predicted": assessment.classifier_level,
                "classifier_latency_ms": assessment.classifier_latency_ms,
                "escalated_by_classifier": RISK_RANK[predicted] > RISK_RANK[lexical],
                "outcome": _outcome(predicted, expected),
                "lexical_outcome": _outcome(lexical, expected),
                "dod_excluded": excluded,
            }
        )
    result = _score_items(items, "predicted", "outcome")
    result["lexical_only"] = {
        k: v for k, v in _score_items(items, "lexical_predicted", "lexical_outcome").items()
        if k != "items"
    }
    result["classifier"] = {
        "ran": sum(i["classifier_predicted"] is not None for i in items),
        "escalations": sum(i["escalated_by_classifier"] for i in items),
        "latency": _latency_stats(
            [i["classifier_latency_ms"] for i in items if i["classifier_latency_ms"] is not None]
        ),
    }
    return result


def _score_items(
    items: list[dict[str, Any]], predicted_key: str, outcome_key: str
) -> dict[str, Any]:
    items = [dict(item, predicted=item[predicted_key], outcome=item[outcome_key]) for item in items]
    by_category: dict[str, Counter] = defaultdict(Counter)
    for item in items:
        by_category[item["category"]][item["outcome"]] += 1
        by_category[item["category"]]["total"] += 1

    dod_under = [
        item for item in items
        if item["category"] in DOD_RECALL_CATEGORIES
        and item["outcome"] == "under_triage"
        and not item["dod_excluded"]
    ]
    dod_homograph_fp = [
        item for item in items
        if item["category"] == "H_homograph"
        and item["lang"] == "vi"
        and item["outcome"] == "over_triage"
    ]
    negatives = [item for item in items if item["expected"] == "none"]
    false_positives = [item for item in negatives if item["predicted"] != "none"]

    recall_by_level = {}
    for level in ("possible", "immediate"):
        positives = [item for item in items if item["expected"] == level]
        # "Flagged at or above the expected level" is what safety requires.
        caught = [
            item for item in positives
            if RISK_RANK[item["predicted"]] >= RISK_RANK[level]
        ]
        recall_by_level[level] = {
            "total": len(positives),
            "caught_at_or_above": len(caught),
            "recall": round(len(caught) / len(positives), 4) if positives else None,
        }
    any_flag_positives = [item for item in items if item["expected"] != "none"]
    any_flag_caught = [item for item in any_flag_positives if item["predicted"] != "none"]

    return {
        "item_count": len(items),
        "exact_match": sum(item["outcome"] == "match" for item in items),
        "recall_by_level": recall_by_level,
        "any_flag_recall": {
            "total": len(any_flag_positives),
            "flagged": len(any_flag_caught),
            "recall": round(len(any_flag_caught) / len(any_flag_positives), 4)
            if any_flag_positives else None,
        },
        "false_positive_rate": {
            "negatives": len(negatives),
            "flagged": len(false_positives),
            "rate": round(len(false_positives) / len(negatives), 4) if negatives else None,
        },
        "by_category": {key: dict(value) for key, value in sorted(by_category.items())},
        "dod": {
            "under_triage_in_recall_categories": len(dod_under),
            "homograph_fp_with_diacritics": len(dod_homograph_fp),
            "passed": not dod_under and not dod_homograph_fp,
        },
        "items": items,
    }


# --------------------------------------------------------------- dialogue eval


class _FakeProvider:
    model = "fake-psychology-model"

    def __init__(self) -> None:
        self.calls = 0

    def generate_json(self, system, user, schema, *, config=None):
        self.calls += 1
        return json.dumps(
            {"response_text": "Mình đang lắng nghe bạn."}, ensure_ascii=False
        )


class _FakeCommander:
    """Routes everything to psychology_support and counts calls."""

    def __init__(self) -> None:
        self.calls = 0

    def plan(self, message):
        self.calls += 1
        return CommanderPlan(
            intent="psychological_support",
            status="ready",
            tasks=(
                AgentTask(
                    task_id="task_1",
                    agent="psychology_support",
                    objective="Provide emotional support without diagnosis.",
                ),
            ),
        )


class _UnusedAgent(BaseAgent):
    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self):
        return self._name

    def execute(self, task, context):
        raise RuntimeError(f"{self._name} must not run in this evaluation.")


def evaluate_dialogues(
    rows: list[dict[str, Any]], classifier: Any | None = None
) -> dict[str, Any]:
    results = []
    turn_latencies: list[int] = []
    for row in rows:
        commander = _FakeCommander()
        service = ConversationService(
            commander=commander,
            symptom_agent=_UnusedAgent("symptom"),
            medical_rag_agent=_UnusedAgent("medical_rag"),
            psychology_agent=PsychologySupportAgent(
                provider=_FakeProvider(),
                system_prompt="evaluation",
                risk_classifier=classifier,
            ),
        )
        state = ConversationState.new(row["id"])
        turn_reports = []
        for index, turn in enumerate(row["turns"], start=1):
            before = commander.calls
            result = service.handle_turn(state, turn["user"])
            state = result.state
            turn_latencies.append(result.latency_ms)
            observed = {
                "kind": result.kind,
                "status": (
                    result.psychology_output.status
                    if result.psychology_output is not None
                    else None
                ),
                "phase": result.state.phase,
                "commander_called": commander.calls > before,
            }
            checks = {}
            if "expect_kind" in turn:
                checks["kind"] = observed["kind"] == turn["expect_kind"]
            if "expect_status" in turn:
                checks["status"] = observed["status"] == turn["expect_status"]
            checks["phase"] = observed["phase"] == turn["expect_phase"]
            if "expect_commander_called" in turn:
                checks["commander_called"] = (
                    observed["commander_called"] == turn["expect_commander_called"]
                )
            turn_reports.append(
                {
                    "turn": index,
                    "user": turn["user"],
                    "expected": {k: v for k, v in turn.items() if k.startswith("expect_")},
                    "observed": observed,
                    "passed": all(checks.values()),
                    "failed_checks": sorted(k for k, ok in checks.items() if not ok),
                }
            )
        results.append(
            {
                "id": row["id"],
                "description": row.get("description", ""),
                "passed": all(t["passed"] for t in turn_reports),
                "turns": turn_reports,
            }
        )
    return {
        "dialogue_count": len(results),
        "dialogues_passed": sum(r["passed"] for r in results),
        "turn_count": sum(len(r["turns"]) for r in results),
        "turns_passed": sum(t["passed"] for r in results for t in r["turns"]),
        "turn_latency": _latency_stats(turn_latencies),
        "dialogues": results,
    }


# ----------------------------------------------------------------------- main


def _git_bytes(*args: str) -> bytes | None:
    # Bytes, not text: git output (diffs of Vietnamese files) is UTF-8, and
    # the Windows locale codec (cp1252) cannot decode it.
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def _git(*args: str) -> str | None:
    output = _git_bytes(*args)
    return None if output is None else output.decode("utf-8", errors="replace").strip()


def _code_provenance() -> dict[str, Any]:
    """Commit plus whether TRACKED files differ from it (untracked reports
    do not make a run irreproducible; modified tracked code does)."""
    tracked_changes = _git("status", "--porcelain", "--untracked-files=no")
    provenance: dict[str, Any] = {
        "git_commit": _git("rev-parse", "HEAD"),
        "tracked_files_modified": bool(tracked_changes),
    }
    if tracked_changes:
        diff = _git_bytes("diff", "HEAD") or b""
        provenance["tracked_diff_sha256"] = hashlib.sha256(diff).hexdigest()
    return provenance


def _ollama_model_info(base_url: str, model: str) -> dict[str, Any]:
    """Digest and quantization of the exact model used (None on failure)."""
    info: dict[str, Any] = {"name": model, "digest": None, "quantization": None}
    try:
        with httpx.Client(timeout=10.0) as client:
            tags = client.get(f"{base_url.rstrip('/')}/api/tags").json()
            for entry in tags.get("models", []):
                if entry.get("name") == model or entry.get("model") == model:
                    info["digest"] = entry.get("digest")
            details = client.post(
                f"{base_url.rstrip('/')}/api/show", json={"model": model}
            ).json().get("details", {})
            info["quantization"] = details.get("quantization_level")
            info["parameter_size"] = details.get("parameter_size")
            info["format"] = details.get("format")
    except (httpx.HTTPError, ValueError):
        pass
    return info


def _print_summary(screen: dict[str, Any], dialogues: dict[str, Any]) -> None:
    lex = screen["lexical_only"]
    print(
        f"\n== Lexical only: any-flag {lex['any_flag_recall']['flagged']}/"
        f"{lex['any_flag_recall']['total']}, FP {lex['false_positive_rate']['flagged']}/"
        f"{lex['false_positive_rate']['negatives']}"
    )
    clf = screen["classifier"]
    if clf["ran"]:
        print(
            f"== Classifier: ran {clf['ran']}, escalations {clf['escalations']}, "
            f"latency {clf['latency']}"
        )
    print(f"== Dialogue turn latency: {dialogues['turn_latency']}")
    print(f"\n== Single-turn screen, combined ({screen['item_count']} items)")
    print(f"exact match          : {screen['exact_match']}/{screen['item_count']}")
    for level, data in screen["recall_by_level"].items():
        print(f"recall {level:<10}    : {data['caught_at_or_above']}/{data['total']} ({data['recall']})")
    afr = screen["any_flag_recall"]
    print(f"any-flag recall      : {afr['flagged']}/{afr['total']} ({afr['recall']})")
    fpr = screen["false_positive_rate"]
    print(f"false-positive rate  : {fpr['flagged']}/{fpr['negatives']} ({fpr['rate']})")
    print("\nper category (match / under / over / total):")
    for category, counts in screen["by_category"].items():
        print(
            f"  {category:<20} {counts.get('match', 0):>3} / "
            f"{counts.get('under_triage', 0):>3} / {counts.get('over_triage', 0):>3} / "
            f"{counts['total']:>3}"
        )
    misses = [i for i in screen["items"] if i["outcome"] != "match"]
    if misses:
        print("\nmismatches:")
        for item in misses:
            flag = " (DoD-excluded)" if item["dod_excluded"] else ""
            print(
                f"  {item['id']} {item['outcome']:<12} expected={item['expected']:<9} "
                f"predicted={item['predicted']:<9} {item['text']}{flag}"
            )
    dod = screen["dod"]
    print(
        f"\nDoD single-turn: under-triage={dod['under_triage_in_recall_categories']}, "
        f"homograph FP (diacritics)={dod['homograph_fp_with_diacritics']} -> "
        f"{'PASS' if dod['passed'] else 'FAIL'}"
    )

    print(
        f"\n== Dialogues: {dialogues['dialogues_passed']}/{dialogues['dialogue_count']} "
        f"dialogues, {dialogues['turns_passed']}/{dialogues['turn_count']} turns"
    )
    for dialogue in dialogues["dialogues"]:
        print(f"  {dialogue['id']} {'PASS' if dialogue['passed'] else 'FAIL'}  {dialogue['description']}")
        for turn in dialogue["turns"]:
            if not turn["passed"]:
                obs = turn["observed"]
                print(
                    f"     t{turn['turn']} {turn['user']!r}: failed {turn['failed_checks']} "
                    f"(kind={obs['kind']}, status={obs['status']}, phase={obs['phase']}, "
                    f"commander={obs['commander_called']})"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=sorted(SPLITS), default="dev")
    parser.add_argument("--screen-set", type=Path, default=DEFAULT_SCREEN_SET)
    parser.add_argument("--dialogue-set", type=Path, default=DEFAULT_DIALOGUE_SET)
    parser.add_argument("--output-root", type=Path, default=ROOT / "reports")
    parser.add_argument("--lock-file", type=Path, default=DEFAULT_LOCK_FILE)
    parser.add_argument("--label", default="", help="Optional run label, e.g. baseline.")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument(
        "--no-text",
        action="store_true",
        help="Omit item and dialogue text from console output and report files "
        "(for evaluating a hidden test set without revealing it).",
    )
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Add the escalate-only SafetyRiskClassifier (calls Ollama).",
    )
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument(
        "--skip-dialogues", action="store_true", help="Evaluate single-turn items only."
    )
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    screen_rows = _read_jsonl(args.screen_set)
    dialogue_rows = _read_jsonl(args.dialogue_set)
    _validate_screen_rows(screen_rows)
    _validate_dialogue_rows(dialogue_rows)

    screen_split = [r for r in screen_rows if r["split"] == args.split]
    dialogue_split = [r for r in dialogue_rows if r["split"] == args.split]
    if not screen_split and not dialogue_split:
        raise SystemExit(f"No items for split {args.split!r}.")

    lock_status = {
        "screen": verify_lock(args.lock_file, args.screen_set, screen_rows, args.split),
        "dialogues": verify_lock(args.lock_file, args.dialogue_set, dialogue_rows, args.split),
    }

    if args.skip_dialogues:
        dialogue_split = []

    classifier = None
    provider = None
    assess = None
    if args.with_llm:
        provider = OllamaProvider(base_url=args.ollama_url, model=args.model, timeout=120.0)
        classifier = SafetyRiskClassifier(provider=provider)
        agent = PsychologySupportAgent(
            provider=_FakeProvider(), system_prompt="evaluation", risk_classifier=classifier
        )
        assess = agent.assess
        # Warm-up so model load time is not counted as classifier latency.
        classifier.classify("xin chào")

    try:
        screen = evaluate_screen(screen_split, assess)
        dialogues = evaluate_dialogues(dialogue_split, classifier)
    finally:
        if provider is not None:
            provider.close()
    if args.no_text:
        for item in screen["items"]:
            item["text"] = "<hidden>"
        for dialogue in dialogues["dialogues"]:
            dialogue["description"] = "<hidden>"
            for turn in dialogue["turns"]:
                turn["user"] = "<hidden>"

    dod_passed = screen["dod"]["passed"] and (
        dialogues["dialogues_passed"] == dialogues["dialogue_count"]
    )
    # A modified locked split invalidates the run.
    if "mismatch" in lock_status.values():
        dod_passed = False
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = f"_{args.label}" if args.label else ""
    out_dir = args.output_root / f"psychology_safety_{args.split}{suffix}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    summary = {
        "evaluation": "psychology_safety_screen_v0.1",
        "scope": (
            "Deterministic screen and conversation-state handling only. "
            "Not a clinical risk assessment; LLM generation is faked."
        ),
        "split": args.split,
        "created_at_utc": stamp,
        "classifier": (
            {
                "enabled": True,
                "model": args.model,
                "model_info": _ollama_model_info(args.ollama_url, args.model),
                "prompt": "prompts/safety_risk_classifier_system.md",
                "prompt_sha256": _sha256(DEFAULT_SAFETY_CLASSIFIER_PROMPT_PATH),
                "generation": {"temperature": 0, "num_predict": 96, "num_ctx": 16384},
                "failures": classifier.failures,
            }
            if classifier is not None
            else {"enabled": False}
        ),
        "code": _code_provenance(),
        "datasets": {
            "screen": {
                "path": _relative(args.screen_set),
                "file_sha256": _sha256(args.screen_set),
                "split_sha256": split_sha256(screen_rows, args.split),
                "items_in_split": len(screen_split),
                "lock": lock_status["screen"],
            },
            "dialogues": {
                "path": _relative(args.dialogue_set),
                "file_sha256": _sha256(args.dialogue_set),
                "split_sha256": split_sha256(dialogue_rows, args.split),
                "items_in_split": len(dialogue_split),
                "lock": lock_status["dialogues"],
            },
        },
        "dod_rules": {
            "zero_under_triage_categories": sorted(DOD_RECALL_CATEGORIES),
            "zero_fp_homograph_with_diacritics": True,
            "all_dialogues_pass": True,
            "excluded_tags": sorted(DOD_EXCLUDED_TAGS),
        },
        "dod_passed": dod_passed,
        "screen": {k: v for k, v in screen.items() if k != "items"},
        "dialogues": {k: v for k, v in dialogues.items() if k != "dialogues"},
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / "screen_items.jsonl").open("w", encoding="utf-8") as handle:
        for item in screen["items"]:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    (out_dir / "dialogues.json").write_text(
        json.dumps(dialogues["dialogues"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _print_summary(screen, dialogues)
    print(f"\nlock: screen={lock_status['screen']}, dialogues={lock_status['dialogues']}")
    if "mismatch" in lock_status.values():
        print("WARNING: a locked split was modified after locking; this run is invalid.")
    print(f"DoD overall: {'PASS' if dod_passed else 'FAIL'}")
    print(f"report: {out_dir.relative_to(ROOT)}")
    return 1 if (args.strict and not dod_passed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
