from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data" / "external" / "conversation_training"
OUTPUT_ROOT = ROOT / "training" / "conversation_adapter" / "processed"

GENERAL_SYSTEM = (
    "You are a helpful, respectful conversational assistant. Respond naturally and clearly. "
    "Use the same language as the user's latest message. Keep the conversation coherent, "
    "ask only useful clarification questions, and never invent personal experiences or facts."
)

SUPPORT_SYSTEM = (
    "You are an empathetic, nonjudgmental emotional-support assistant. Listen carefully, "
    "acknowledge and reflect what the person actually said, and ask one gentle open question "
    "when it helps. Offer small, user-led, non-clinical coping steps only when appropriate. "
    "Do not diagnose, prescribe, claim human feelings or personal lived experiences, or invent facts."
)

SPLITS = ("train", "validation", "test")
ALLOWED_OASST_LANGS = {"en", "vi"}
EXCLUDED_ESCONV_STRATEGIES = {"self-disclosure", "information"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    replacements = {
        "_comma_": ",",
        "_period_": ".",
        "_question_": "?",
        "_exclamation_": "!",
        "_apostrophe_": "'",
        "_quote_": '"',
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def stable_id(source: str, source_id: str, user: str, assistant: str) -> str:
    raw = "\0".join((source, source_id, user, assistant)).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def make_sample(
    *,
    source: str,
    source_id: str,
    split: str,
    user: str,
    assistant: str,
    system: str,
    language: str,
    strategy: str | None = None,
) -> dict[str, Any] | None:
    user = clean_text(user)
    assistant = clean_text(assistant)
    if len(user) < 4 or len(assistant) < 2:
        return None
    if len(user) > 10000 or len(assistant) > 5000:
        return None
    return {
        "sample_id": stable_id(source, source_id, user, assistant),
        "source": source,
        "source_id": source_id,
        "split": split,
        "language": language,
        "strategy": strategy,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def extract_empathetic_archive(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            member_path = PurePosixPath(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe path in EmpatheticDialogues archive: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"Links are not allowed in dataset archive: {member.name}")
            target = (destination / Path(*member_path.parts)).resolve()
            if destination.resolve() not in target.parents and target != destination.resolve():
                raise ValueError(f"Archive member escapes extraction directory: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    continue
                with source, target.open("wb") as output:
                    output.write(source.read())


def locate_empathetic_splits() -> dict[str, Path]:
    source_dir = DATA_ROOT / "empathetic_dialogues"
    archive = source_dir / "empatheticdialogues.tar.gz"
    extracted = source_dir / "original"

    csv_files = list(extracted.rglob("*.csv")) if extracted.exists() else []
    if not csv_files:
        if not archive.exists() or archive.stat().st_size == 0:
            raise FileNotFoundError(f"Missing EmpatheticDialogues archive: {archive}")
        extract_empathetic_archive(archive, extracted)
        csv_files = list(extracted.rglob("*.csv"))

    result: dict[str, Path] = {}
    for split in SPLITS:
        candidates = []
        aliases = {"validation": ("valid", "validation", "dev"), "train": ("train",), "test": ("test",)}[split]
        for path in csv_files:
            stem = path.stem.casefold()
            if stem in aliases:
                candidates.append(path)
        if candidates:
            # Prefer the canonical source file over any *_fixed_commas derivative.
            result[split] = sorted(candidates, key=lambda p: ("fixed" in p.stem.casefold(), len(p.name)))[0]
    if "train" not in result or "validation" not in result or "test" not in result:
        found = [str(p.relative_to(extracted)) for p in csv_files]
        raise FileNotFoundError(
            "Could not locate train/valid/test CSV files in EmpatheticDialogues archive. "
            f"Found: {found}"
        )
    return result


def read_empathetic(split_paths: dict[str, Path]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for split, path in split_paths.items():
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"prompt", "utterance"}
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"EmpatheticDialogues file {path} is missing columns: {sorted(missing)}")
            for index, row in enumerate(reader):
                sample = make_sample(
                    source="empathetic_dialogues",
                    source_id=f"{row.get('conv_id', 'unknown')}:{row.get('utterance_idx', index)}",
                    split=split,
                    user=row.get("prompt", ""),
                    assistant=row.get("utterance", ""),
                    system=SUPPORT_SYSTEM,
                    language="en",
                )
                if sample:
                    result[split].append(sample)
    return result


def read_esconv() -> dict[str, list[dict[str, Any]]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install pyarrow first: python -m pip install pyarrow pandas") from exc

    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_dir = DATA_ROOT / "esconv"
    for split in SPLITS:
        path = source_dir / f"{split}.parquet"
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty ESConv split: {path}")
        rows = pq.read_table(path).to_pylist()
        for index, row in enumerate(rows):
            strategy = clean_text(row.get("labels", ""))
            if strategy.casefold() in EXCLUDED_ESCONV_STRATEGIES:
                continue
            metadata = row.get("metadata")
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except json.JSONDecodeError:
                    metadata = {}
            metadata = metadata if isinstance(metadata, dict) else {}
            # The dataset card describes these supporter-strategy judgements as human annotated.
            # When the row explicitly carries annotation_origin, require that value to be human.
            origin = metadata.get("annotation_origin")
            if origin and str(origin).casefold() != "human":
                continue
            sample = make_sample(
                source="esconv",
                source_id=str(metadata.get("id", f"{split}:{index}")),
                split=split,
                user=row.get("sentence1", ""),
                assistant=row.get("sentence2", ""),
                system=SUPPORT_SYSTEM,
                language="en",
                strategy=strategy or None,
            )
            if sample:
                result[split].append(sample)
    return result


def read_oasst() -> dict[str, list[dict[str, Any]]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install pyarrow first: python -m pip install pyarrow pandas") from exc

    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_dir = DATA_ROOT / "oasst1"
    for split in ("train", "validation"):
        path = source_dir / f"{split}.parquet"
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty OASST1 split: {path}")
        rows = pq.read_table(path).to_pylist()
        by_id = {str(row.get("message_id")): row for row in rows if row.get("message_id")}

        for row in rows:
            if str(row.get("role", "")).casefold() != "assistant":
                continue
            if row.get("deleted") is True or row.get("synthetic") is True:
                continue
            rank = row.get("rank")
            if rank is not None and rank != 0:
                continue
            language = str(row.get("lang") or "").casefold().split("-")[0]
            if language not in ALLOWED_OASST_LANGS:
                continue

            chain: list[dict[str, Any]] = []
            current = row
            seen: set[str] = set()
            while current is not None:
                message_id = str(current.get("message_id") or "")
                if not message_id or message_id in seen:
                    chain = []
                    break
                seen.add(message_id)
                if str(current.get("lang") or "").casefold().split("-")[0] != language:
                    chain = []
                    break
                if current.get("deleted") is True or current.get("synthetic") is True:
                    chain = []
                    break
                chain.append(current)
                parent_id = current.get("parent_id")
                current = by_id.get(str(parent_id)) if parent_id else None
            chain.reverse()
            if len(chain) < 2:
                continue

            messages: list[dict[str, str]] = [{"role": "system", "content": GENERAL_SYSTEM}]
            valid_chain = True
            expected_role = "prompter"
            for item in chain:
                source_role = str(item.get("role", "")).casefold()
                if source_role != expected_role:
                    valid_chain = False
                    break
                text = clean_text(item.get("text", ""))
                if not text:
                    valid_chain = False
                    break
                messages.append({
                    "role": "user" if source_role == "prompter" else "assistant",
                    "content": text,
                })
                expected_role = "assistant" if expected_role == "prompter" else "prompter"
            if not valid_chain or messages[-1]["role"] != "assistant":
                continue

            # Keep the latest conversation context under the training sequence budget.
            dialogue = messages[1:]
            if len(dialogue) > 9:
                dialogue = dialogue[-9:]
                while dialogue and dialogue[0]["role"] != "user":
                    dialogue = dialogue[1:]
            if not dialogue or dialogue[-1]["role"] != "assistant":
                continue
            messages = [messages[0], *dialogue]
            sample = {
                "sample_id": stable_id("oasst1", str(row.get("message_id")), "", clean_text(row.get("text", ""))),
                "source": "oasst1",
                "source_id": str(row.get("message_id")),
                "split": split,
                "language": language,
                "strategy": None,
                "messages": messages,
            }
            result[split].append(sample)
    return result


def deduplicate_and_guard_splits(data: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    seen: dict[str, str] = {}
    removed = Counter()
    # Holdout data wins over training data if exact prompt/response pairs overlap.
    for split in ("test", "validation", "train"):
        kept = []
        for item in data.get(split, []):
            content = json.dumps(item["messages"][1:], ensure_ascii=False, sort_keys=True)
            key = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if key in seen:
                removed[split] += 1
                continue
            seen[key] = split
            kept.append(item)
        data[split] = kept
    return data, dict(removed)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    temporary.replace(path)
    return count


def inspect_inputs() -> None:
    print("========== CONVERSATION DATASET INPUTS ==========")
    files = [
        DATA_ROOT / "oasst1" / "train.parquet",
        DATA_ROOT / "oasst1" / "validation.parquet",
        DATA_ROOT / "esconv" / "train.parquet",
        DATA_ROOT / "esconv" / "validation.parquet",
        DATA_ROOT / "esconv" / "test.parquet",
        DATA_ROOT / "empathetic_dialogues" / "empatheticdialogues.tar.gz",
    ]
    for path in files:
        if path.exists():
            print(f"[OK] {path.relative_to(ROOT)} | {path.stat().st_size / 1024**2:.2f} MB")
        else:
            print(f"[MISSING] {path.relative_to(ROOT)}")
    for relative in (
        "licenses/OASST1_LICENSE",
        "licenses/EMPATHETIC_DIALOGUES_LICENSE",
        "licenses/ESCONV_README.md",
        "licenses/ESCONV_PROVENANCE.json",
    ):
        path = DATA_ROOT / relative
        if path.exists() and path.stat().st_size > 0:
            print(f"[LICENSE/METADATA OK] {relative} | {path.stat().st_size} bytes")
        else:
            print(f"[WARNING: EMPTY OR MISSING] {relative}")


def prepare() -> None:
    empathetic_paths = locate_empathetic_splits()
    data: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for source_data in (read_oasst(), read_empathetic(empathetic_paths), read_esconv()):
        for split, rows in source_data.items():
            data[split].extend(rows)

    data, duplicates_removed = deduplicate_and_guard_splits(data)
    for split in SPLITS:
        random.Random(3407 + SPLITS.index(split)).shuffle(data[split])

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    counts: dict[str, Any] = {}
    for split in SPLITS:
        source_counts = Counter(row["source"] for row in data[split])
        language_counts = Counter(row["language"] for row in data[split])
        strategy_counts = Counter(row["strategy"] for row in data[split] if row.get("strategy"))
        output_path = OUTPUT_ROOT / f"{split}.jsonl"
        total = write_jsonl(output_path, data[split])
        counts[split] = {
            "total": total,
            "by_source": dict(source_counts),
            "by_language": dict(language_counts),
            "by_esconv_strategy": dict(strategy_counts),
            "output_sha256": sha256_file(output_path),
        }

    source_files = [
        DATA_ROOT / "oasst1" / "train.parquet",
        DATA_ROOT / "oasst1" / "validation.parquet",
        DATA_ROOT / "esconv" / "train.parquet",
        DATA_ROOT / "esconv" / "validation.parquet",
        DATA_ROOT / "esconv" / "test.parquet",
        DATA_ROOT / "empathetic_dialogues" / "empatheticdialogues.tar.gz",
        *empathetic_paths.values(),
    ]
    source_hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in source_files if path.exists() and path.is_file()
    }
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Conversation-style and emotional-support SFT. Raw source datasets are not modified.",
        "source_datasets": {
            "oasst1": {"url": "https://huggingface.co/datasets/OpenAssistant/oasst1", "license": "Apache-2.0", "filter": "English and Vietnamese only; removed deleted/synthetic rows; retained rank 0 or unranked assistant replies."},
            "empathetic_dialogues": {"url": "https://huggingface.co/datasets/facebook/empathetic_dialogues", "license": "CC-BY-NC-4.0", "filter": "Original train/validation/test CSV splits; prompt-to-utterance pairs."},
            "esconv": {"url": "https://huggingface.co/datasets/tasksource/esconv", "license": "CC-BY-NC-4.0", "filter": "Native train/validation/test splits; human annotated source rows; excluded Self-disclosure and Information strategies."},
        },
        "source_sha256": source_hashes,
        "duplicates_removed_by_split": duplicates_removed,
        "splits": counts,
        "training_notice": "Do not train on test.jsonl. CC-BY-NC sources restrict use to non-commercial purposes unless separate permission is obtained.",
    }
    manifest_path = OUTPUT_ROOT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("========== PREPARED CONVERSATION DATA ==========")
    for split in SPLITS:
        item = counts[split]
        print(f"{split.upper()}: {item['total']:,}")
        print("  SOURCES:", item["by_source"])
        print("  LANGUAGES:", item["by_language"])
    print("DUPLICATES REMOVED:", duplicates_removed)
    print("OUTPUT:", OUTPUT_ROOT.relative_to(ROOT))
    print("MANIFEST:", manifest_path.relative_to(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare sourced conversation SFT data; does not generate synthetic conversations.")
    parser.add_argument("--inspect", action="store_true", help="Check source file presence and sizes only.")
    parser.add_argument("--prepare", action="store_true", help="Prepare train/validation/test JSONL using source records only.")
    args = parser.parse_args()
    if not args.inspect and not args.prepare:
        parser.error("Choose --inspect or --prepare.")
    if args.inspect:
        inspect_inputs()
    if args.prepare:
        prepare()


if __name__ == "__main__":
    main()
