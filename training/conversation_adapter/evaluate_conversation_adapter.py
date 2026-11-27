from __future__ import annotations

import argparse
import gc
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_MODEL = "unsloth/Qwen3-8B-unsloth-bnb-4bit"
DEFAULT_ADAPTER = ROOT / "training" / "outputs" / "qwen3_8b_conversation_qlora" / "adapter"
DEFAULT_DATA_DIR = ROOT / "training" / "conversation_adapter" / "processed"
DEFAULT_OUTPUT = ROOT / "training" / "outputs" / "conversation_adapter_evaluation" / "comparison.json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
            messages = row.get("messages")
            if isinstance(messages, list) and len(messages) >= 3 and messages[-1].get("role") == "assistant":
                rows.append(row)
    return rows


def select_evaluation_rows(data_dir: Path, english_per_source: int, max_vietnamese: int) -> list[dict[str, Any]]:
    test_rows = read_jsonl(data_dir / "test.jsonl")
    validation_rows = read_jsonl(data_dir / "validation.jsonl")
    rng = random.Random(3409)

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in test_rows:
        if str(row.get("language", "")).casefold() == "en":
            by_source[str(row.get("source", "unknown"))].append(row)

    selected: list[dict[str, Any]] = []
    for source in ("empathetic_dialogues", "esconv"):
        group = by_source.get(source, [])[:]
        rng.shuffle(group)
        if len(group) < english_per_source:
            raise ValueError(f"Not enough held-out English test rows for {source}: {len(group)}")
        selected.extend(group[:english_per_source])

    vietnamese = [
        row for row in validation_rows
        if str(row.get("language", "")).casefold() == "vi"
        and row.get("messages")
        and row["messages"][-1].get("role") == "assistant"
    ]
    rng.shuffle(vietnamese)
    selected.extend(vietnamese[:max_vietnamese])
    return selected


def generate_one(model: Any, tokenizer: Any, messages: list[dict[str, str]], max_new_tokens: int) -> str:
    import torch

    prompt_messages = messages[:-1]  # Keep the held-out assistant reply out of the prompt.
    encoded = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
    )
    if isinstance(encoded, dict):
        input_ids = encoded["input_ids"]
    else:
        input_ids = encoded
    device = model.get_input_embeddings().weight.device
    input_ids = input_ids.to(device)
    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    new_tokens = generated[0, input_ids.shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def run_variant(
    model_name: str,
    rows: list[dict[str, Any]],
    label: str,
    max_new_tokens: int,
) -> list[str]:
    import torch
    from unsloth import FastLanguageModel

    print(f"\n===== LOADING {label.upper()} =====", flush=True)
    started = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=1024,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    model.eval()
    print(f"{label} loaded in {time.perf_counter() - started:.1f}s", flush=True)

    outputs: list[str] = []
    for index, row in enumerate(rows, start=1):
        answer = generate_one(model, tokenizer, row["messages"], max_new_tokens)
        outputs.append(answer)
        print(f"[{label}] {index}/{len(rows)} | {row.get('source')} | {row.get('language')}", flush=True)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Side-by-side qualitative comparison of Qwen3-8B baseline and its conversation adapter."
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--english-per-source", type=int, default=2)
    parser.add_argument("--max-vietnamese", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    if args.english_per_source < 1 or args.max_vietnamese < 0 or args.max_new_tokens < 16:
        parser.error("Use english-per-source >= 1, max-vietnamese >= 0 and max-new-tokens >= 16.")
    if not (args.adapter / "adapter_config.json").exists():
        raise FileNotFoundError(f"Adapter config not found: {args.adapter / 'adapter_config.json'}")

    rows = select_evaluation_rows(args.data_dir, args.english_per_source, args.max_vietnamese)
    if not rows:
        raise ValueError("No evaluation rows were selected.")

    print("EVALUATION ROWS:", len(rows))
    print("SOURCES:", {source: sum(row.get("source") == source for row in rows) for source in sorted({row.get('source') for row in rows})})
    print("LANGUAGES:", {language: sum(row.get("language") == language for row in rows) for language in sorted({row.get('language') for row in rows})})
    print("NOTE: English rows come from held-out test.jsonl; Vietnamese rows come only from the available held-out validation samples.")

    base_outputs = run_variant(args.base_model, rows, "baseline", args.max_new_tokens)
    adapter_outputs = run_variant(str(args.adapter.resolve()), rows, "adapter", args.max_new_tokens)

    results = []
    for row, baseline, adapted in zip(rows, base_outputs, adapter_outputs):
        results.append({
            "sample_id": row.get("sample_id"),
            "source": row.get("source"),
            "language": row.get("language"),
            "prompt_messages": row["messages"][:-1],
            "reference_answer": row["messages"][-1].get("content", ""),
            "baseline_answer": baseline,
            "adapter_answer": adapted,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nCOMPARISON SAVED:", args.output)
    print("TOTAL COMPARED:", len(results))
    print("Review baseline_answer vs adapter_answer; this is a small qualitative comparison, not a statistical benchmark.")


if __name__ == "__main__":
    main()
