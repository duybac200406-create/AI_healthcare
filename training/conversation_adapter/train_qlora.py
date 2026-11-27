from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "training" / "conversation_adapter" / "processed"
DEFAULT_MODEL = "unsloth/Qwen3-8B-unsloth-bnb-4bit"
DEFAULT_OUTPUT = ROOT / "models" / "conversation_adapter"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing prepared dataset: {path}. Run prepare_dataset.py --prepare first.")
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) < 3:
                continue
            if messages[0].get("role") != "system" or messages[-1].get("role") != "assistant":
                continue
            if not any(item.get("role") == "user" for item in messages):
                continue
            rows.append(row)
    if not rows:
        raise ValueError(f"No usable samples in {path}")
    return rows


def stratified_sample(rows: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    if limit <= 0 or len(rows) <= limit:
        return list(rows)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        # Keep the small original Vietnamese OASST subset represented instead
        # of allowing the English majority to consume the whole OASST quota.
        key = f"{row.get('source', 'unknown')}|{row.get('language', 'unknown')}"
        groups[key].append(row)
    rng = random.Random(seed)
    names = sorted(groups)
    base_quota = limit // len(names)
    remainder = limit % len(names)
    selected: list[dict[str, Any]] = []
    unused: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        group = groups[name]
        rng.shuffle(group)
        quota = base_quota + (1 if index < remainder else 0)
        selected.extend(group[:quota])
        unused.extend(group[quota:])
    if len(selected) < limit:
        rng.shuffle(unused)
        selected.extend(unused[: limit - len(selected)])
    rng.shuffle(selected)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for the conversation response adapter.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-train-examples", type=int, default=16000)
    parser.add_argument("--max-eval-examples", type=int, default=2000)
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--export-gguf", action="store_true", help="Also export a Q4_K_M GGUF after training for Ollama.")
    args = parser.parse_args()

    if args.max_train_examples < 1 or args.max_eval_examples < 1:
        parser.error("Example limits must be positive.")
    if args.max_seq_length < 256:
        parser.error("max-seq-length must be at least 256.")

    # Import Unsloth before Transformers/TRL so its kernels and patches are registered first.
    try:
        from unsloth import FastLanguageModel, is_bfloat16_supported
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are missing. Install CUDA-enabled PyTorch first, then Unsloth and TRL. "
            "See training/conversation_adapter/README.md."
        ) from exc

    train_rows = stratified_sample(
        read_jsonl(PROCESSED / "train.jsonl"), args.max_train_examples, 3407
    )
    eval_rows = stratified_sample(
        read_jsonl(PROCESSED / "validation.jsonl"), args.max_eval_examples, 3408
    )

    train_dataset = Dataset.from_list([{"messages": row["messages"]} for row in train_rows])
    eval_dataset = Dataset.from_list([{"messages": row["messages"]} for row in eval_rows])

    args.output.mkdir(parents=True, exist_ok=True)
    print("MODEL:", args.model)
    print("TRAIN SAMPLES:", len(train_dataset))
    print("VALIDATION SAMPLES:", len(eval_dataset))
    print("TRAIN SOURCE MIX:", {name: sum(row["source"] == name for row in train_rows) for name in sorted({row['source'] for row in train_rows})})
    print("MAX SEQUENCE LENGTH:", args.max_seq_length)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )

    training_args = SFTConfig(
        output_dir=str(args.output / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.learning_rate,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        weight_decay=0.01,
        max_grad_norm=0.3,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=250,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        max_length=args.max_seq_length,
        packing=False,
        assistant_only_loss=True,
        dataset_num_proc=1,
        dataloader_num_workers=0,
        report_to="none",
        seed=3407,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    result = trainer.train()
    adapter_dir = args.output / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    metrics = dict(result.metrics)
    try:
        metrics.update(trainer.evaluate())
    except Exception:
        pass
    (args.output / "training_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output / "training_config.json").write_text(
        json.dumps({
            "base_model": args.model,
            "max_train_examples": len(train_dataset),
            "max_eval_examples": len(eval_dataset),
            "max_seq_length": args.max_seq_length,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "lora_r": 16,
            "lora_alpha": 16,
            "assistant_only_loss": True,
            "seed": 3407,
        }, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("ADAPTER SAVED:", adapter_dir)
    print("METRICS SAVED:", args.output / "training_metrics.json")

    if args.export_gguf:
        gguf_dir = args.output / "gguf"
        gguf_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained_gguf(
            str(gguf_dir), tokenizer, quantization_method="q4_k_m"
        )
        print("GGUF EXPORT:", gguf_dir)


if __name__ == "__main__":
    main()
