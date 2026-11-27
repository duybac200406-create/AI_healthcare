# Conversation Adapter Training

This is the single maintained preparation and QLoRA training pipeline for the AI Healthcare Assistant conversational response model. It does not create synthetic conversations and does not replace the medication, symptom, or medical-evidence stores.

## Sources and intended use

| Source | Role | License | Handling |
|---|---|---|---|
| OpenAssistant OASST1 | General multi-turn assistant conversations | Apache-2.0 | Keep English and Vietnamese only; exclude deleted/synthetic messages; retain top-ranked (`rank=0`) or unranked assistant replies |
| EmpatheticDialogues | Empathetic listening and emotional responses | CC-BY-NC-4.0 | Preserve the original train/validation/test files; use the source prompt and utterance pair |
| ESConv (`tasksource/esconv`) | Emotional-support strategies | CC-BY-NC-4.0 | Preserve native splits and human-annotated responses; exclude `Self-disclosure` and `Information` strategies |

The two CC-BY-NC-4.0 sources are non-commercial. Keep their attribution and do not use the resulting adapter commercially without confirming the applicable permissions. The raw datasets remain unchanged under `data/external`.

## 1. Fix the two empty ESConv metadata files

The previous download created zero-byte README/provenance files. They are not training data, but provenance should not be empty. From the project root, run:

```powershell
$meta = "data\external\conversation_training\licenses"
New-Item -ItemType Directory -Force $meta | Out-Null

curl.exe -fL --retry 3 `
  "https://huggingface.co/datasets/tasksource/esconv/resolve/main/README.md" `
  -o (Join-Path $meta "ESCONV_README.md")

curl.exe -fL --retry 3 `
  "https://huggingface.co/datasets/tasksource/esconv/resolve/main/provenance.json" `
  -o (Join-Path $meta "ESCONV_PROVENANCE.json")

if ((Get-Item (Join-Path $meta "ESCONV_README.md")).Length -eq 0) { throw "ESConv README is empty." }
if ((Get-Item (Join-Path $meta "ESCONV_PROVENANCE.json")).Length -eq 0) { throw "ESConv provenance is empty." }
```

## 2. Prepare source-preserving conversation examples

Use the existing project virtual environment. Install only the lightweight data-reading dependencies:

```powershell
python -m pip install -r .\training\conversation_adapter\requirements-data.txt
$env:PYTHONPATH = "src"
python .\training\conversation_adapter\prepare_dataset.py --inspect
python .\training\conversation_adapter\prepare_dataset.py --prepare
```

The script extracts the EmpatheticDialogues archive safely, reads the OASST1 and ESConv Parquet splits, and writes:

```text
training/conversation_adapter/processed/
  train.jsonl
  validation.jsonl
  test.jsonl
  manifest.json
```

Only source text is restructured into `messages`. No new conversation text is generated. The manifest records source-file SHA-256 hashes, source counts, languages, strategies, duplicate removals and output hashes. Test examples are never copied into train or validation.

## 3. Prepare a separate Windows training environment

Do not install PyTorch/Unsloth into the main project `.venv`; keep GPU training dependencies isolated. First inspect the driver:

```powershell
nvidia-smi
```

Create a separate Python 3.12 environment:

```powershell
py -3.12 -m venv .\training\.venv
.\training\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the CUDA-enabled PyTorch wheel that matches the CUDA version shown by `nvidia-smi` using the selector at https://pytorch.org/get-started/locally/ . Then:

```powershell
python -m pip install -r .\training\conversation_adapter\requirements-training.txt
```

Check CUDA before training:

```powershell
python -c "import torch; print('torch', torch.__version__); print('cuda_available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
```

Do not launch training unless `cuda_available` is `True` and the detected GPU is the RTX 3060.

## 4. Train Qwen3-8B with QLoRA

The base model is `unsloth/Qwen3-8B-unsloth-bnb-4bit`, not the Ollama GGUF file. The default is a source-balanced subset of up to 16,000 training examples, up to 2,000 validation examples, sequence length 1,024, batch size 1 and gradient accumulation 8. Assistant-only loss ensures the model learns responses rather than copying user messages. The test split is not read by the trainer.

```powershell
python .\training\conversation_adapter\train_qlora.py
```

The output is saved under `models/conversation_adapter/adapter`, with checkpoints, metrics and a training configuration. Increase `--max-train-examples` only if VRAM, RAM and deadline allow.

To also export a Q4_K_M GGUF for a later Ollama deployment (this can take additional time and disk space):

```powershell
python .\training\conversation_adapter\train_qlora.py --export-gguf
```

## Important deployment boundary

The adapter is for conversational style and emotional-support language. It must not replace Commander JSON routing, the structured medication retrieval path, the Symptom extraction contract, Medical RAG retrieval, EHR provenance or safety checks. Factual claims and citations must continue to come from the specialist agents and their source records. The adapter is not considered deployable until a held-out test review confirms it does not degrade Vietnamese response language, citation preservation or medical safety.
