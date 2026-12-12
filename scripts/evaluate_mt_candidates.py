"""EN->VI translation bake-off: Hunyuan-MT-7B (current, via Ollama) against
smaller dedicated translation models (PROGRESS section 22, step 4b; user
request 2026-12-12). Systems: ``hunyuan``, ``ollama:<model>`` (run through
services/medical_translator exactly as in production) or a CTranslate2 key of
CANDIDATES (the 2026-12-12 run; those models were rejected and deleted).

Sets
- medev: N random English sentences of the MedEV test split with their human
  Vietnamese reference (LREC-COLING 2024; research use only, never committed).
  Scored with sacreBLEU and chrF.
- bakeoff50: the 50 corpus sentences of reports/mt_bakeoff_20261202.
- claims (optional, --claims FILE): English claim quotes from an
  evaluate_rag_stages answers file.

No reference exists for the last two sets, so only deterministic checks run
there: numbers kept, no Han characters, glossary terms (services/
medical_translator.GLOSSARY), untranslated English words, length ratio.
No LLM judges anything.

Translations go to data/local/mt_candidates/ (git-ignored); the report under
reports/mt_candidates/ holds numbers only.

    $env:PYTHONPATH = "src"; $env:HF_HOME = "data/local/hf_cache"
    python scripts/evaluate_mt_candidates.py [--medev-n 200] [--claims <answers.jsonl>] [--device cpu] [--systems hunyuan,ollama:<model>]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "data" / "local" / "translation_models"
MEDEV_GLOB = "data/local/hf_cache/hub/datasets--nhuvo--MedEV/snapshots/*/test.{lang}.new.txt"
BAKEOFF = ROOT / "reports" / "mt_bakeoff_20261202" / "items.jsonl"

CANDIDATES = {
    "envit5": "VietAI/envit5-translation",
    "vinai_en2vi_v2": "vinai/vinai-translate-en2vi-v2",
    "opus_en_vi": "Helsinki-NLP/opus-mt-en-vi",
}

_HAN = re.compile(r"[㐀-鿿豈-﫿]")
_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_ASCII_WORD = re.compile(r"\b[a-z]{4,}\b")
# Vietnamese words written without diacritics that are also plain ASCII.
_VI_ASCII = {"trong", "theo", "hoang", "khong", "nhung", "thanh", "trinh", "thong", "nhanh", "chinh", "trung"}


class Ct2Translator:
    """One CTranslate2 model with its Hugging Face tokenizer."""

    def __init__(self, key: str, device: str) -> None:
        import ctranslate2
        from transformers import AutoTokenizer

        self.key = key
        repo = CANDIDATES[key]
        self.tok = AutoTokenizer.from_pretrained(repo, **({"src_lang": "en_XX"} if key.startswith("vinai") else {}))
        compute = "int8_float16" if device == "cuda" else "int8"
        self.model = ctranslate2.Translator(str(MODELS_DIR / f"{key}-ct2-int8f16"), device=device,
                                            compute_type=compute, inter_threads=1, intra_threads=8)

    def _source(self, text: str) -> list[str]:
        if self.key == "envit5":
            text = "en: " + text
        elif self.key == "opus_en_vi":
            text = ">>vie<< " + text
        return self.tok.convert_ids_to_tokens(self.tok.encode(text, truncation=True, max_length=512))

    def translate(self, text: str) -> str:
        prefix = [["vi_VN"]] if self.key.startswith("vinai") else None
        res = self.model.translate_batch([self._source(text)], target_prefix=prefix, beam_size=4,
                                         max_decoding_length=512)
        tokens = [t for t in res[0].hypotheses[0] if t != "vi_VN"]
        out = self.tok.decode(self.tok.convert_tokens_to_ids(tokens), skip_special_tokens=True).strip()
        return re.sub(r"^vi:\s*", "", out)


def checks(src: str, out: str | None) -> dict:
    from ai_healthcare.services.medical_translator import GLOSSARY, glossary_violations

    if not out:
        return {"empty": True}
    missing = sorted(set(_NUM.findall(src)) - set(_NUM.findall(out)))
    words = out.lower().split()
    english = [w for w in _ASCII_WORD.findall(out.lower()) if w not in _VI_ASCII and w in src.lower()]
    ratio = len(out) / max(1, len(src))
    return {
        "empty": False,
        "numbers_missing": len(missing),
        "han": bool(_HAN.search(out)),
        "glossary_violations": len(glossary_violations(src, out, GLOSSARY)),
        "english_words": len(english),
        "english_share": round(len(english) / max(1, len(words)), 3),
        "length_ratio": round(ratio, 2),
        "length_suspect": ratio < 0.6 or ratio > 2.5,
    }


def gpu_used_mb() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def ollama_ps(model: str) -> dict | None:
    import httpx

    try:
        for m in httpx.get("http://127.0.0.1:11434/api/ps", timeout=10).json().get("models", []):
            if m.get("name") == model:
                return {"size_gb": round(m["size"] / 1e9, 2), "vram_gb": round(m["size_vram"] / 1e9, 2)}
    except Exception:  # noqa: BLE001
        return None
    return None


def load_sets(args: argparse.Namespace) -> dict[str, list[dict]]:
    sets: dict[str, list[dict]] = {}
    en_path = next(ROOT.glob(MEDEV_GLOB.format(lang="en")))
    vi_path = next(ROOT.glob(MEDEV_GLOB.format(lang="vi")))
    pairs = [(e.strip(), v.strip()) for e, v in zip(en_path.read_text(encoding="utf-8").splitlines(),
                                                    vi_path.read_text(encoding="utf-8").splitlines())
             if 30 <= len(e.strip()) <= 400]
    rng = random.Random(20261212)
    sets["medev"] = [{"id": f"medev-{i}", "en": e, "ref": v} for i, (e, v) in enumerate(rng.sample(pairs, args.medev_n))]
    sets["bakeoff50"] = [{"id": f"bk-{d['i']}", "en": d["en"], "prev_hunyuan_label": d.get("hunyuan_label")}
                         for d in map(json.loads, BAKEOFF.read_text(encoding="utf-8").splitlines())]
    if args.claims:
        seen: dict[str, None] = {}
        for line in Path(args.claims).read_text(encoding="utf-8").splitlines():
            for c in json.loads(line).get("claims", []):
                if c.get("en"):
                    seen.setdefault(c["en"].strip(), None)
        sets["claims"] = [{"id": f"cl-{i}", "en": e} for i, e in enumerate(seen)]
    return sets


def run_system(name: str, translate, sets: dict[str, list[dict]], outputs: dict) -> dict:
    seconds: list[float] = []
    failures = 0
    for set_name, items in sets.items():
        for item in items:
            start = time.perf_counter()
            try:
                out = translate(item["en"])
            except Exception as exc:  # noqa: BLE001
                out, failures = None, failures + 1
                print(f"  {name} {item['id']} failed: {type(exc).__name__}", flush=True)
            seconds.append(time.perf_counter() - start)
            outputs.setdefault(item["id"], {"set": set_name, "en": item["en"], **({"ref": item["ref"]} if "ref" in item else {})})[name] = out
        print(f"  {name} {set_name}: {len(items)} done", flush=True)
    return {"median_sec": round(statistics.median(seconds), 3), "mean_sec": round(statistics.fmean(seconds), 3),
            "failures": failures}


def summarize(systems: list[str], outputs: dict) -> dict:
    import sacrebleu

    summary: dict = {}
    for set_name in sorted({o["set"] for o in outputs.values()}):
        rows = [o for o in outputs.values() if o["set"] == set_name]
        per: dict = {}
        for s in systems:
            cs = [checks(r["en"], r.get(s)) for r in rows]
            ok = [c for c in cs if not c["empty"]]
            entry = {
                "n": len(rows),
                "empty": sum(c["empty"] for c in cs),
                "numbers_missing_items": sum(c["numbers_missing"] > 0 for c in ok),
                "han_items": sum(c["han"] for c in ok),
                "glossary_violation_items": sum(c["glossary_violations"] > 0 for c in ok),
                "english_left_items": sum(c["english_words"] >= 2 for c in ok),
                "length_suspect_items": sum(c["length_suspect"] for c in ok),
            }
            if set_name == "medev":
                hyps = [r.get(s) or "" for r in rows]
                refs = [[r["ref"] for r in rows]]
                entry["bleu"] = round(sacrebleu.corpus_bleu(hyps, refs).score, 2)
                entry["chrf"] = round(sacrebleu.corpus_chrf(hyps, refs).score, 2)
            per[s] = entry
        summary[set_name] = per
    return summary


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--medev-n", type=int, default=200)
    parser.add_argument("--claims", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--systems", default="hunyuan," + ",".join(CANDIDATES))
    parser.add_argument("--label", default="run")
    args = parser.parse_args()

    sets = load_sets(args)
    systems = args.systems.split(",")
    outputs: dict = {}
    meta: dict = {}
    for name in systems:
        print(f"== {name}", flush=True)
        if name == "hunyuan" or name.startswith("ollama:"):
            # Same path as production: MedicalTranslator (prompt, glossary retry, cleaning).
            from ai_healthcare.services.medical_translator import DEFAULT_TRANSLATOR_MODEL, MedicalTranslator

            model_name = DEFAULT_TRANSLATOR_MODEL if name == "hunyuan" else name.split(":", 1)[1]
            tr = MedicalTranslator(model=model_name)
            tr.translate("Warm-up sentence.")
            meta[name] = run_system(name, lambda t: tr.translate(t).text, sets, outputs)
            meta[name]["model"] = model_name
            meta[name]["ollama_ps"] = ollama_ps(model_name)
            tr.close()
            continue
        before = gpu_used_mb()
        model = Ct2Translator(name, args.device)
        loaded = gpu_used_mb()
        model.translate("Warm-up sentence.")
        meta[name] = run_system(name, model.translate, sets, outputs)
        meta[name]["device"] = args.device
        meta[name]["vram_mb_after_load"] = (loaded - before) if (before is not None and loaded is not None
                                                                 and args.device == "cuda") else None
        meta[name]["vram_mb_peak_after_run"] = (gpu_used_mb() - before) if (before is not None
                                                                            and args.device == "cuda") else None
        del model

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "data" / "local" / "mt_candidates"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{stamp}_{args.label}.jsonl"
    with out_file.open("w", encoding="utf-8") as fh:
        for key, row in outputs.items():
            fh.write(json.dumps({"id": key, **row}, ensure_ascii=False) + "\n")
    report = {"label": args.label, "device": args.device, "medev_n": args.medev_n, "systems": meta,
              "summary": summarize(systems, outputs), "translations": str(out_file)}
    rep_dir = ROOT / "reports" / "mt_candidates" / f"{stamp}_{args.label}"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
