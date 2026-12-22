"""English -> Vietnamese medical translation with Hunyuan-MT-7B (via Ollama).

Pipeline decision 2026-12-03 (bake-off reports/mt_bakeoff_20261202: Hunyuan
43/50 sentences fully correct vs qwen3:8b 37/50): the generator writes claims
in English, this translator renders them in Vietnamese, and the existing
guards then check the Vietnamese text exactly as before.

Hunyuan's observed failure modes are handled deterministically:
- an invented parenthetical gloss ("fibro fog (viêm màng hoạt dịch)") is
  removed when the English source has no parenthesis;
- a glossary term that the output renders differently triggers one retry with
  the expected terms stated; if still wrong the segment is reported as failed
  (None) so the caller drops it instead of showing a wrong term.

Licence: Tencent Hunyuan Community License (accepted by the user 2026-12-02).
Section 5b forbids using its outputs to improve other models: never train on
the translations produced here.

Privacy: like OllamaProvider, no logging and no content in error messages.
"""

from __future__ import annotations

import re
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import httpx

from ai_healthcare.services import call_trace

DEFAULT_TRANSLATOR_MODEL = "hf.co/mradermacher/Hunyuan-MT-7B-GGUF:Q4_K_M"
_PROMPT = "Translate the following segment into Vietnamese, without additional explanation.\n\n{text}"
# Terminology hint: of three phrasings tried on the bake-off failures, only
# this one gave the expected term without extra text (3/3 samples).
_PROMPT_WITH_TERMS = (
    "Refer to the following translation: {terms}.\n"
    "Translate the following segment into Vietnamese, without additional explanation.\n\n{text}"
)
# Sampling recommended by the model card; measured in the bake-off.
_OPTIONS = {"temperature": 0.7, "top_p": 0.6, "top_k": 20, "repeat_penalty": 1.05}

# English term -> accepted Vietnamese renderings (lower case, accents kept).
# Seeded from the bake-off errors; extend only with terms seen to fail.
GLOSSARY: dict[str, tuple[str, ...]] = {
    "pulmonary embolism": ("thuyên tắc phổi", "tắc mạch phổi"),
    "hemorrhoids": ("trĩ",),  # smoke 2026-12-03: subject became "táo bón"
    "compression stockings": ("tất áp lực", "vớ áp lực", "tất nén", "vớ nén", "vớ y khoa", "tất y khoa"),
    "deep vein thrombosis": ("huyết khối tĩnh mạch sâu",),
    "spleen": ("lách",),
    "gallbladder": ("túi mật",),
    "aneurysm": ("phình động mạch", "phình mạch"),
    "tinnitus": ("ù tai",),
    "sedative": ("an thần",),
    "sedatives": ("an thần",),
    "risk factor": ("yếu tố nguy cơ",),
    "risk factors": ("yếu tố nguy cơ",),
    # Symptom round 5 (2026-12-08): terms mistranslated in dev4/dev5 and blind v6.
    "palpitations": ("hồi hộp", "đánh trống ngực", "tim đập nhanh"),  # was "đau thắt ngực", "đau tim"
    "vertigo": ("chóng mặt",),  # was "say xỉn"
    "lozenges": ("viên ngậm",),  # was "kẹo cao su"
    "gas": ("hơi", "khí"),  # was "nhiên liệu"
    "flare": ("bùng phát", "đợt cấp"),  # was "cơn phát ban"
    "cabbage": ("bắp cải",),  # was "cà rốt"
    "needle-like": ("hình kim",),  # was "kim loại"
    # Cache repair (contract translation_cache_repair_contract_v1, 2026-12-15):
    # diseases replaced by other diseases in the offline cache. Upper-case keys
    # are abbreviations, matched case-sensitively; the abbreviation itself is
    # also accepted. Ambiguous ones (BPD, SCA, MI, RA, CHD) are left out.
    "thalassemia": ("thalassemia", "tan máu bẩm sinh", "thiếu máu địa trung hải"),  # was "hồng cầu hình liềm"
    "thalassemias": ("thalassemia", "tan máu bẩm sinh", "thiếu máu địa trung hải"),
    "sickle cell": ("hồng cầu hình liềm",),
    "polycythemia vera": ("đa hồng cầu",),  # was "tăng tiểu cầu"
    "infective endocarditis": ("viêm nội tâm mạc",),  # was "nhiễm trùng huyết"
    "hypersensitivity pneumonitis": ("viêm phổi quá mẫn", "viêm phổi do quá mẫn"),
    "bronchopulmonary dysplasia": ("loạn sản phế quản phổi",),
    "cystic fibrosis": ("xơ nang",),  # was "viêm phổi"
    "sudden cardiac arrest": ("ngừng tim",),  # was "đau tim"
    "polymyalgia rheumatica": ("đau đa cơ dạng thấp", "đau đa cơ do thấp"),  # was "viêm khớp dạng thấp"
    "microvascular disease": ("vi mạch",),  # was "xơ vữa động mạch vành"
    "SCD": ("hồng cầu hình liềm", "scd"),  # was "thalassemia"
    "IE": ("viêm nội tâm mạc", "ie"),  # was "nhiễm trùng huyết"
    "HP": ("viêm phổi quá mẫn", "viêm phổi do quá mẫn", "hp"),  # was "viêm dạ dày"
    "PV": ("đa hồng cầu", "pv"),  # was "tăng tiểu cầu", "tăng áp động mạch phổi"
    "MVD": ("vi mạch", "mvd"),  # was "xơ vữa động mạch vành"
    "COPD": ("phổi tắc nghẽn mạn tính", "phổi tắc nghẽn mãn tính", "copd"),  # was "hen suyễn"
    "PE": ("thuyên tắc phổi", "tắc mạch phổi", "pe"),  # was "huyết khối tĩnh mạch sâu"
    # Demo rerun 2026-12-22: 4 of 7 cached "appendix" segments read "túi mật".
    "appendix": ("ruột thừa",),
}


class MedicalTranslatorError(RuntimeError):
    """The translation service could not be reached or answered badly."""


@dataclass(frozen=True)
class Translation:
    source: str
    text: str | None  # None: rejected (glossary term still wrong after retry)
    retried: bool = False


class MedicalTranslator:
    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = DEFAULT_TRANSLATOR_MODEL,
        num_ctx: int = 4096,
        num_predict: int = 512,
        timeout: float = 180.0,
        keep_alive: str | None = None,
        client: httpx.Client | None = None,
        glossary: dict[str, tuple[str, ...]] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.keep_alive = keep_alive
        self._glossary = GLOSSARY if glossary is None else glossary
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=timeout)

    def translate(self, text: str) -> Translation:
        source = text.strip()
        if not source:
            return Translation(source=text, text="")
        out = clean_translation(source, self._call(_PROMPT.format(text=source)))
        if _runaway(source, out):
            return Translation(source=source, text=None)
        missing = glossary_violations(source, out, self._glossary)
        if not missing:
            return Translation(source=source, text=out)
        terms = "; ".join(f"{en} translates to {self._glossary[en][0]}" for en in missing)
        out = clean_translation(source, self._call(_PROMPT_WITH_TERMS.format(terms=terms, text=source)))
        if _runaway(source, out) or glossary_violations(source, out, self._glossary):
            return Translation(source=source, text=None, retried=True)
        return Translation(source=source, text=out, retried=True)

    def translate_many(self, texts: Sequence[str]) -> list[Translation]:
        cache: dict[str, Translation] = {}
        results = []
        for text in texts:
            key = text.strip()
            if key not in cache:
                cache[key] = self.translate(text)
            results.append(cache[key])
        return results

    def _call(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {**_OPTIONS, "num_ctx": self.num_ctx, "num_predict": self.num_predict},
        }
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive
        for attempt in range(3):
            try:
                response = call_trace.timed_post(self._client, f"{self.base_url}/api/chat", payload,
                                                  endpoint="chat", attempt=attempt + 1)
            except httpx.HTTPError as exc:
                raise MedicalTranslatorError(f"translator unreachable: {type(exc).__name__}") from exc
            if response.status_code >= 500 and attempt < 2:
                time.sleep(3 * (attempt + 1))  # model reload after a GPU swap
                continue
            break
        if response.status_code >= 400:
            raise MedicalTranslatorError(f"translator returned HTTP {response.status_code}")
        try:
            content = response.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise MedicalTranslatorError("translator response malformed") from exc
        if not isinstance(content, str) or not content.strip():
            raise MedicalTranslatorError("translator returned empty text")
        return content

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


_EMERGENCY_US = re.compile(r"(?<![\d-])(911|9-1-1)(?![\d-])")


def _runaway(source: str, output: str) -> bool:
    """Output far longer than the source: repetition or added explanation."""
    return len(output) > 2.5 * len(source) + 40


_PAREN = re.compile(r"\s*[(（][^()（）]*[)）]")


def clean_translation(source: str, output: str) -> str:
    """Normalise the output and remove glosses the source does not contain."""
    text = unicodedata.normalize("NFC", output).strip()
    # Some outputs echo a label or wrap the result in quotes.
    text = text.replace("**", "").replace("__", "")
    text = re.sub(r"^(bản dịch|translation)\s*:\s*", "", text, flags=re.IGNORECASE)
    if len(text) >= 2 and (text[0], text[-1]) in {('"', '"'), ("'", "'"), ("“", "”")}:
        text = text[1:-1].strip()
    if "(" not in source:
        text = _PAREN.sub("", text)
    # Vietnamese users call 115 for an ambulance, not 911.
    text = _EMERGENCY_US.sub("115", text)
    return re.sub(r"\s{2,}", " ", text).strip()


# Vietnamese phrases that contain an accepted rendering as a word but mean
# something else. Seen on 2026-12-12: "gas" rendered as "nhiên liệu" passed
# because "không khí" (air) elsewhere in the sentence contains "khí".
# Extend only with phrases seen to cause a false pass.
FALSE_FRIENDS: dict[str, tuple[str, ...]] = {
    "khí": ("không khí",),
}


def _word(term: str) -> str:
    """Whole words only: "trĩ" must not match inside "trĩu"."""
    return rf"(?<!\w){re.escape(term)}(?!\w)"


def _has_rendering(output: str, rendering: str) -> bool:
    text = output
    for phrase in FALSE_FRIENDS.get(rendering, ()):
        text = re.sub(_word(phrase), " ", text)
    return re.search(_word(rendering), text) is not None


def glossary_violations(source: str, output: str, glossary: dict[str, tuple[str, ...]]) -> list[str]:
    """Glossary terms present in the source whose accepted renderings are all absent."""
    src = source.casefold()
    out = unicodedata.normalize("NFC", output).casefold()
    missing = []
    for en, vi in glossary.items():
        # Upper-case keys are abbreviations: case-sensitive ("PE", not "pe").
        found = (re.search(rf"\b{re.escape(en)}s?\b", source) if en.isupper()
                 else re.search(rf"\b{re.escape(en)}\b", src))
        if found and not any(_has_rendering(out, v) for v in vi):
            missing.append(en)
    # A longer matched term covers its shorter forms ("risk factors" vs "risk factor").
    return [m for m in missing if not any(m != o and m in o for o in missing)]
