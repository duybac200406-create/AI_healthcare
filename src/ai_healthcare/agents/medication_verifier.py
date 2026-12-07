"""Second-pass check that each medication claim says only what its quotes say.

Added 2026-12-08 after the consistency calibration (contract medication_vi_blind_v5):
the verbatim-quote check cannot see a Vietnamese claim that bends a real quote
toward the question ("khi dùng cùng warfarin", "khi uống quá liều"), and the
bge-m3 cosine guard did not separate them. Measured offline on 217 claims Claude
had labelled before the verifier ran: it removed 28/41 unsupported and 8/97
supported claims (prompt prompts/medication_claim_verifier_v1.md, written once,
not tuned on the labels). Fail-closed: when the verifier cannot answer, no
label claim is kept.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from ai_healthcare.providers.base import GenerationConfig, LLMProvider

VERIFIER_PROMPT_PATH = Path(__file__).resolve().parents[3] / "prompts" / "medication_claim_verifier_v1.md"
QUOTE_CHARS = 1200
_SCHEMA = {
    "type": "object",
    "properties": {"verdicts": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "supported": {"type": "boolean"}},
        "required": ["id", "supported"]}}},
    "required": ["verdicts"],
}


class ClaimVerifier:
    def __init__(self, provider: LLMProvider, prompt_path: Path = VERIFIER_PROMPT_PATH, retries: int = 1) -> None:
        self._provider = provider
        self._system = prompt_path.read_text(encoding="utf-8").strip()
        self._retries = retries
        self._config = GenerationConfig(temperature=0.0, num_ctx=8192, num_predict=1024)

    def supported(self, claims: Sequence[Any]) -> list[bool]:
        """One verdict per claim, in order; all False when the model fails."""
        if not claims:
            return []
        user = "\n\n".join(
            f"Item {n}\nStatement: {claim.text}\nQuotes:\n"
            + "\n".join(f"- {quote[:QUOTE_CHARS]}" for quote in claim.source_quotes)
            for n, claim in enumerate(claims, start=1)
        )
        for _ in range(1 + self._retries):
            try:
                raw = self._provider.generate_json(self._system, user, _SCHEMA, config=self._config)
                verdicts = {int(v["id"]): v["supported"] is True for v in json.loads(raw)["verdicts"]}
            except Exception:  # noqa: BLE001 - provider or JSON failure: retry, then fail closed
                continue
            return [verdicts.get(n, False) for n in range(1, len(claims) + 1)]
        return [False] * len(claims)
