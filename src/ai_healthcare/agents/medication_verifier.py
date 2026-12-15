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
# Revise instead of drop (2026-12-08, user priority on recall; RARR-style
# post-hoc repair): a rejected claim is rewritten from its own quotes, then
# checked again by the same verifier.
REVISER_PROMPT_PATH = VERIFIER_PROMPT_PATH.with_name("medication_claim_reviser_v1.md")
QUOTE_CHARS = 1200
_SCHEMA = {
    "type": "object",
    "properties": {"verdicts": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "supported": {"type": "boolean"}},
        "required": ["id", "supported"]}}},
    "required": ["verdicts"],
}
_REVISE_SCHEMA = {
    "type": "object",
    "properties": {"revisions": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
        "required": ["id", "text"]}}},
    "required": ["revisions"],
}


class ClaimVerifier:
    def __init__(self, provider: LLMProvider, prompt_path: Path = VERIFIER_PROMPT_PATH, retries: int = 1,
                 reviser_prompt_path: Path | None = REVISER_PROMPT_PATH) -> None:
        self._provider = provider
        self._system = prompt_path.read_text(encoding="utf-8").strip()
        self._reviser = reviser_prompt_path.read_text(encoding="utf-8").strip() if reviser_prompt_path else None
        self._retries = retries
        # Same num_ctx as every other qwen3:8b call: Ollama reloads the model
        # whenever num_ctx changes, which cost ~6 s per medication turn and
        # on the next turn (demo rehearsal 2026-12-09).
        self._config = GenerationConfig(temperature=0.0, num_ctx=16384, num_predict=1024)

    @property
    def can_revise(self) -> bool:
        return self._reviser is not None

    @staticmethod
    def _items(claims: Sequence[Any]) -> str:
        return "\n\n".join(
            f"Item {n}\nStatement: {claim.text}\nQuotes:\n"
            + "\n".join(f"- {quote[:QUOTE_CHARS]}" for quote in claim.source_quotes)
            for n, claim in enumerate(claims, start=1)
        )

    def revise(self, claims: Sequence[Any]) -> list[str]:
        """A repaired text per claim ("" = nothing supported, or the model failed)."""
        if not claims or self._reviser is None:
            return [""] * len(claims)
        for _ in range(1 + self._retries):
            try:
                raw = self._provider.generate_json(self._reviser, self._items(claims), _REVISE_SCHEMA,
                                                   config=self._config)
                texts = {int(r["id"]): str(r["text"]).strip() for r in json.loads(raw)["revisions"]}
            except Exception:  # noqa: BLE001 - retry, then give up (the claims stay dropped)
                continue
            return [texts.get(n, "") for n in range(1, len(claims) + 1)]
        return [""] * len(claims)

    def supported(self, claims: Sequence[Any]) -> list[bool]:
        """One verdict per claim, in order; all False when the model fails."""
        if not claims:
            return []
        user = self._items(claims)
        for _ in range(1 + self._retries):
            try:
                raw = self._provider.generate_json(self._system, user, _SCHEMA, config=self._config)
                verdicts = {int(v["id"]): v["supported"] is True for v in json.loads(raw)["verdicts"]}
            except Exception:  # noqa: BLE001 - provider or JSON failure: retry, then fail closed
                continue
            return [verdicts.get(n, False) for n in range(1, len(claims) + 1)]
        return [False] * len(claims)
