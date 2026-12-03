"""Vetted coping-card library and selector for the Psychology Support Agent.

Redesign approved by the user on 2026-12-04, after grounded blind v1 failed:
  * usefulness: candidate 3.60 vs baseline 3.93;
  * faithfulness: 17/38 supported.

The empathic reply stays the baseline v2 reply. A separate, small LLM call only
classifies the user's state and picks one card id or none. Deterministic code
checks the pick, and the card text, written and reviewed in advance, is shown
verbatim. That removes, by construction:
  * invented advice;
  * English words in suggestions;
  * source mentions;
  * nonsensical metaphors.

Card library: data/psychology_cards/cards_v1.json.
  * Drafted by a card-author agent from the project's psychology corpus, every
    quote verbatim; reviewed by an independent agent; revised.
  * Licence per card: WHO "Doing What Matters" Vietnamese translation (OUCRU)
    is CC BY-NC-SA 3.0; the NIMH, VA and MedlinePlus sources are public domain.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_healthcare.providers.base import GenerationConfig

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CARDS_PATH = ROOT / "data" / "psychology_cards" / "cards_v1_structured.json"
DEFAULT_SELECTOR_PROMPT_PATH = ROOT / "prompts" / "psychology_card_selector_v2.md"

UserState = Literal[
    "stress_overload", "worry_anxiety", "panic_like", "sleep_problems", "sadness_low_mood",
    "exhaustion_burnout", "grief_loss", "loneliness", "anger_irritability",
    "after_frightening_event", "self_blame_failure", "low_motivation", "family_conflict",
    "work_study_pressure", "unclear",
]
STATES = frozenset(UserState.__args__)  # type: ignore[attr-defined]
FLAGS = ("unsafe_home", "physical_symptoms", "nightmares_trauma", "long_duration",
         "fresh_loss", "exhausted", "controlled")


class CardFacts(BaseModel):
    """LLM-facing schema (selector v2). Dev v1 2026-12-04: when the model
    picked a card id itself, 12 of 60 offers were badly timed and it ignored
    free-text exclusions. The model now only reports facts; rules choose."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    state: UserState
    asks_what_to_do: bool = Field(description="the person asks for advice or what they can do")
    physical_symptoms: bool = Field(description="chest pain or tightness, palpitations, breathlessness, dizziness or fainting")
    long_duration: bool = Field(description="the difficulty has lasted two weeks or longer")
    unsafe_home: bool = Field(description="violence, threats or abuse at home")
    controlled: bool = Field(description="a family member or partner controls them without violence")
    fresh_loss: bool = Field(description="someone or a pet died in the last few days")
    exhausted: bool = Field(description="exhausted or burnt out, no energy left")
    nightmares_trauma: bool = Field(description="flashbacks or nightmares after a frightening event")


@dataclass(frozen=True)
class Card:
    id: str
    title_vi: str
    text_vi: str
    offer_as: str
    states: frozenset[str]
    avoid_states: frozenset[str]
    avoid_flags: frozenset[str]
    fits_flags: frozenset[str]
    source_url: str
    licence: str


class CardLibrary:
    def __init__(self, cards: tuple[Card, ...], ranking: dict[str, list[str]],
                 flag_ranking: dict[str, list[str]]) -> None:
        self.cards = cards
        self.by_id = {c.id: c for c in cards}
        self.ranking = ranking
        self.flag_ranking = flag_ranking

    @classmethod
    def load(cls, path: Path = DEFAULT_CARDS_PATH) -> "CardLibrary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cards = []
        for raw in data["cards"]:
            states = frozenset(raw["states"])
            if not states or not states <= STATES:
                raise ValueError(f"{raw['id']}: unknown state in {sorted(states)}")
            if raw["offer_as"] not in {"exercise", "information", "referral"}:
                raise ValueError(f"{raw['id']}: bad offer_as")
            flags = frozenset(raw.get("avoid_flags") or ()), frozenset(raw.get("fits_flags") or ())
            if not (flags[0] | flags[1]) <= set(FLAGS):
                raise ValueError(f"{raw['id']}: unknown flag")
            cards.append(Card(
                id=raw["id"], title_vi=raw["title_vi"].strip(), text_vi=raw["text_vi"].strip(),
                offer_as=raw["offer_as"], states=states,
                avoid_states=frozenset(a for a in raw.get("avoid_when") or () if a in STATES),
                avoid_flags=flags[0], fits_flags=flags[1],
                source_url=raw["source_url"], licence=raw["licence"],
            ))
        ids = {c.id for c in cards}
        if len(ids) != len(cards):
            raise ValueError("duplicate card id")
        ranking = data.get("ranking") or {}
        flag_ranking = data.get("flag_ranking") or {}
        for key, listed in (*ranking.items(), *flag_ranking.items()):
            if not set(listed) <= ids:
                raise ValueError(f"ranking {key}: unknown card id")
        return cls(tuple(cards), ranking, flag_ranking)

    def choose(self, facts: CardFacts) -> Card | None:
        """Deterministic card choice from the extracted facts.

        Policy (selector dev, 2026-12-04): a card is offered only when the
        person asks what to do (motivational-interviewing "ask before
        advising"). The one exception is an unsafe home, which always gets the
        referral card. Other flags never trigger a card; they only exclude
        cards (avoid_flags). With physical symptoms, a long duration, control
        or nightmares, the person's question is answered from that flag's
        ranking first. A fresh loss gets no card.
        """
        active = {f for f in FLAGS if getattr(facts, f)}
        if "unsafe_home" in active:
            return self._first(self.flag_ranking.get("unsafe_home", ()), active - {"unsafe_home"}, None)
        if "fresh_loss" in active:
            return None
        if "long_duration" in active and not facts.asks_what_to_do:
            # Two weeks or more: suggest professional help even unasked
            # (referral cards only; both the reviewer and the dev labels agree).
            return self._first([c for c in self.flag_ranking.get("long_duration", ())
                                if self.by_id[c].offer_as == "referral"], active - {"long_duration"}, None)
        if not facts.asks_what_to_do or facts.state == "unclear":
            return None
        for flag in ("physical_symptoms", "controlled", "nightmares_trauma", "long_duration"):
            if flag in active:
                card = self._first(self.flag_ranking.get(flag, ()), active - {flag}, None)
                if card is not None:
                    return card
        return self._first(self.ranking.get(facts.state, ()), active, facts.state)

    def _first(self, ids, active: set[str], state: str | None) -> Card | None:
        for card_id in ids:
            card = self.by_id[card_id]
            if card.avoid_flags & active:
                continue
            if state is not None and (state not in card.states or state in card.avoid_states):
                continue
            return card
        return None


def render_offer(card: Card) -> str:
    """Optional, permission-style wording; never 'một bài tập ngắn' for
    information or referral cards (review rule)."""
    if card.offer_as == "exercise":
        return f"Nếu bạn muốn thử, có một cách nhỏ có thể giúp lúc này ({card.title_vi.lower()}):\n{card.text_vi}"
    if card.offer_as == "information":
        return f"Có một điều có thể hữu ích để bạn biết:\n{card.text_vi}"
    return f"Mình cũng muốn nói thêm điều này:\n{card.text_vi}"


@dataclass(frozen=True)
class CardChoice:
    state: str
    facts: CardFacts
    card: Card | None
    latency_ms: int


class CardSelector:
    def __init__(self, *, provider: Any, library: CardLibrary,
                 prompt_path: Path = DEFAULT_SELECTOR_PROMPT_PATH,
                 generation_config: GenerationConfig | None = None) -> None:
        self._provider = provider
        self._library = library
        self._schema = CardFacts.model_json_schema()
        self._system_prompt = (
            f"{Path(prompt_path).read_text(encoding='utf-8').rstrip()}\n\n"
            f"## Required JSON Schema\n\n{json.dumps(self._schema, ensure_ascii=False, separators=(',', ':'))}\n"
        )
        self._config = generation_config or GenerationConfig(temperature=0, num_predict=160)

    @property
    def library(self) -> CardLibrary:
        return self._library

    def select(self, message: str) -> CardChoice | None:
        """None on any failure: the reply is then sent without a card."""
        started = time.perf_counter()
        try:
            raw = self._provider.generate_json(
                self._system_prompt,
                json.dumps({"user_message": message}, ensure_ascii=False),
                self._schema, config=self._config)
            facts = CardFacts.model_validate_json(raw)
        except (ValidationError, ValueError, TypeError):
            return None
        except Exception:  # provider failure: no card, never a failed turn
            return None
        return CardChoice(state=facts.state, facts=facts, card=self._library.choose(facts),
                          latency_ms=int((time.perf_counter() - started) * 1000))


# ------------------------------------------------------------ language check
# Expert feedback on blind v1: English words inside Vietnamese replies
# ("traumatis", "grieve"). A diacritic-free token must look like a Vietnamese
# syllable (onset + vowel nucleus + allowed final); words the user typed are
# always allowed.
_ONSET = "(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?"
_SYLLABLE = re.compile(rf"^{_ONSET}[aeiouy]{{1,3}}(?:ch|ng|nh|[cmnpt])?$")
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_ALLOWED = frozenset({"ok", "okay", "stress", "online", "email", "app", "video", "game", "facebook", "zalo",
                      "cafein", "tivi", "internet", "wifi", "laptop", "gym", "yoga"})


def _fold(token: str) -> str:
    stripped = "".join(ch for ch in unicodedata.normalize("NFD", token)
                       if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D")


def foreign_words(text: str, *, user_text: str = "") -> list[str]:
    allowed = _ALLOWED | {w.casefold() for w in _WORD.findall(user_text)}
    found = []
    for word in _WORD.findall(text):
        low = word.casefold()
        if low in allowed or _fold(low) != low:  # accented tokens are Vietnamese
            continue
        if not _SYLLABLE.match(low.replace("đ", "d")):
            found.append(word)
    return found
