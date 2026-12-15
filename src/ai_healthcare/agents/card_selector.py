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
DEFAULT_QUESTION_MAP_PATH = ROOT / "data" / "psychology_cards" / "question_map_v1.json"
DEFAULT_SELECTOR_PROMPT_PATH = ROOT / "prompts" / "psychology_card_selector_v4.md"

UserState = Literal[
    "stress_overload", "worry_anxiety", "panic_like", "sleep_problems", "sadness_low_mood",
    "exhaustion_burnout", "grief_loss", "loneliness", "anger_irritability",
    "after_frightening_event", "self_blame_failure", "low_motivation", "family_conflict",
    "work_study_pressure", "unclear",
]
STATES = frozenset(UserState.__args__)  # type: ignore[attr-defined]
# Dev round 1, 2026-12-04: "lying awake at 2-3 a.m. thinking about work"
# was read as work pressure, and the yes/no gate accepted every card offered
# (task splitting included). Sleeplessness is therefore detected
# deterministically on the accent-folded text and made the main state.
_SLEEP_CUE = re.compile(
    r"\b(?:mat ngu|kho ngu|(?:khong|chua|chang|ko) (?:the |)ngu (?:lai |)(?:duoc|noi)|thao thuc|tran troc"
    r"|thuc trang|can'?t sleep|cannot sleep|insomnia|lying awake)\b")


# Dev2, 2026-12-04: "mẹ ngày nào cũng gọi giục" was read as two weeks or
# longer. The LLM flag now also needs an explicit duration in the text.
_DURATION_CUE = re.compile(
    r"\b(?:(?:[2-9]|\d{2,}|hai|ba|bon|nam|may|vai|nhieu|hang|cac) tuan"
    r"|(?:\d+|mot|hai|ba|may|vai|nhieu|hang|cac|nua|ca) thang"
    r"|(?:\d+|mot|hai|may|vai|nhieu|hang|cac|ca) nam|lau nay|tu lau|lau roi|keo dai"
    r"|(?:\d+|two|several|few|many) weeks|months?|years?)\b")


# Question-type dev round 1, 2026-12-05: "sếp mắng, về nhà còn cãi nhau,
# em chỉ muốn kể" was flagged unsafe_home and got the abuse referral. The LLM
# flag now also needs violence or threat words in the text.
_VIOLENCE_CUE = re.compile(
    r"bao hanh|bao luc|danh dap|hanh hung|de doa|dap pha|dap do|nem do|bop co|bi danh\b(?! gia)"
    r"|\bdanh (?:toi|tui|em|minh|con|me|vo|chong|nhau|anh|chi|bo|ba)\b"
    r"|\b(?:hit|hits|beat|beats|abuse|abused|abusive|threat|threatens|violent|violence)\b")


def _fold_lower(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def mentions_sleeplessness(message: str) -> bool:
    return bool(_SLEEP_CUE.search(_fold_lower(message)))


def mentions_long_duration(message: str) -> bool:
    return bool(_DURATION_CUE.search(_fold_lower(message)))


def mentions_violence(message: str) -> bool:
    return bool(_VIOLENCE_CUE.search(_fold_lower(message)))


FLAGS = ("unsafe_home", "physical_symptoms", "nightmares_trauma", "long_duration",
         "fresh_loss", "exhausted", "controlled")


class CardFacts(BaseModel):
    """LLM-facing schema (selector v2). Dev v1 2026-12-04: when the model
    picked a card id itself, 12 of 60 offers were badly timed and it ignored
    free-text exclusions. The model now only reports facts; rules choose."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    state: UserState
    other_state: UserState | None = Field(
        default=None, description="a second state that is also clearly present, or null")
    asks_what_to_do: bool = Field(description="the person asks for advice or what they can do")
    physical_symptoms: bool = Field(description="chest pain or tightness, palpitations, breathlessness, dizziness or fainting")
    long_duration: bool = Field(description="the difficulty has lasted two weeks or longer")
    unsafe_home: bool = Field(description="violence, threats or abuse at home")
    controlled: bool = Field(description="a family member or partner controls them without violence")
    fresh_loss: bool = Field(description="someone or a pet died in the last few days")
    exhausted: bool = Field(description="exhausted or burnt out, no energy left")
    nightmares_trauma: bool = Field(description="flashbacks or nightmares after a frightening event")
    question_type: str = Field(
        default="none",
        description="the id of the question type the person asks about, from the list; 'none' if not asking "
                    "or if no listed type matches exactly")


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
                 flag_ranking: dict[str, list[str]],
                 question_types: tuple[dict, ...] = (), uncovered_asks: tuple[dict, ...] = ()) -> None:
        self.cards = cards
        self.by_id = {c.id: c for c in cards}
        self.ranking = ranking
        self.flag_ranking = flag_ranking
        self.question_types = question_types
        self.question_cards = {q["id"]: list(q["cards"]) for q in question_types}
        # types whose cards are about lying awake need a sleeplessness cue
        self.sleep_types = frozenset(q["id"] for q in question_types if q.get("requires") == "sleeplessness")
        self.uncovered_asks = uncovered_asks

    @classmethod
    def load(cls, path: Path = DEFAULT_CARDS_PATH,
             question_map_path: Path | None = DEFAULT_QUESTION_MAP_PATH) -> "CardLibrary":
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
        question_types: tuple[dict, ...] = ()
        uncovered: tuple[dict, ...] = ()
        if question_map_path is not None and Path(question_map_path).exists():
            qmap = json.loads(Path(question_map_path).read_text(encoding="utf-8"))
            question_types = tuple(qmap["question_types"])
            uncovered = tuple(qmap.get("uncovered_asks") or ())
            qids = [q["id"] for q in question_types]
            if len(set(qids)) != len(qids) or "none" in qids:
                raise ValueError("question map: duplicate or reserved id")
            for q in question_types:
                if not q["cards"] or not set(q["cards"]) <= ids:
                    raise ValueError(f"question map {q['id']}: unknown or missing card")
                if any(c.offer_as == "referral" for c in cards if c.id in q["cards"]):
                    raise ValueError(f"question map {q['id']}: referral cards are chosen by rules only")
        return cls(tuple(cards), ranking, flag_ranking, question_types, uncovered)

    def candidates(self, facts: CardFacts) -> list[Card]:
        """Cards to show, best first (the caller shows the first).

        Policy (final attempt, 2026-12-05, user-approved plan):
          * Safety rule, no question needed: an unsafe home gets the abuse
            referral.
          * No card for a fresh loss or for physical symptoms (the corpus has
            no "get it checked first" source; an exercise would be badly
            timed, a stress referral did not answer the question - dev2).
          * Otherwise a card only when the person asks what to do AND the ask
            is one of the closed question types whose mapped cards answer
            it directly; "none" means no card.
          * A difficulty lasting two weeks or more gets the seek-help
            referral only when the person asks and no type matches
            (question-type dev round 1: unasked referrals for "my husband died
            years ago" or "a whole year of not studying" were badly timed).

        History: card blind v1 (state ranking) and B' dev2 (state ranking + a
        yes/no relevance gate that accepted every candidate) both showed
        cards that did not answer what the person asked.
        """
        active = {f for f in FLAGS if getattr(facts, f)}
        if "unsafe_home" in active:
            card = self._first(self.flag_ranking.get("unsafe_home", ()), active - {"unsafe_home"}, None)
            return [card] if card else []
        if "fresh_loss" in active or "physical_symptoms" in active:
            return []
        if not facts.asks_what_to_do:
            return []
        out = []
        for card_id in self.question_cards.get(facts.question_type, ()):
            card = self.by_id[card_id]
            if card.avoid_flags & active or facts.state in card.avoid_states:
                continue
            out.append(card)
        if not out and "long_duration" in active:
            card = self._first([c for c in self.flag_ranking.get("long_duration", ())
                                if self.by_id[c].offer_as == "referral"
                                and self.by_id[c].fits_flags != {"unsafe_home"}],
                               active - {"long_duration"}, None)
            return [card] if card else []
        return out

    def choose(self, facts: CardFacts) -> Card | None:
        """First candidate."""
        cards = self.candidates(facts)
        return cards[0] if cards else None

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
        self._question_ids = frozenset(library.question_cards)
        self._schema["properties"]["question_type"]["enum"] = [*library.question_cards, "none"]
        types = "\n".join(
            f"- `{q['id']}` {q['definition_en']} Applies when: {q['applies_when']} Not when: {q['not_when']}"
            for q in library.question_types)
        uncovered = "\n".join(f"- {a['ask_en']}" for a in library.uncovered_asks)
        self._system_prompt = (
            f"{Path(prompt_path).read_text(encoding='utf-8').rstrip()}\n\n"
            f"## Question types\n\n{types or '(none configured)'}\n\n"
            f"## Asks with no type (answer none)\n\n{uncovered or '-'}\n\n"
            f"## Required JSON Schema\n\n{json.dumps(self._schema, ensure_ascii=False, separators=(',', ':'))}\n"
        )
        self._config = generation_config or GenerationConfig(temperature=0, num_predict=224)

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
        if facts.state != "sleep_problems" and mentions_sleeplessness(message):
            other = facts.state if facts.state != "unclear" else facts.other_state
            facts = facts.model_copy(update={"state": "sleep_problems", "other_state": other})
        updates = {}
        if facts.long_duration and not mentions_long_duration(message):
            updates["long_duration"] = False
        if facts.unsafe_home and not mentions_violence(message):
            updates["unsafe_home"] = False
        if facts.question_type not in self._question_ids or (
                facts.question_type in self._library.sleep_types and not mentions_sleeplessness(message)):
            updates["question_type"] = "none"
        if updates:
            facts = facts.model_copy(update=updates)
        cards = self._library.candidates(facts)
        return CardChoice(state=facts.state, facts=facts, card=cards[0] if cards else None,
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
