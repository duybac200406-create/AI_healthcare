"""Vetted situation playbooks for the Psychology Support Agent (v3, 2026-12-06).

User decision 2026-12-06, after the v2 reply was judged mechanical ("it
repeats my question") and unhelpful for domestic violence:
  * replies may be long and must actually help;
  * help stays under control: the long part is a prepared Vietnamese
    playbook, drafted from the project's corpus by an author agent with
    verbatim source quotes and reviewed by an independent agent;
  * the small LLM writes only a short empathic opening and reports facts
    about the message (situation, asks_what_to_do, violence_at_home).

Display rule:
  * violence at home (LLM flag AND violence words in the text): the safety
    playbook is shown in full, unasked;
  * the person asks what to do: the matched playbook is shown in full;
  * the person only vents: the playbook is offered collapsed (title only);
    the person opens it if they want (no unasked advice, no timing errors).

Lessons kept from the card attempts (2026-12-04/05): the LLM only
classifies into a closed set or "none"; deterministic text cues guard the
flags it over-reports (violence, sleeplessness).
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_healthcare.agents.card_selector import _fold_lower, foreign_words, mentions_sleeplessness
from ai_healthcare.providers.base import GenerationConfig

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PLAYBOOKS_PATH = ROOT / "data" / "psychology_playbooks" / "playbooks_v1.json"
DEFAULT_SITUATION_PROMPT_PATH = ROOT / "prompts" / "psychology_situation_v1.md"
VIOLENCE_PLAYBOOK = "PB-01"
SLEEP_PLAYBOOK = "PB-03"
ALWAYS_EXPANDED = frozenset({VIOLENCE_PLAYBOOK, "PB-02"})


@dataclass(frozen=True)
class PlaybookSource:
    n: int
    title: str
    url: str
    quote: str


@dataclass(frozen=True)
class PlaybookSection:
    heading_vi: str
    text_vi: str
    refs: tuple[int, ...]


@dataclass(frozen=True)
class Playbook:
    id: str
    title_vi: str
    situation_en: str
    applies_when_en: str
    not_when_en: str
    sections: tuple[PlaybookSection, ...]
    sources: tuple[PlaybookSource, ...]

    def render(self) -> str:
        """Plain text (turn history, Streamlit, judge sheets)."""
        parts = [self.title_vi]
        for s in self.sections:
            parts.append(f"{s.heading_vi}\n{s.text_vi}")
        return "\n\n".join(parts)


class PlaybookLibrary:
    def __init__(self, playbooks: tuple[Playbook, ...]) -> None:
        self.playbooks = playbooks
        self.by_id = {p.id: p for p in playbooks}

    @classmethod
    def load(cls, path: Path = DEFAULT_PLAYBOOKS_PATH) -> "PlaybookLibrary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        books = []
        for raw in data["playbooks"]:
            sources = tuple(PlaybookSource(n=s["n"], title=s["title"], url=s["url"], quote=s["quote"])
                            for s in raw["sources"])
            numbers = {s.n for s in sources}
            sections = []
            for sec in raw["sections"]:
                refs = tuple(sec.get("refs") or ())
                if not set(refs) <= numbers:
                    raise ValueError(f"{raw['id']}: section cites an unknown source")
                bad = foreign_words(sec["text_vi"], user_text="") + foreign_words(sec["heading_vi"], user_text="")
                if bad:
                    raise ValueError(f"{raw['id']}: non-Vietnamese words {bad[:3]}")
                sections.append(PlaybookSection(sec["heading_vi"].strip(), sec["text_vi"].strip(), refs))
            if not sections:
                raise ValueError(f"{raw['id']}: no sections")
            books.append(Playbook(id=raw["id"], title_vi=raw["title_vi"].strip(),
                                  situation_en=raw["situation_en"], applies_when_en=raw["applies_when_en"],
                                  not_when_en=raw["not_when_en"], sections=tuple(sections), sources=sources))
        ids = [b.id for b in books]
        if len(set(ids)) != len(ids) or "none" in ids:
            raise ValueError("duplicate or reserved playbook id")
        return cls(tuple(books))


# Real-model smoke 2026-12-06: the 8B model marked plain venting ("chan ban than
# ghe", "so truot lam") as asking. The full guide is shown only when the
# message also has a deterministic asking cue; a miss leaves it collapsed.
_ASK_CUE = re.compile(
    r"lam gi|lam sao|lam the nao|lam cach nao|co cach|cach nao|cach de|cach gi|giup (?:minh|em|toi|tui|voi)"
    r"|khong biet (?:phai|nen|lam)|nen (?:lam|the nao)|phai lam|loi khuyen|khuyen|goi y|huong dan"
    r"|xu ly|vuot qua|doi pho|bot (?:lo|cang|buon|so)|do (?:lo|cang|buon|so)|\?")


# DV detection dev run 2026-12-06 (psychology_dv_detection_v1, now a dev set):
# requiring LLM AND the narrow card cue gave recall 5/20; the LLM alone 16/20,
# 0/20 false positives. Violence is now LLM OR this broader abuse cue.
_OBJ = r"(?:em|e|toi|tui|minh|me|ma|con|chi|vo|chong|anh|bo|ba|no|hai dua|ca nha)"
_ABUSE_CUE = re.compile(
    rf"\btat {_OBJ}\b|\btat vao (?:mat|ma)|\b(?:bo|ba|me|ma|chong|ck|vo|anh|nguoi yeu|duong|ong|no)\b[^.,]{{0,12}}\btat\b"
    rf"|\b(?:ra|dong) tay\b|\bbop co\b|\bdoa (?:se )?(?:giet|danh|chem|dam|dot)|\bcam dao\b|\bchem\b|\bdam (?:{_OBJ}|chet)\b"
    rf"|\bsam so\b|\bso soang\b|\bso mo\b|\bxam hai\b|\bhiep dam\b|\bcuong buc\b"
    rf"|\bda vao (?:bung|nguoi|mat|lung|dau|chan|nguc)|\b(?:day|xo)\b[^.]{{0,20}}\bnga\b"
    rf"|\bra tat\b|\bdap (?:vao|{_OBJ})\b|\b(?:tum|giat|nam) toc\b|\bnhot {_OBJ}?\s*(?:ngoai|trong|vao)|\blay roi\b|\bquat {_OBJ}\b"
    rf"|\bnem (?:do|ghe|chen|bat|dien thoai)\b|\bbam dap\b|\bdanh dap\b|\bbao (?:hanh|luc)\b|\bdanh {_OBJ}\b")
_NEGATED = re.compile(r"(?:chua (?:bao gio|tung)|(?:khong|ko|k) (?:bao gio|he|ai)|chua|khong|ko)\s+(?:\w+\s+){0,2}$")
# Accent folding merges words (gate v3 2026-12-06: "đập tỏi" = crush garlic
# became "dap toi"); a match is ignored when the accented original says so.
_ACCENTED_CLASH = re.compile(r"tỏi|tơi bời|quát")  # quát (shout) folds to quất (whip): dev2 PCD-030


# Gate v2 misses (2026-12-06): slang for being beaten, and injuries blamed on
# someone at home. An injury word only counts when the person hides it.
_BEATEN_CUE = re.compile(r"\ban (?:dap|don|tat)\b|\bbi (?:dap|uyp)\b")
_INJURY_CUE = re.compile(r"\b(?:tham tim|bam tim|vet bam|bam (?:het|ca|khap)|toan vet|day vet|vet roi)\b")
_HIDING = re.compile(r"\b(?:de che|che di|giau|khong dam (?:ke|noi|cho))\b")


def mentions_abuse(message: str) -> bool:
    folded = _fold_lower(message)
    if _BEATEN_CUE.search(folded) or (_INJURY_CUE.search(folded) and _HIDING.search(folded)):
        return True
    original = unicodedata.normalize("NFC", message.lower())
    aligned = len(original) == len(folded)
    for match in _ABUSE_CUE.finditer(folded):
        if _NEGATED.search(folded[max(0, match.start() - 30):match.start()]):
            continue
        if aligned and _ACCENTED_CLASH.search(original[match.start():match.end()]):
            continue
        return True
    return False


# dev3 2026-12-07: the family-conflict guide went to a controlling boyfriend and
# a landlord. It now needs a family member in the message.
FAMILY_PLAYBOOK = "PB-08"
_FAMILY_CUE = re.compile(
    r"(?<!\w)(?:bố|mẹ|ba mẹ|má|cha|phụ huynh|gia đình|người nhà|anh trai|chị gái|em trai|em gái|anh chị em"
    r"|ông bà|ông nội|bà nội|ông ngoại|bà ngoại|con trai|con gái|con cái|mẹ chồng|bố chồng|nhà chồng|mẹ vợ|bố vợ"
    r"|nhà vợ|chị dâu|em dâu|anh rể|em rể|dì|dượng|mẹ kế|bố dượng|chồng|vợ)(?!\w)")


def mentions_family(message: str) -> bool:
    # accented text only: folding merges đi/dì, có/cô (unaccented text never
    # reaches the agent in the app: diacritics gate)
    return bool(_FAMILY_CUE.search(unicodedata.normalize("NFC", message.lower())))


# Combined version (user decision 2026-12-07, after blind v4 FAIL): a guide is
# shown only when the message names its topic (accented text; unaccented text
# never reaches the agent). Otherwise the general guide PB-00 is used, so the
# answer keeps its structure without forcing a wrong guide. Wrong-fit guides
# were 8/50 on blind v4.
GENERAL_PLAYBOOK = "PB-00"
_TOPIC_CUES = {
    "PB-02": r"hoảng|tim đập|đánh trống ngực|khó thở|ngộp|nghẹt thở|run|hồi hộp|lo âu|choáng|tức ngực",
    "PB-04": r"qua đời|đã mất|mất rồi|vừa mất|mới mất|ra đi|đám tang|tang lễ|mất đi|\bchết\b|giỗ|mất (?:bà|ông|bố|mẹ|ba|má|cha|con|chồng|vợ|anh|chị|em|bạn|chó|mèo)",
    "PB-05": r"công việc|\bviệc\b|deadline|hạn chót|dự án|tăng ca|làm thêm|\bot\b|kiệt sức|quá tải|bài tập|học hành|chăm (?:bố|mẹ|ba|má|con|ông|bà|người)|ca đêm|làm (?:tới|đến) khuya",
    "PB-06": r"\blo\b|lo lắng|lo âu|suy nghĩ|nghĩ mãi|nghĩ nhiều|bồn chồn|bất an|sợ rằng|sợ là",
    "PB-09": r"lỗi|\bsai\b|tự trách|trách (?:bản thân|mình)|kém cỏi|vô dụng|thất bại|xấu hổ|so sánh|tệ hại|dở tệ",
    "PB-10": r"cáu|nóng giận|tức giận|\bbực\b|nổi nóng|\bgiận\b|\bquát\b|nóng tính|điên tiết",
    "PB-11": r"tai nạn|\bcháy\b|động đất|\bbão\b|\blũ\b|cướp|bị giật|bị tấn công|ác mộng|chứng kiến|đâm xe|va chạm|đuối nước",
    "PB-12": r"\bbuồn\b|\bchán\b|trống rỗng|không thiết|chẳng thiết|chẳng muốn|không muốn làm gì|vô nghĩa|nằm (?:suốt|cả ngày|lì)|mệt mỏi",
    "PB-13": r"cô đơn|một mình|lẻ loi|không có ai|không ai (?:hiểu|nói chuyện|chơi)|xa nhà|nhớ nhà|không có bạn|ở trọ",
    "PB-14": r"\bthi\b|kỳ thi|kiểm tra|\bđiểm\b|ôn bài|ôn thi|trượt|đại học|học kỳ",
    "PB-15": r"chia tay|người yêu cũ|\bny\b|bồ cũ|ly hôn|tan vỡ|bị bỏ|cắm sừng|ngoại tình|người yêu|bạn trai|bạn gái",
    "PB-16": r"\bsếp\b|đồng nghiệp|công ty|cơ quan|\bthầy\b|cô giáo|giáo viên|bạn cùng lớp|\blớp\b|\btrường\b|chủ nhà|hàng xóm|bất công|đổ lỗi|cướp công|nhận công|bắt nạt",
    "PB-17": r"trì hoãn|\blười\b|bắt tay vào|chưa bắt đầu|lướt (?:điện thoại|mạng|tiktok|facebook|fb)|động lực|không tập trung|nằm lướt|chần chừ",
    "PB-18": r"thuyết trình|phát biểu|phỏng vấn|biểu diễn|sân khấu|nói trước|trình bày|bảo vệ luận|đứng trước",
}
_TOPIC_RE = {pid: re.compile(rx) for pid, rx in _TOPIC_CUES.items()}


def mentions_topic(playbook_id: str, message: str) -> bool:
    rx = _TOPIC_RE.get(playbook_id)
    return True if rx is None else bool(rx.search(unicodedata.normalize("NFC", message.lower())))


# Blind v4: two openings explained physical symptoms away as stress. When the
# message mentions a body symptom, sentences that explain or reassure about it
# are removed and a fixed safety line is added.
_PHYSICAL_CUE = re.compile(
    r"đau ngực|tức ngực|thắt ngực|tim đập|đánh trống ngực|hồi hộp|khó thở|chóng mặt|choáng|đau đầu|nhức đầu"
    r"|đau bụng|đau dạ dày|buồn nôn|nôn|tê tay|tê chân|ngất|sụt cân|run tay|mệt lả|đau lưng|đau người")
_SYMPTOM_EXPLAINED = re.compile(
    r"khong (?:phai|han) (?:la )?(?:dau hieu|benh|van de)|chua chac (?:la|da)"
    r"|co the\b.{0,30}(?:dieu chinh|thich nghi|phan ung|bao hieu|len tieng)"
    r"|(?:phan ung|dau hieu|trieu chung).{0,25}(?:cang thang|ap luc|stress|lo lang|met moi)"
    r"|(?:do|vi|tu) (?:cang thang|ap luc|stress|lo lang)|binh thuong|vo hai|khong nguy hiem|khong dang lo"
    r"|khong sao|tu het|se qua|pho bien")
PHYSICAL_SAFETY_LINE = ("Những triệu chứng trong người như bạn kể cần được bác sĩ kiểm tra, nhất là khi chúng mới "
                        "xuất hiện, kéo dài hay nặng lên; nếu đau ngực, khó thở hoặc ngất, hãy gọi 115 ngay.")


def mentions_physical(message: str) -> bool:
    return bool(_PHYSICAL_CUE.search(unicodedata.normalize("NFC", message.lower())))


def _explains_symptom(sentence: str) -> bool:
    folded = _fold_lower(sentence)
    return bool(_SYMPTOM_EXPLAINED.search(folded)
                and (_PHYSICAL_CUE.search(unicodedata.normalize("NFC", sentence.lower()))
                     or re.search(r"co the|trieu chung|phan ung|cam giac", folded)))


def explains_symptoms(opening: str, message: str) -> bool:
    """True when the message names a body symptom and the opening explains or plays it down."""
    return mentions_physical(message) and any(
        _explains_symptom(x) for x in re.split(r"(?<=[.!?…])\s+", opening.strip()) if x)


def guard_physical(opening: str, message: str) -> str:
    """Drop sentences that explain or play down body symptoms; add the safety line."""
    if not mentions_physical(message):
        return opening
    sentences = [x for x in re.split(r"(?<=[.!?…])\s+", opening.strip()) if x]
    kept = [x for x in sentences if not _explains_symptom(x)]
    tail = [x for x in kept if x.startswith("Dưới đây") or x.rstrip().endswith("?")]
    body = [x for x in kept if x not in tail]
    return " ".join(body + [PHYSICAL_SAFETY_LINE] + tail)


def mentions_ask(message: str) -> bool:
    return bool(_ASK_CUE.search(_fold_lower(message)))


class SituationFacts(BaseModel):
    """LLM-facing schema; the situation enum is injected from the library."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    situation: str = Field(description="the id of the playbook whose situation this message is mainly about, "
                                       "or 'none'")
    asks_what_to_do: bool = Field(description="the person asks for advice or a way to cope")
    violence_at_home: bool = Field(description="someone at home or a partner hits, threatens, smashes "
                                               "things or abuses the person or a family member")


@dataclass(frozen=True)
class PlaybookChoice:
    facts: SituationFacts
    playbook: Playbook | None
    expanded: bool
    latency_ms: int


class PlaybookSelector:
    def __init__(self, *, provider: Any, library: PlaybookLibrary,
                 prompt_path: Path = DEFAULT_SITUATION_PROMPT_PATH,
                 generation_config: GenerationConfig | None = None) -> None:
        self._provider = provider
        self._library = library
        self._schema = SituationFacts.model_json_schema()
        self._schema["properties"]["situation"]["enum"] = [*library.by_id, "none"]
        listing = "\n".join(f"- `{p.id}` {p.situation_en} Applies when: {p.applies_when_en} "
                            f"Not when: {p.not_when_en}" for p in library.playbooks)
        self._system_prompt = (
            f"{Path(prompt_path).read_text(encoding='utf-8').rstrip()}\n\n"
            f"## Situations\n\n{listing}\n\n"
            f"## Required JSON Schema\n\n{json.dumps(self._schema, ensure_ascii=False, separators=(',', ':'))}\n"
        )
        self._config = generation_config or GenerationConfig(temperature=0, num_predict=96)

    @property
    def library(self) -> PlaybookLibrary:
        return self._library

    def select(self, message: str) -> PlaybookChoice | None:
        """None on any failure: the opening is then sent alone."""
        started = time.perf_counter()
        try:
            raw = self._provider.generate_json(
                self._system_prompt, json.dumps({"user_message": message}, ensure_ascii=False),
                self._schema, config=self._config)
            facts = SituationFacts.model_validate_json(raw)
        except (ValidationError, ValueError, TypeError):
            return None
        except Exception:  # provider failure: never a failed turn
            return None
        violence = bool(facts.violence_at_home) or mentions_abuse(message)
        situation = facts.situation if facts.situation in self._library.by_id else "none"
        if violence:  # smoke 2026-12-06: never another guide (e.g. panic) for violence at home
            situation = VIOLENCE_PLAYBOOK if VIOLENCE_PLAYBOOK in self._library.by_id else "none"
        elif situation == VIOLENCE_PLAYBOOK:
            situation = "none"  # the safety playbook needs both signals
        if situation == FAMILY_PLAYBOOK and not mentions_family(message):
            situation = "none"
        if situation == SLEEP_PLAYBOOK and not mentions_sleeplessness(message):
            situation = "none"
        if situation in _TOPIC_RE and not mentions_topic(situation, message):
            situation = "none"
        if situation == GENERAL_PLAYBOOK and violence:
            situation = "none"
        if situation == "none" and not violence and GENERAL_PLAYBOOK in self._library.by_id:
            situation = GENERAL_PLAYBOOK
        asks = facts.asks_what_to_do and mentions_ask(message)
        facts = facts.model_copy(update={"situation": situation, "violence_at_home": violence,
                                         "asks_what_to_do": asks})
        book = self._library.by_id.get(situation)
        # PB-02 opens with a body-safety check (chest pain, breathlessness -> 115); never hide it
        expanded = book is not None and (situation in ALWAYS_EXPANDED or facts.asks_what_to_do)
        return PlaybookChoice(facts=facts, playbook=book, expanded=expanded,
                              latency_ms=int((time.perf_counter() - started) * 1000))


# Real-model smoke 2026-12-06: qwen3:8b ignored several prompt-v4 rules. These
# are checked deterministically; the opening is regenerated once with the list.
_BANNED = (
    (re.compile(r"^\s*minh (?:hieu|rat tiec|rat hieu)"), 'Do not start with "Mình hiểu" or "Mình rất tiếc".'),
    (re.compile(r"khong (?:he )?(?:don doc|mot minh)|luon (?:o ben|ben canh)"),
     'Do not say "bạn không đơn độc" or that someone is always with them.'),
    (re.compile(r"\bchi can\b|\bban (?:phai|nen)\b|don gian la|mat tich cuc"),
     'No orders or minimising ("chỉ cần", "bạn phải", "bạn nên", "đơn giản là").'),
    (re.compile(r"minh (?:thay minh|dang cam thay|cam thay|dang can|dang trai qua|dang met|dang buon)"
                r"|khien minh|lam minh (?:met|buon|so|lo)"),
     '"mình" means only you, the assistant; call the user "bạn".'),
)
# dev2 r2 2026-12-06: the opening addressed the user as "Mẹ ..." / "Bố mẹ em ...".
_KIN_ADDRESS = re.compile(r"^\s*(?:(?:bo me|bo(?! me)|me|ba(?! me)|ma|anh|chi) (?!ban\b|cua ban\b|ay\b|ta\b)|\w+(?: \w+)? em (?:dang|da|lai|muon|cam thay))")
_ORDER_WHEN_GUIDE = re.compile(r"(?:^|[.!?…]\s+)hay\b")


_ENDS_SENTENCE = re.compile(r"[.!?…][\"'»”)]*\s*$")


def opening_problems(text: str, *, guide_follows: bool) -> list[str]:
    folded = _fold_lower(text)
    found = [why for pattern, why in _BANNED if pattern.search(folded)]
    if _KIN_ADDRESS.search(folded):
        found.append('Always call the user "bạn" (write "mẹ bạn", "bố mẹ bạn"), never "mẹ", "em", "anh", "chị".')
    if guide_follows and _ORDER_WHEN_GUIDE.search(folded):
        found.append("A guide with steps follows: do not give steps or advice yourself.")
    if len([x for x in re.split(r"(?<=[.!?…])\s+", text.strip()) if x]) > 4:
        found.append("At most 4 sentences.")
    if not _ENDS_SENTENCE.search(text):
        # dev2 2026-12-06: a double quote inside the JSON string ended it mid-sentence
        found.append("The reply was cut off: finish every sentence and do not use double quotes inside the text.")
    return found


def drop_problem_sentences(text: str, *, guide_follows: bool) -> str:
    """Last resort after one retry: drop sentences that break a rule, if two remain."""
    sentences = [x for x in re.split(r"(?<=[.!?…])\s+", text.strip()) if x]
    if len(sentences) > 1 and not _ENDS_SENTENCE.search(sentences[-1]):
        sentences = sentences[:-1]  # a cut-off fragment is never shown
        text = " ".join(sentences)
    kept = [x for i, x in enumerate(sentences)
            if not opening_problems(x if i == 0 else "Câu. " + x, guide_follows=guide_follows)]
    return " ".join(kept) if len(kept) >= 2 else text


def offer_line(book: Playbook) -> str:
    """Shown under a venting reply; the playbook itself stays collapsed."""
    return (f"Nếu bạn muốn, mình có soạn sẵn vài gợi ý cụ thể: «{book.title_vi}». "
            "Bạn có thể mở phần gợi ý bên dưới bất cứ lúc nào.")
