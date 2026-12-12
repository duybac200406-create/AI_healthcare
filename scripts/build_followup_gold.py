"""Dev set for follow-up questions (post-demo step 2, contract
data/evaluation/followup_retrieval_contract_v1.json).

Vietnamese two- and three-turn conversations built from templates around
MedlinePlus topic pages of the default collection; the gold of the final turn
is the topic page (plus pages with the same title). Templated dev data only:
the measurement that decides is an independently written blind set.

Stage 1 (--names): sample topics and translate their titles with Hunyuan-MT
into data/evaluation/followup_names_v1.json for manual review (reviewed 2026-12-13:
35 non-disease topics dropped, 35 names corrected, marked reviewed_fix).
Stage 2 (default): build the conversations from the reviewed names.

    $env:PYTHONPATH = "src"
    python scripts/build_followup_gold.py --names
    python scripts/build_followup_gold.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_retrieval_gold import EVAL, ROOT, collection_docs  # noqa: E402

SEED = 20261213
NAMES = EVAL / "followup_names_v1.json"
OUT = EVAL / "followup_retrieval_vi_dev_v1.jsonl"
OUT_V2 = EVAL / "followup_retrieval_vi_dev_v2.jsonl"
N_TOPICS = 110
GENERIC = re.compile(
    r"\b(health|healthy|tests?|medicines?|drugs?|safety|care|living|exercise|nutrition|diet|"
    r"surgery|transplant|therapy|screening|vaccines?|injuries|disorders|diseases|problems|"
    r"defects|infections|cancers|conditions|caregivers|statistics|women|men|teen|child|children|"
    r"seniors|older|pregnancy|and|or|your|how|what)\b",
    re.I,
)

FIRST = ("{X} là bệnh gì?", "Tôi mới bị chẩn đoán {x}.", "Cho tôi hỏi về {x}.", "Mình muốn tìm hiểu về {x}.")
ELLIPTICAL = (
    "Điều trị như thế nào?", "Có chữa khỏi được không?", "Triệu chứng thường gặp là gì?",
    "Nguyên nhân do đâu?", "Có nguy hiểm không?", "Làm sao để phòng ngừa?",
    "Khi nào cần đi khám bác sĩ?", "Ai dễ mắc phải?", "Chẩn đoán bằng cách nào?",
    "Có biến chứng gì không?",
)
REFERENT = ("Bệnh này điều trị thế nào?", "Nó có nguy hiểm không?", "Bệnh đó có lây không?")
SWITCH = ("{Y} điều trị như thế nào?", "Triệu chứng của {y} là gì?", "Thế còn {y} thì sao?",
          "{Y} có nguy hiểm không?")


SECOND = ("Còn mẹ tôi thì bị {y}.", "Ngoài ra tôi còn bị {y} nữa.", "Bác sĩ nói tôi bị thêm {y}.")
COMPARE = ("Thế còn {y} thì sao, có nguy hiểm hơn không?", "Vậy còn {y} có lâu khỏi hơn không?",
           "Còn {y} thì có dễ chữa bằng không?")


def mid(name: str) -> str:
    """A name inside a sentence: lower-case first letter unless it is a proper name (BPH, Ebola…)."""
    first = name.split()[0]
    return name if first.isupper() or first in {"Ebola"} else name[0].lower() + name[1:]


def first_turn(template: str, n: dict) -> str:
    return template.format(X=n["vi"], x=mid(n["vi"]))


def norm(title: str) -> str:
    return " ".join(title.casefold().split())


def sample_topics(docs: dict[str, dict]) -> list[tuple[str, str]]:
    seen: set[str] = set()
    pool = []
    for doc_id, doc in sorted(docs.items()):
        title = doc["title"]
        if not doc_id.startswith("doc_mplus_") or not title or norm(title) in seen:
            continue
        if GENERIC.search(title) or len(title.split()) > 3 or "," in title:
            continue
        seen.add(norm(title))
        pool.append((doc_id, title))
    random.Random(SEED).shuffle(pool)
    return pool[:N_TOPICS]


def stage_names() -> None:
    from ai_healthcare.services.medical_translator import MedicalTranslator

    topics = sample_topics(collection_docs())
    translator = MedicalTranslator()
    out = []
    for doc_id, title in topics:
        vi = translator.translate(title).text
        out.append({"doc_id": doc_id, "title": title, "vi": vi, "keep": True})
        print(doc_id, "|", title, "|", vi, flush=True)
    NAMES.parent.mkdir(parents=True, exist_ok=True)
    NAMES.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def stage_build() -> None:
    docs = collection_docs()
    by_title: dict[str, list[str]] = {}
    for doc_id, doc in docs.items():
        if doc["title"]:
            by_title.setdefault(norm(doc["title"]), []).append(doc_id)
    names = [n for n in json.loads(NAMES.read_text(encoding="utf-8")) if n["keep"] and n["vi"]]
    rng = random.Random(SEED)
    rng.shuffle(names)

    def gold(n: dict) -> list[str]:
        return sorted(set(by_title.get(norm(n["title"]), [])) | {n["doc_id"]})

    items: list[dict] = []

    def add(category: str, turns: list[str], final: dict, previous: dict | None = None) -> None:
        item = {"id": f"FU-{len(items) + 1:03d}", "category": category, "turns": turns, "gold_doc_ids": gold(final)}
        if previous is not None:
            item["previous_topic_doc_ids"] = gold(previous)
        items.append(item)

    it = iter(names)
    for _ in range(30):  # continuation, two turns
        n = next(it)
        add("continuation", [first_turn(rng.choice(FIRST), n), rng.choice(ELLIPTICAL)], n)
    for _ in range(12):  # continuation, three turns
        n = next(it)
        a, b = rng.sample(ELLIPTICAL, 2)
        add("continuation_3", [first_turn(rng.choice(FIRST), n), a, b], n)
    for _ in range(8):  # explicit referent (existing rule)
        n = next(it)
        add("referent", [first_turn(rng.choice(FIRST), n), rng.choice(REFERENT)], n)
    for _ in range(12):  # topic switch: the earlier topic must not leak
        x, y = next(it), next(it)
        add("switch", [first_turn(rng.choice(FIRST), x),
                       rng.choice(SWITCH).format(Y=y["vi"], y=mid(y["vi"]))], y, x)
    OUT.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    print(len(items), "items ->", OUT)

    # Dev v2 (2026-12-13, after blind v1): v1 items plus the two shapes v1 lacked.
    rng2 = random.Random(SEED + 1)
    pool = names[:]
    rng2.shuffle(pool)
    it2 = iter(pool)
    for _ in range(12):  # A, then B named, then a follow-up on B
        a, b = next(it2), next(it2)
        add("switch_back", [first_turn(rng2.choice(FIRST), a), rng2.choice(SECOND).format(y=mid(b["vi"])),
                            rng2.choice(ELLIPTICAL)], b, a)
    for _ in range(10):  # names a new subject and compares it with the old one
        x, y = next(it2), next(it2)
        add("switch_compare", [first_turn(rng2.choice(FIRST), x),
                               rng2.choice(COMPARE).format(Y=y["vi"], y=mid(y["vi"]))], y, x)
    OUT_V2.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    print(len(items), "items ->", OUT_V2)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", action="store_true")
    if parser.parse_args().names:
        stage_names()
    else:
        stage_build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
