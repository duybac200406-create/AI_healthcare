"""Anchor symptom descriptions to the page of the symptom they name.

Contract: data/evaluation/symptom_lexicon_contract_v1.json. A first-person
description ("đau bụng âm ỉ quanh rốn từ tối qua") scored 0.58-0.60 against the
right page, under the 0.62 threshold, while a lower threshold matched
neighbouring disease pages that the model then turned into a diagnosis.

With no lexicon match the inner retriever runs unchanged. With one or more
non-negated matches:
1. the English terms of the matches are appended to the translated query;
2. each matched document is searched on its own (document filter);
3. the matched document whose best chunk scores highest, if it reaches
   ``min_score`` (0.45, fixed in the contract) becomes the expanded document;
   when several symptoms matched, only if the normal search's best chunk does
   not score at least as high:
   its best ``expand_chunks`` chunks in reading order, followed by at most
   ``max_other_hits`` hits from other documents. Read-only.
4. Except (2026-12-13): when the normal search's page title contains the whole
   anchored page title and more ("Liver Cancer" vs "Cancer") and the English
   query contains one of the added words ("liver"), the narrower page the
   user named keeps the answer. "How to Prevent High Blood Pressure" does
   not beat "High Blood Pressure" unless the user asked about prevention.

Self-care pages first (2026-12-11, user rule "solve the problem first"; since
2026-12-15 only when the question does not ask how it spreads, what it is, why,
whether it is dangerous or how to prevent it): when
a matched document is a self-care page (``SELFCARE_PREFIX``) whose best chunk
reaches the search threshold, it is expanded even if a topic page scores a
little higher. The topic page explains; the self-care page says what to do.
The lexicon names self-care pages only for specific phrases ("đau mắt đỏ",
"mắt có ghèn"), never for generic ones ("mắt đỏ").
"""

from __future__ import annotations

import re
from typing import Any

from ai_healthcare.schemas.vector import VectorSearchFilter
from ai_healthcare.services.symptom_lexicon import SymptomLexicon

ANCHOR_MIN_SCORE = 0.45
SELFCARE_PREFIX = "doc_selfcare_"
# Questions that do not ask what to do (2026-12-15, dev DEV-25 "đau mắt đỏ lây qua
# đường nào" got the pink-eye treatment page): the self-care preference is skipped
# and the anchors compete on score like any other page.
_NOT_ASKING_WHAT_TO_DO = re.compile(
    r"\b(lây|là gì|là bệnh gì|nghĩa là gì|vì sao|tại sao|nguyên nhân|do đâu|nguy hiểm|biến chứng|"
    r"phòng ngừa|phòng tránh|cách phòng|di truyền)\b", re.IGNORECASE)


def _words(title: str | None) -> list[str]:
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"\w+", (title or "").casefold())]


def _title(chunks: tuple[Any, ...]) -> str:
    return next((c.title for c in chunks if c.title), "")


# Title words that frame a page rather than narrow its topic ("How to Prevent ...").
_FRAME_WORDS = frozenset({"a", "an", "and", "the", "of", "in", "on", "for", "to", "with", "about",
                          "how", "what", "your", "you", "is", "are", "or", "at", "by", "from",
                          # "What I need to know about ..." (NIDDK) frames, it does not narrow.
                          "i", "need", "know", "basics", "facts", "information"})


def more_specific(title: str | None, anchor_title: str | None, query: str | None = None,
                  *, every: bool = False) -> bool:
    """True when ``title`` contains every word of ``anchor_title`` and at least one more.

    With ``query`` (the English query), at least one added content word must also
    be in the query: the user named the narrower topic. Finding 2026-12-13 (web
    smoke, demo scenario 3): "tăng huyết áp là gì" chose "How to Prevent High
    Blood Pressure" over the anchored "High Blood Pressure" though nobody asked
    about prevention. With ``every``, all added content words must be asked."""
    words, anchor = _words(title), _words(anchor_title)
    if not (anchor and set(anchor) <= set(words) and len(set(words)) > len(set(anchor))):
        return False
    if query is None:
        return True
    added = {_stem(w) for w in set(words) - set(anchor) - _FRAME_WORDS}
    asked = {_stem(w) for w in _words(query)}
    # Same word family by its first letters (dev 2026-12-15: "colon cancer" vs
    # the page "Colorectal Cancer"); a word matched only this way needs every
    # added word asked.
    prefix = {w[:_PREFIX] for w in asked if len(w) > _PREFIX}
    family = {w for w in added if w not in asked and len(w) > _PREFIX and w[:_PREFIX] in prefix}
    if every or not (added & asked):
        return bool(added) and added <= asked | family
    return True


_PREFIX = 4


def _names_several_kinds(anchor_title: str | None, query: str | None) -> bool:
    """The broad page's name occurs twice or more in the query: the user compares
    kinds ("chronic bronchitis and acute bronchitis", dev DEV-08 2026-12-15), so
    the broad page that covers them all keeps the answer."""
    words = [w for w in _words(anchor_title) if w not in _FRAME_WORDS]
    if not words or not query:
        return False
    asked = _words(query)
    return min(asked.count(w) for w in words) >= 2


def _stem(word: str) -> str:
    """Crude suffix strip so "intestinal" meets "intestine" and "children" meets "child"."""
    for suffix in ("ation", "ion", "ren", "al", "e"):
        if len(word) - len(suffix) >= 4 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


class SymptomAnchoredRetriever:
    def __init__(self, inner: Any, *, search: Any, lexicon: SymptomLexicon, expand_chunks: int = 8,
                 max_other_hits: int = 0, min_score: float = ANCHOR_MIN_SCORE) -> None:
        for name, obj in (("inner", inner), ("search", search)):
            if not callable(getattr(obj, "retrieve", None)):
                raise TypeError(f"{name} must implement retrieve().")
        self._inner = inner  # TranslatingRetriever (accepts english_terms)
        self._search = search  # plain dense retriever on the same collection
        self._lexicon = lexicon
        self._expand = max(1, int(expand_chunks))
        self._max_other = max(0, int(max_other_hits))
        self._min_score = float(min_score)
        self.last_anchor: str | None = None

    def retrieve(self, query: str, *, top_k: int = 5, filters: Any = None,
                 score_threshold: float | None = None) -> tuple[Any, ...]:
        self.last_anchor = None
        kwargs = {"top_k": top_k, "filters": filters, "score_threshold": score_threshold}
        anchors = self._lexicon.anchors(query)
        if not anchors:
            return tuple(self._inner.retrieve(query, **kwargs))
        terms = "Symptoms: " + ", ".join(dict.fromkeys(m.entry.english for m in anchors))
        hits = tuple(self._inner.retrieve(query, english_terms=terms, **kwargs))
        english = getattr(self._inner, "last_english_query", None) or f"{query}\n{terms}"

        best_doc, best_chunks = None, ()
        care_doc, care_chunks = None, ()
        care_floor = max(self._min_score, score_threshold or 0.0)
        for match in anchors:
            doc = match.entry.document_id
            chunks = tuple(sorted(self._search.retrieve(
                english, top_k=self._expand,
                filters=VectorSearchFilter(document_ids=(doc,)), score_threshold=None),
                key=lambda c: c.score, reverse=True))
            if chunks and (not best_chunks or chunks[0].score > best_chunks[0].score):
                best_doc, best_chunks = doc, chunks
            if (chunks and doc.startswith(SELFCARE_PREFIX) and chunks[0].score >= care_floor
                    and (not care_chunks or chunks[0].score > care_chunks[0].score)):
                care_doc, care_chunks = doc, chunks
        if care_doc is not None and not _NOT_ASKING_WHAT_TO_DO.search(query):
            self.last_anchor = care_doc
            document = sorted(care_chunks, key=lambda c: c.chunk_index)
            others = [h for h in hits if h.document_id != care_doc][: self._max_other]
            return tuple(document + others)
        if best_doc is None or best_chunks[0].score < self._min_score:
            return hits
        self.last_anchor = best_doc
        asked = english[: -len(terms) - 1] if english.endswith("\n" + terms) else english
        # The appended symptom terms can pull the normal search to the anchored
        # page itself (dev 2026-12-15: "colon cancer" + "Symptoms: cancer" gave
        # Cancer). A plain search on the user's own words gets the same chance.
        plain = tuple(self._search.retrieve(asked, top_k=top_k, filters=filters,
                                            score_threshold=score_threshold)) if asked else ()
        if plain and plain[0].document_id != best_doc and not _names_several_kinds(
                _title(best_chunks), asked) and more_specific(_title(plain[:1]), _title(best_chunks), asked, every=True):
            self.last_anchor = None
            doc = plain[0].document_id
            chunks = self._search.retrieve(asked, top_k=self._expand,
                                           filters=VectorSearchFilter(document_ids=(doc,)), score_threshold=None)
            return tuple(sorted(chunks, key=lambda c: c.chunk_index))
        if hits and hits[0].document_id == best_doc:
            return hits  # the normal search already expanded the anchored page
        top_title = _title(tuple(h for h in hits if h.document_id == hits[0].document_id)) if hits else ""
        if hits and more_specific(top_title, _title(best_chunks), asked):
            # Step 2 finding 2026-12-13: "ung thư gan" matched the symptom word
            # "ung thư" (Cancer) while the normal search chose Liver Cancer. A page
            # whose title contains the anchored page's whole title and more is the
            # narrower topic the user named; it keeps the answer.
            self.last_anchor = None
            return hits
        single = len({m.entry.document_id for m in anchors}) == 1
        if not single and hits and max(h.score for h in hits) >= best_chunks[0].score:
            # Dev 2026-12-08: with several matched symptoms a page that passed the
            # threshold is replaced only by an anchor that scores higher. With one
            # matched symptom the user named it, so its page wins (dev: "tiểu buốt"
            # matched Urine and Urination but the BPH page kept the answer).
            return hits
        document = sorted(best_chunks, key=lambda c: c.chunk_index)
        others = [h for h in hits if h.document_id != best_doc][: self._max_other]
        return tuple(document + others)
