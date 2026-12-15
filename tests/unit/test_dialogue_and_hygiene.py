import re

from hypothesis import given, settings, strategies as st

from ai_healthcare.retrieval.user_text_retriever import UserTextRetriever
from ai_healthcare.schemas.conversation import Turn
from ai_healthcare.services.dialogue import (
    ASSISTANT_PREFIX,
    USER_PREFIX,
    render_dialogue,
    user_text_only,
)
from ai_healthcare.services.text_hygiene import strip_evidence_markers

_plain = st.text(
    alphabet=st.characters(blacklist_categories=("Cc", "Cs"), blacklist_characters="\n\r"),
    min_size=1,
    max_size=60,
).filter(lambda t: t.strip() and not t.startswith((USER_PREFIX.strip(), ASSISTANT_PREFIX.strip())))


@settings(deadline=None)  # first run on a fresh machine builds the Unicode cache
@given(st.lists(_plain, min_size=1, max_size=5), st.lists(_plain, min_size=1, max_size=5))
def test_user_text_only_returns_exactly_what_the_user_wrote(users, questions):
    turns = []
    for i, user in enumerate(users):
        turns.append(Turn(role="user", text=user))
        if i < len(questions):
            turns.append(Turn(role="assistant", text=questions[i]))
    assert user_text_only(render_dialogue(tuple(turns))) == "\n".join(users)


def test_system_questions_never_reach_the_search_query():
    class Inner:
        def __init__(self):
            self.queries = []

        def retrieve(self, query, *args, **kwargs):
            self.queries.append((query, args, kwargs))
            return ()

    inner = Inner()
    transcript = render_dialogue(
        (
            Turn(role="user", text="user symptom alpha"),
            Turn(role="assistant", text="Do you also have beta?\nOr gamma?"),
            Turn(role="user", text="reply delta"),
        )
    )
    UserTextRetriever(inner).retrieve(transcript, top_k=3, filters=None)
    query, _, kwargs = inner.queries[0]
    assert query == "user symptom alpha\nreply delta"
    assert "beta" not in query and "gamma" not in query
    assert kwargs == {"top_k": 3, "filters": None}


def test_evidence_markers_are_removed_from_prose():
    assert strip_evidence_markers("Is it constant? (E2, E4, E6)") == "Is it constant?"
    assert strip_evidence_markers("Is it constant? [E1]") == "Is it constant?"
    assert strip_evidence_markers("According to E3 you should rest") == "According to you should rest"
    assert strip_evidence_markers("Plain text stays.") == "Plain text stays."


@settings(deadline=None)  # first run on a fresh machine builds the Unicode cache
@given(st.text())
def test_no_evidence_id_survives_cleaning(text):
    assert not re.search(r"\bE\d+\b", strip_evidence_markers(text), re.IGNORECASE)
