"""Rendering of an episode transcript and the inverse "user text only" view.

The answer and clarifier models read the full transcript (so a short reply
keeps its question). Retrieval must see ONLY what the user wrote: a question
that mentions other symptoms must never steer the search.
"""

from __future__ import annotations

from ai_healthcare.schemas.conversation import Turn

USER_PREFIX = "Người dùng: "
ASSISTANT_PREFIX = "Hệ thống hỏi: "


def render_dialogue(turns: tuple[Turn, ...]) -> str:
    lines = []
    for turn in turns:
        if turn.role == "user":
            lines.append(f"{USER_PREFIX}{turn.text}")
        else:
            lines.append(ASSISTANT_PREFIX + " / ".join(turn.text.split("\n")))
    return "\n".join(lines)


def user_text_only(text: str) -> str:
    """Drop system questions and the speaker label from a rendered transcript."""

    kept = []
    for line in text.split("\n"):
        if line.startswith(ASSISTANT_PREFIX):
            continue
        if line.startswith(USER_PREFIX):
            line = line[len(USER_PREFIX):]
        kept.append(line)
    return "\n".join(kept)
