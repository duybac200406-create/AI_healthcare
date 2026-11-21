"""Retriever decorator that searches with the user's own words only."""

from __future__ import annotations

from typing import Any

from ai_healthcare.services.dialogue import user_text_only


class UserTextRetriever:
    def __init__(self, inner: Any) -> None:
        if not callable(getattr(inner, "retrieve", None)):
            raise TypeError("inner must implement retrieve().")
        self._inner = inner

    def retrieve(self, query: str, *args: Any, **kwargs: Any) -> Any:
        return self._inner.retrieve(user_text_only(query), *args, **kwargs)
