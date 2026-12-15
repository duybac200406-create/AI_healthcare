"""Per-call trace of every Ollama request (chat and embeddings), one JSONL line
per HTTP attempt plus one summary line per conversation turn.

Privacy: no prompt or response text is ever written, only sizes, token counts,
durations, the HTTP status and which pipeline step made the call. The file
lives under data/local/ (git-ignored).

Off by default (unit tests and scripts write nothing); the web server turns it
on. ``AI_HEALTHCARE_TRACE`` = ``off`` disables it, any other value is the file
path to write to.

Added 2026-12-12 after a 162 s turn that could not be explained afterwards:
the step, model load time and retries of each call were not recorded anywhere.
"""

from __future__ import annotations

import contextvars
import json
import os
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

DEFAULT_TRACE_PATH = Path(__file__).resolve().parents[3] / "data" / "local" / "traces" / "ollama_calls.jsonl"
ENV_VAR = "AI_HEALTHCARE_TRACE"

_lock = threading.Lock()
_path: Path | None = None
_turn: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("call_trace_turn", default=None)
# Progress listener of the current turn (lever A, 2026-12-15): told the
# pipeline module of each model call as it starts; never any text.
_progress: contextvars.ContextVar[Callable[[str], None] | None] = contextvars.ContextVar(
    "call_trace_progress", default=None)
# Frames in these packages are plumbing, not the pipeline step that asked for the call.
_PLUMBING = ("/providers/", "/services/call_trace.py")


def enable(default_path: Path | str = DEFAULT_TRACE_PATH) -> Path | None:
    """Turn tracing on (unless the env var says off). Returns the file path or None."""
    global _path
    value = os.environ.get(ENV_VAR, "").strip()
    if value.lower() == "off":
        _path = None
        return None
    _path = Path(value) if value else Path(default_path)
    _path.parent.mkdir(parents=True, exist_ok=True)
    return _path


def disable() -> None:
    global _path
    _path = None


def enabled() -> bool:
    return _path is not None


def _write(record: dict[str, Any]) -> None:
    path = _path
    if path is None:
        return
    line = json.dumps(record, ensure_ascii=False)
    with _lock:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _step() -> str:
    """First three pipeline frames (module:function) above the HTTP call."""
    names: list[str] = []
    for frame in reversed(traceback.extract_stack()):
        filename = frame.filename.replace("\\", "/")
        if "/ai_healthcare/" not in filename or any(p in filename for p in _PLUMBING):
            continue
        names.append(f"{filename.split('/ai_healthcare/', 1)[1]}:{frame.name}")
        if len(names) == 3:
            break
    return " < ".join(names) or "?"


def record_call(
    *,
    endpoint: str,
    payload: dict[str, Any],
    response: Any | None,
    seconds: float,
    attempt: int,
    error: str | None = None,
) -> None:
    """Record one HTTP attempt. Never raises: tracing must not break a call."""
    if _path is None:
        return
    try:
        turn = _turn.get()
        options = payload.get("options") or {}
        messages = payload.get("messages") or []
        inputs = payload.get("input") or []
        record: dict[str, Any] = {
            "type": "call",
            "ts": round(time.time(), 3),
            "turn": turn["id"] if turn else None,
            "t": round(time.perf_counter() - turn["start"], 2) if turn else None,
            "step": _step(),
            "endpoint": endpoint,
            "model": payload.get("model"),
            "attempt": attempt,
            "status": getattr(response, "status_code", None),
            "sec": round(seconds, 3),
            "in_chars": (sum(len(m.get("content") or "") for m in messages)
                         if messages else sum(len(x) for x in inputs if isinstance(x, str))),
            "num_ctx": options.get("num_ctx"),
            "num_predict": options.get("num_predict"),
        }
        if error:
            record["error"] = error
        if response is not None and getattr(response, "status_code", 500) < 400:
            data = response.json()
            if isinstance(data, dict):
                for key in ("prompt_eval_count", "eval_count"):
                    if isinstance(data.get(key), int):
                        record[key] = data[key]
                for key in ("load_duration", "prompt_eval_duration", "eval_duration", "total_duration"):
                    if isinstance(data.get(key), (int, float)):
                        record[key.replace("_duration", "_s")] = round(data[key] / 1e9, 3)
        if turn is not None:
            turn["calls"] += 1
            turn["http_s"] += seconds
            turn["load_s"] += record.get("load_s", 0.0)
            if attempt > 1:
                turn["retries"] += 1
            if record["status"] is None or record["status"] >= 400:
                turn["errors"] += 1
        _write(record)
    except Exception:  # noqa: BLE001 - tracing never breaks the pipeline
        pass


@contextmanager
def progress_scope(callback: Callable[[str], None]) -> Iterator[None]:
    """Call ``callback(module)`` (e.g. ``agents/medical_rag.py``) when a model call starts."""
    token = _progress.set(callback)
    try:
        yield
    finally:
        _progress.reset(token)


def _notify_progress() -> None:
    callback = _progress.get()
    if callback is None:
        return
    try:
        callback(_step().split(" < ", 1)[0].split(":", 1)[0])
    except Exception:  # noqa: BLE001 - progress never breaks the pipeline
        pass


def timed_post(client: Any, url: str, payload: dict[str, Any], *, endpoint: str, attempt: int) -> Any:
    """``client.post(url, json=payload)`` with the attempt recorded (also on error)."""
    if attempt == 1:
        _notify_progress()
    started = time.perf_counter()
    try:
        response = client.post(url, json=payload)
    except Exception as exc:
        record_call(endpoint=endpoint, payload=payload, response=None,
                    seconds=time.perf_counter() - started, attempt=attempt, error=type(exc).__name__)
        raise
    record_call(endpoint=endpoint, payload=payload, response=response,
                seconds=time.perf_counter() - started, attempt=attempt)
    return response


@contextmanager
def turn_scope() -> Iterator[dict[str, Any]]:
    """Groups the calls of one conversation turn; the caller may add fields
    (kind, agents) to the yielded dict before it is written on exit."""
    turn = {"id": uuid.uuid4().hex[:12], "start": time.perf_counter(),
            "calls": 0, "http_s": 0.0, "load_s": 0.0, "retries": 0, "errors": 0}
    token = _turn.set(turn)
    try:
        yield turn
    finally:
        _turn.reset(token)
        if _path is not None:
            try:
                summary = {"type": "turn", "ts": round(time.time(), 3), "turn": turn["id"],
                           "sec": round(time.perf_counter() - turn["start"], 2),
                           "calls": turn["calls"], "http_s": round(turn["http_s"], 2),
                           "load_s": round(turn["load_s"], 2), "retries": turn["retries"],
                           "errors": turn["errors"]}
                summary.update({k: v for k, v in turn.items()
                                if k not in {"id", "start", "calls", "http_s", "load_s", "retries", "errors"}})
                _write(summary)
            except Exception:  # noqa: BLE001
                pass
