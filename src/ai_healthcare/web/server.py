"""DUY BẮC web UI (Trợ lý Y tế AI - 苏威威): a thin HTTP layer over ConversationService.

All decisions stay in ConversationService (safety screens, Commander,
agents); this module only stores conversation state per browser session and
serves the static page. Conversations are kept in memory for the life of the
server process: health text is never written to disk.

Run (PowerShell, repository root; needs Ollama and Qdrant):
    $env:PYTHONPATH = "src"; .\\.venv\\Scripts\\python.exe -m ai_healthcare.web.server
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from ai_healthcare.schemas.conversation import ConversationState
from ai_healthcare.services.input_guard import MAX_USER_MESSAGE_CHARS
from ai_healthcare.web.presenter import present

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
TABS = ("health", "symptom", "medication", "talk")
MAX_CONVERSATIONS = 200


@dataclass
class Conversation:
    id: str
    tab: str
    state: ConversationState
    title: str = "Cuộc trò chuyện mới"
    messages: list[dict[str, Any]] = field(default_factory=list)
    updated: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "tab": self.tab, "title": self.title, "updated": self.updated}


class ConversationStore:
    def __init__(self) -> None:
        self._items: dict[str, Conversation] = {}
        self._lock = threading.Lock()

    def create(self, tab: str) -> Conversation:
        conversation_id = uuid.uuid4().hex
        conversation = Conversation(id=conversation_id, tab=tab, state=ConversationState.new(conversation_id))
        with self._lock:
            if len(self._items) >= MAX_CONVERSATIONS:
                oldest = min(self._items.values(), key=lambda c: c.updated)
                del self._items[oldest.id]
            self._items[conversation_id] = conversation
        return conversation

    def get(self, conversation_id: str) -> Conversation | None:
        with self._lock:
            return self._items.get(conversation_id)

    def delete(self, conversation_id: str) -> bool:
        with self._lock:
            return self._items.pop(conversation_id, None) is not None

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self._items.values(), key=lambda c: c.updated, reverse=True)
        return [c.summary() for c in items if c.messages]


def _title(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= 48 else text[:47].rstrip() + "…"


def create_app(service_factory: Callable[[], Any]) -> Starlette:
    """``service_factory`` returns an object with ``handle_turn(state, message)``."""
    store = ConversationStore()
    holder: dict[str, Any] = {}
    # One worker thread builds the runtime and runs every turn: the medication
    # store keeps a SQLite connection that only its creating thread may use,
    # and the local GPU serves one generation at a time anyway.
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="web-turn")

    def service() -> Any:
        if "service" not in holder:
            holder["service"] = service_factory()
        return holder["service"]

    async def index(_: Request) -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    async def list_conversations(_: Request) -> JSONResponse:
        return JSONResponse({"conversations": store.list()})

    async def new_conversation(request: Request) -> JSONResponse:
        body = await _json(request)
        tab = body.get("tab") if body.get("tab") in TABS else "health"
        return JSONResponse(store.create(tab).summary())

    async def get_conversation(request: Request) -> JSONResponse:
        conversation = store.get(request.path_params["cid"])
        if conversation is None:
            return JSONResponse({"error": "not_found"}, status_code=404)
        return JSONResponse({**conversation.summary(), "messages": conversation.messages})

    async def delete_conversation(request: Request) -> JSONResponse:
        return JSONResponse({"deleted": store.delete(request.path_params["cid"])})

    async def send(request: Request) -> JSONResponse:
        conversation = store.get(request.path_params["cid"])
        if conversation is None:
            return JSONResponse({"error": "not_found"}, status_code=404)
        body = await _json(request)
        message = body.get("message")
        if not isinstance(message, str) or not message.strip():
            return JSONResponse({"error": "empty_message"}, status_code=400)
        if len(message) > MAX_USER_MESSAGE_CHARS:
            return JSONResponse({"error": "too_long"}, status_code=400)

        def run() -> dict[str, Any]:
            with conversation.lock:  # one turn at a time per conversation
                try:
                    result = service().handle_turn(conversation.state, message)
                    reply = present(result)
                    conversation.state = result.state
                except Exception as exc:  # never leak internals to the page
                    logger.warning("turn failed: %s", type(exc).__name__)
                    reply = {"kind": "error", "meta": {"agents": [], "agent_labels": []},
                             "blocks": [{"type": "text", "level": "warning",
                                         "text": "Hệ thống gặp lỗi khi xử lý yêu cầu. Vui lòng thử lại."}]}
                if not conversation.messages:
                    conversation.title = _title(message)
                conversation.messages.append({"role": "user", "text": message})
                conversation.messages.append({"role": "assistant", **reply})
                conversation.updated = time.time()
                return reply

        reply = await asyncio.get_running_loop().run_in_executor(worker, run)
        return JSONResponse({"conversation": conversation.summary(), "reply": reply})

    routes = [
        Route("/", index),
        Route("/api/conversations", list_conversations, methods=["GET"]),
        Route("/api/conversations", new_conversation, methods=["POST"]),
        Route("/api/conversations/{cid}", get_conversation, methods=["GET"]),
        Route("/api/conversations/{cid}", delete_conversation, methods=["DELETE"]),
        Route("/api/conversations/{cid}/messages", send, methods=["POST"]),
        Mount("/static", StaticFiles(directory=STATIC_DIR), name="static"),
    ]
    app = Starlette(routes=routes)
    app.state.warm_up = lambda: worker.submit(service).result()
    return app


async def _json(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


def main() -> None:
    import argparse

    import uvicorn

    from ai_healthcare.services.runtime import RuntimeConfig, build_runtime

    parser = argparse.ArgumentParser(description="DUY BẮC web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("ai_healthcare").setLevel(logging.INFO)  # reason codes only, never user text
    runtimes: list[Any] = []

    def build() -> Any:
        runtime = build_runtime(RuntimeConfig.from_env())
        runtimes.append(runtime)
        return runtime.service

    app = create_app(build)
    app.state.warm_up()  # build on the worker thread; fail fast if Ollama/Qdrant are missing
    print(f"DUY BẮC: http://{args.host}:{args.port}", flush=True)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        for runtime in runtimes:
            runtime.close()


if __name__ == "__main__":
    main()
