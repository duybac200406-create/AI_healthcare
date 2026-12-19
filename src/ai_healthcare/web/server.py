"""VẠN PHÚC web UI (Trợ lý Y tế AI): a thin HTTP layer over ConversationService.

All decisions stay in ConversationService (safety screens, Commander,
agents). This module handles local accounts, per-user conversation history
and the simulated medical profile (contract:
docs/architecture/profile_and_auth_contract_v1.md). The profile is never
passed to an agent; ``profile_checker`` may only add a warning block after
the turn. Synthetic data only; the database is under data/local/ (git-ignored).

Run (PowerShell, repository root; needs Ollama and Qdrant):
    $env:PYTHONPATH = "src"; .\\.venv\\Scripts\\python.exe -m ai_healthcare.web.server
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from ai_healthcare.schemas.profile import MedicalProfile
from ai_healthcare.services import call_trace
from ai_healthcare.services.input_guard import MAX_USER_MESSAGE_CHARS
from ai_healthcare.web.presenter import otc_block, present
from ai_healthcare.web.progress import progress_label
from ai_healthcare.web.store import DEFAULT_APP_DB, SESSION_TTL, AppStore, AuthError, User

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
TABS = ("health", "symptom", "medication", "talk")
COOKIE = "db_session"
MSG_TURN_ERROR = "Hệ thống gặp lỗi khi xử lý yêu cầu. Vui lòng thử lại."

ProfileChecker = Callable[[MedicalProfile, Any], list[dict[str, Any]]]


def _title(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= 48 else text[:47].rstrip() + "…"


def create_app(
    service_factory: Callable[[], Any],
    *,
    store: AppStore,
    profile_checker: Callable[[Any], ProfileChecker | None] | None = None,
) -> Starlette:
    """``service_factory`` returns an object with ``handle_turn(state, message)``
    (and optionally ``preview_medication(text)``). ``profile_checker`` receives
    that service and returns a function (profile, TurnResult) -> warning blocks."""
    holder: dict[str, Any] = {}
    # One worker thread builds the runtime and runs every turn: the medication
    # store keeps a SQLite connection that only its creating thread may use,
    # and the local GPU serves one generation at a time anyway.
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="web-turn")

    def service() -> Any:
        if "service" not in holder:
            holder["service"] = service_factory()
            holder["checker"] = profile_checker(holder["service"]) if profile_checker else None
        return holder["service"]

    async def on_worker(fn: Callable[[], Any]) -> Any:
        return await asyncio.get_running_loop().run_in_executor(worker, fn)

    def current_user(request: Request) -> User | None:
        return store.user_for_session(request.cookies.get(COOKIE))

    def unauthorized() -> JSONResponse:
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    def with_session(response: Response, user: User) -> Response:
        response.set_cookie(COOKIE, store.create_session(user.id), max_age=int(SESSION_TTL.total_seconds()),
                            httponly=True, samesite="strict", path="/")
        return response

    # ------------------------------------------------------------ pages
    async def index(request: Request) -> Response:
        if current_user(request) is None:
            return RedirectResponse("/login", status_code=303)
        return FileResponse(STATIC_DIR / "index.html")

    async def login_page(request: Request) -> Response:
        if current_user(request) is not None:
            return RedirectResponse("/", status_code=303)
        return FileResponse(STATIC_DIR / "login.html")

    async def profile_page(request: Request) -> Response:
        if current_user(request) is None:
            return RedirectResponse("/login", status_code=303)
        return FileResponse(STATIC_DIR / "profile.html")

    # ------------------------------------------------------------- auth
    async def register(request: Request) -> Response:
        body = await _json(request)
        try:
            user = store.register(str(body.get("username", "")), str(body.get("password", "")),
                                  str(body.get("display_name", "")))
        except AuthError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return with_session(JSONResponse(_user_json(user, store)), user)

    async def login(request: Request) -> Response:
        body = await _json(request)
        try:
            user = store.authenticate(str(body.get("username", "")), str(body.get("password", "")))
        except AuthError as exc:
            return JSONResponse({"error": str(exc)}, status_code=401)
        return with_session(JSONResponse(_user_json(user, store)), user)

    async def logout(request: Request) -> Response:
        store.delete_session(request.cookies.get(COOKIE, ""))
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE, path="/")
        return response

    async def me(request: Request) -> Response:
        user = current_user(request)
        return unauthorized() if user is None else JSONResponse(_user_json(user, store))

    # ---------------------------------------------------------- profile
    async def get_profile(request: Request) -> Response:
        user = current_user(request)
        if user is None:
            return unauthorized()
        return JSONResponse(store.get_profile(user.id).model_dump(mode="json"))

    async def put_profile(request: Request) -> Response:
        user = current_user(request)
        if user is None:
            return unauthorized()
        try:
            profile = MedicalProfile.model_validate(await _json(request))
        except ValidationError as exc:
            return JSONResponse({"error": "invalid_profile",
                                 "details": [".".join(map(str, e["loc"])) for e in exc.errors()]},
                                status_code=422)
        store.save_profile(user.id, profile)
        return JSONResponse(profile.model_dump(mode="json"))

    async def resolve_medicine(request: Request) -> Response:
        if current_user(request) is None:
            return unauthorized()
        text = str((await _json(request)).get("text", "")).strip()
        if not text or len(text) > 80:
            return JSONResponse({"error": "invalid_text"}, status_code=400)

        def run() -> dict[str, Any]:
            preview = getattr(service(), "preview_medication", None)
            exact, suggestions = preview(text) if callable(preview) else ((), ())
            return {"exact": [{"term": m.term, "rxcui": m.rxcui} for m in exact],
                    "suggestions": [{"term": s.match.term, "rxcui": s.match.rxcui} for s in suggestions]}

        return JSONResponse(await on_worker(run))

    # ---------------------------------------------------- conversations
    async def list_conversations(request: Request) -> Response:
        user = current_user(request)
        if user is None:
            return unauthorized()
        return JSONResponse({"conversations": [c.summary() for c in store.list_conversations(user.id)]})

    async def new_conversation(request: Request) -> Response:
        user = current_user(request)
        if user is None:
            return unauthorized()
        body = await _json(request)
        tab = body.get("tab") if body.get("tab") in TABS else "health"
        return JSONResponse(store.create_conversation(user.id, tab).summary())

    async def get_conversation(request: Request) -> Response:
        user = current_user(request)
        if user is None:
            return unauthorized()
        conv = store.get_conversation(user.id, request.path_params["cid"])
        if conv is None:
            return JSONResponse({"error": "not_found"}, status_code=404)
        return JSONResponse({**conv.summary(), "messages": conv.messages})

    async def delete_conversation(request: Request) -> Response:
        user = current_user(request)
        if user is None:
            return unauthorized()
        return JSONResponse({"deleted": store.delete_conversation(user.id, request.path_params["cid"])})

    async def delete_all(request: Request) -> Response:
        user = current_user(request)
        if user is None:
            return unauthorized()
        return JSONResponse({"deleted": store.delete_all_conversations(user.id)})

    async def send(request: Request) -> Response:
        user = current_user(request)
        if user is None:
            return unauthorized()
        cid = request.path_params["cid"]
        if store.get_conversation(user.id, cid) is None:
            return JSONResponse({"error": "not_found"}, status_code=404)
        body = await _json(request)
        message = body.get("message")
        body_tab = body.get("tab")  # the tab selected when this message was sent
        if not isinstance(message, str) or not message.strip():
            return JSONResponse({"error": "empty_message"}, status_code=400)
        if len(message) > MAX_USER_MESSAGE_CHARS:
            return JSONResponse({"error": "too_long"}, status_code=400)

        def run() -> dict[str, Any]:
            # Turns are serialised on the worker, so read-modify-write is safe.
            conv = store.get_conversation(user.id, cid)
            try:
                tab = body_tab if body_tab in TABS else conv.tab
                options = {"required_agent": "medication"} if tab == "medication" else {}
                result = service().handle_turn(conv.state, message, **options)
                reply = present(result)
                checker = holder.get("checker")
                if checker is not None:
                    try:
                        profile = store.get_profile(user.id)
                        warnings = checker(profile, result)
                        if result.patient is not None:
                            # Never the user's profile for a relative (B3, user
                            # decision 2026-12-19): say so instead.
                            warnings = _profile_not_applied(profile, result)
                    except Exception as exc:  # a check failure never hides the answer
                        logger.warning("profile check failed: %s", type(exc).__name__)
                        warnings = []
                    _insert_profile_blocks(reply, _not_yet_shown(warnings, conv.messages))
                try:  # tier 3/4: add-only, deterministic, never after a red flag
                    otc = otc_block(result, store.get_profile(user.id), message)
                except Exception as exc:  # a failure never hides the answer
                    logger.warning("otc block failed: %s", type(exc).__name__)
                    otc = None
                if otc is not None and otc.get("primary"):
                    # Medication tab: the Medication agent's answer comes first,
                    # after any 115/urgent alert and profile warning.
                    position = sum(1 for b in reply["blocks"] if b.get("type") in ("alert", "profile"))
                    reply["blocks"].insert(position, otc)
                elif otc is not None:
                    reply["blocks"].append(otc)
                conv.state = result.state
            except Exception as exc:  # never leak internals to the page
                logger.warning("turn failed: %s", type(exc).__name__)
                reply = {"kind": "error", "meta": {"agents": [], "agent_labels": []},
                         "blocks": [{"type": "text", "level": "warning", "text": MSG_TURN_ERROR}]}
            title = conv.title if conv.messages else _title(message)
            messages = [*conv.messages, {"role": "user", "text": message}, {"role": "assistant", **reply}]
            store.save_conversation(user.id, cid, state=conv.state, title=title, messages=messages)
            return {"conversation": {"id": cid, "tab": conv.tab, "title": title}, "reply": reply}

        if not body.get("stream"):
            return JSONResponse(await on_worker(run))
        return StreamingResponse(_streamed(on_worker, run), media_type="application/x-ndjson")

    routes = [
        Route("/", index),
        Route("/login", login_page),
        Route("/profile", profile_page),
        Route("/api/auth/register", register, methods=["POST"]),
        Route("/api/auth/login", login, methods=["POST"]),
        Route("/api/auth/logout", logout, methods=["POST"]),
        Route("/api/me", me, methods=["GET"]),
        Route("/api/profile", get_profile, methods=["GET"]),
        Route("/api/profile", put_profile, methods=["PUT"]),
        Route("/api/profile/resolve", resolve_medicine, methods=["POST"]),
        Route("/api/conversations", list_conversations, methods=["GET"]),
        Route("/api/conversations", new_conversation, methods=["POST"]),
        Route("/api/conversations", delete_all, methods=["DELETE"]),
        Route("/api/conversations/{cid}", get_conversation, methods=["GET"]),
        Route("/api/conversations/{cid}", delete_conversation, methods=["DELETE"]),
        Route("/api/conversations/{cid}/messages", send, methods=["POST"]),
        Mount("/static", StaticFiles(directory=STATIC_DIR), name="static"),
    ]
    app = Starlette(routes=routes)
    app.state.warm_up = lambda: worker.submit(service).result()
    return _NoStoreCache(app)


class _NoStoreCache:
    """Pages and static files are revalidated on every load ("no-cache" keeps
    ETag checks cheap), so a browser never mixes an old page with new scripts.
    API responses pass through unchanged."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.state = app.state

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["path"].startswith("/api/"):
            await self.app(scope, receive, send)
            return

        async def send_with_header(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                headers = [h for h in message.get("headers", []) if h[0].lower() != b"cache-control"]
                headers.append((b"cache-control", b"no-cache"))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_header)


async def _streamed(on_worker: Callable[[Callable[[], Any]], Any],
                    run: Callable[[], dict[str, Any]]) -> Any:
    """NDJSON: ``progress`` lines (fixed step labels) while the turn runs, then
    one ``done`` line with the same payload as the JSON endpoint. The answer
    itself is only sent once the whole turn, every check included, is over."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    last: list[str] = []

    def on_call(module: str) -> None:
        label = progress_label(module)
        if not last or last[-1] != label:
            last.append(label)
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "progress", "label": label})

    def run_with_progress() -> dict[str, Any]:
        with call_trace.progress_scope(on_call):
            return run()

    task = asyncio.ensure_future(on_worker(run_with_progress))
    while True:
        getter = asyncio.ensure_future(queue.get())
        done, _ = await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
        if getter in done:
            yield json.dumps(getter.result(), ensure_ascii=False) + "\n"
            continue
        getter.cancel()
        break
    while not queue.empty():
        yield json.dumps(queue.get_nowait(), ensure_ascii=False) + "\n"
    try:
        result = task.result()
    except Exception as exc:  # never leak internals to the page
        logger.warning("streamed turn failed: %s", type(exc).__name__)
        yield json.dumps({"type": "error"}) + "\n"
        return
    yield json.dumps({"type": "done", **result}, ensure_ascii=False) + "\n"


def _not_yet_shown(warnings: list[dict[str, Any]], messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A profile warning is shown once per conversation; emergency items always."""
    shown = {item.get("text") for m in messages if m.get("role") == "assistant"
             for block in m.get("blocks", []) if block.get("type") == "profile"
             for item in block.get("items", [])}
    kept = []
    for block in warnings:
        items = [i for i in block.get("items", []) if i.get("level") == "emergency" or i.get("text") not in shown]
        if items:
            kept.append({**block, "items": items})
    return kept


def _profile_not_applied(profile: Any, result: Any) -> list[dict[str, Any]]:
    """For a relative: one note that the user's profile was not used, after an
    answer the profile could have touched (shown once per conversation)."""
    from ai_healthcare.orchestration.patient import profile_not_applied_note

    touched = result.kind == "answer" and (
        result.symptom_output is not None or result.medication_output is not None
        or result.red_flag_output is not None)
    if profile.is_empty or not touched:
        return []
    return [{"type": "profile", "items": [{"level": "info", "text": profile_not_applied_note(result.patient)}]}]


def _insert_profile_blocks(reply: dict[str, Any], warnings: list[dict[str, Any]]) -> None:
    """Add-only: profile blocks go after any 115/urgent alert, before the answer."""
    if not warnings:
        return
    blocks = reply["blocks"]
    position = sum(1 for b in blocks if b.get("type") == "alert")
    blocks[position:position] = warnings


def _user_json(user: User, store: AppStore) -> dict[str, Any]:
    return {"username": user.username, "display_name": user.display_name,
            "profile_empty": store.get_profile(user.id).is_empty}


async def _json(request: Request) -> dict[str, Any]:
    # JSON bodies only: with a SameSite=Strict cookie this also blocks
    # cross-site form posts.
    if "application/json" not in request.headers.get("content-type", ""):
        return {}
    try:
        body = await request.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


def main() -> None:
    import argparse

    import uvicorn

    from ai_healthcare.services.runtime import RuntimeConfig, build_runtime
    from ai_healthcare.web.profile_checks import build_profile_checker

    parser = argparse.ArgumentParser(description="VẠN PHÚC web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", default=str(DEFAULT_APP_DB), help="accounts/profile/history SQLite file")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):  # the name has letters outside cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("ai_healthcare").setLevel(logging.INFO)  # reason codes only, never user text
    from ai_healthcare.services import call_trace

    trace_path = call_trace.enable()  # sizes/tokens/durations per Ollama call, never text
    runtimes: list[Any] = []

    def build() -> Any:
        runtime = build_runtime(RuntimeConfig.from_env())
        runtimes.append(runtime)
        return runtime.service

    store = AppStore(args.db)
    app = create_app(build, store=store, profile_checker=build_profile_checker)
    app.state.warm_up()  # build on the worker thread; fail fast if Ollama/Qdrant are missing
    print(f"VẠN PHÚC: http://{args.host}:{args.port}", flush=True)
    if trace_path is not None:
        print(f"Call trace: {trace_path}", flush=True)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        for runtime in runtimes:
            runtime.close()
        store.close()


if __name__ == "__main__":
    main()
