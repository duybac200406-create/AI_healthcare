"""Local accounts, sessions, profiles and conversation history in one SQLite file.

Contract: docs/architecture/profile_and_auth_contract_v1.md. Local research
prototype, not production authentication. Synthetic data only; the default
file is under data/local/ (git-ignored).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ai_healthcare.schemas.conversation import ConversationState
from ai_healthcare.schemas.profile import MedicalProfile

DEFAULT_APP_DB = Path("data/local/app/app.sqlite3")
SESSION_TTL = timedelta(days=7)
LOCKOUT_FAILURES = 5
LOCKOUT_SECONDS = 300
_USERNAME = re.compile(r"^[A-Za-z0-9._-]{3,32}$")
_SCRYPT = {"n": 2**14, "r": 8, "p": 1, "dklen": 32}

MSG_BAD_LOGIN = "Tên đăng nhập hoặc mật khẩu không đúng."
MSG_LOCKED = "Bạn đã nhập sai nhiều lần. Vui lòng thử lại sau 5 phút."

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    display_name TEXT NOT NULL,
    password_salt BLOB NOT NULL,
    password_hash BLOB NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS profiles (
    user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    profile_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    tab TEXT NOT NULL,
    title TEXT NOT NULL,
    state_json TEXT NOT NULL,
    messages_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS conversations_user ON conversations(user_id, updated_at);
"""


class AuthError(Exception):
    """A user-facing authentication or registration error (Vietnamese text)."""


@dataclass(frozen=True)
class User:
    id: str
    username: str
    display_name: str


@dataclass
class StoredConversation:
    id: str
    tab: str
    title: str
    state: ConversationState
    messages: list[dict[str, Any]] = field(default_factory=list)
    updated: float = 0.0

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "tab": self.tab, "title": self.title, "updated": self.updated}


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, **_SCRYPT)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()


class AppStore:
    def __init__(self, path: Path | str = DEFAULT_APP_DB) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.executescript(_SCHEMA)
            self._db.commit()
        self._failures: dict[str, list[float]] = {}

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _run(self, sql: str, args: tuple = (), *, fetch: str | None = None) -> Any:
        with self._lock:
            cursor = self._db.execute(sql, args)
            result = cursor.fetchone() if fetch == "one" else cursor.fetchall() if fetch == "all" else cursor.rowcount
            self._db.commit()
            return result

    # ------------------------------------------------------------ accounts
    def register(self, username: str, password: str, display_name: str) -> User:
        username = (username or "").strip()
        display_name = " ".join((display_name or "").split()) or username
        if not _USERNAME.match(username):
            raise AuthError("Tên đăng nhập gồm 3–32 ký tự: chữ không dấu, số, dấu chấm, gạch dưới hoặc gạch ngang.")
        if not isinstance(password, str) or not 8 <= len(password) <= 128:
            raise AuthError("Mật khẩu cần từ 8 đến 128 ký tự.")
        if len(display_name) > 60:
            raise AuthError("Tên hiển thị tối đa 60 ký tự.")
        salt = secrets.token_bytes(16)
        user = User(id=uuid.uuid4().hex, username=username, display_name=display_name)
        try:
            self._run(
                "INSERT INTO users (id, username, display_name, password_salt, password_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (user.id, username, display_name, salt, _hash_password(password, salt),
                 datetime.now(timezone.utc).isoformat()),
            )
        except sqlite3.IntegrityError:
            raise AuthError("Tên đăng nhập này đã có người dùng.") from None
        return user

    def authenticate(self, username: str, password: str) -> User:
        key = (username or "").strip().casefold()
        now = time.time()
        recent = [t for t in self._failures.get(key, []) if now - t < LOCKOUT_SECONDS]
        self._failures[key] = recent
        if len(recent) >= LOCKOUT_FAILURES:
            raise AuthError(MSG_LOCKED)
        row = self._run("SELECT * FROM users WHERE username = ?", (key,), fetch="one")
        # Hash even for an unknown user, so both failures cost the same time.
        salt = row["password_salt"] if row else b"\0" * 16
        expected = row["password_hash"] if row else b"\0" * 32
        ok = hmac.compare_digest(_hash_password(password or "", salt), expected) and row is not None
        if not ok:
            self._failures[key].append(now)
            raise AuthError(MSG_BAD_LOGIN)
        self._failures.pop(key, None)
        return User(id=row["id"], username=row["username"], display_name=row["display_name"])

    def create_session(self, user_id: str, *, ttl: timedelta = SESSION_TTL) -> str:
        token = secrets.token_urlsafe(32)
        self._run("INSERT INTO sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                  (_token_hash(token), user_id, time.time() + ttl.total_seconds()))
        return token

    def user_for_session(self, token: str | None) -> User | None:
        if not token or len(token) > 200 or not token.isascii():
            return None
        row = self._run(
            """SELECT u.id, u.username, u.display_name, s.expires_at FROM sessions s
               JOIN users u ON u.id = s.user_id WHERE s.token_hash = ?""",
            (_token_hash(token),), fetch="one",
        )
        if row is None:
            return None
        if row["expires_at"] < time.time():
            self.delete_session(token)
            return None
        return User(id=row["id"], username=row["username"], display_name=row["display_name"])

    def delete_session(self, token: str) -> None:
        if token and token.isascii():
            self._run("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))

    # ------------------------------------------------------------- profile
    def get_profile(self, user_id: str) -> MedicalProfile:
        row = self._run("SELECT profile_json FROM profiles WHERE user_id = ?", (user_id,), fetch="one")
        return MedicalProfile.model_validate_json(row["profile_json"]) if row else MedicalProfile()

    def save_profile(self, user_id: str, profile: MedicalProfile) -> None:
        self._run(
            """INSERT INTO profiles (user_id, profile_json, updated_at) VALUES (?, ?, ?)
               ON CONFLICT(user_id) DO UPDATE SET profile_json = excluded.profile_json, updated_at = excluded.updated_at""",
            (user_id, profile.model_dump_json(), time.time()),
        )

    # ------------------------------------------------------- conversations
    def create_conversation(self, user_id: str, tab: str) -> StoredConversation:
        conversation_id = uuid.uuid4().hex
        conv = StoredConversation(id=conversation_id, tab=tab, title="Cuộc trò chuyện mới",
                                  state=ConversationState.new(conversation_id), updated=time.time())
        self._run(
            "INSERT INTO conversations (id, user_id, tab, title, state_json, messages_json, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (conv.id, user_id, tab, conv.title, conv.state.model_dump_json(), "[]", conv.updated),
        )
        return conv

    def get_conversation(self, user_id: str, conversation_id: str) -> StoredConversation | None:
        row = self._run("SELECT * FROM conversations WHERE id = ? AND user_id = ?",
                        (conversation_id, user_id), fetch="one")
        if row is None:
            return None
        return StoredConversation(
            id=row["id"], tab=row["tab"], title=row["title"],
            state=ConversationState.model_validate_json(row["state_json"]),
            messages=json.loads(row["messages_json"]), updated=row["updated_at"],
        )

    def save_conversation(self, user_id: str, conversation_id: str, *, state: ConversationState,
                          title: str, messages: list[dict[str, Any]]) -> None:
        self._run(
            """UPDATE conversations SET state_json = ?, title = ?, messages_json = ?, updated_at = ?
               WHERE id = ? AND user_id = ?""",
            (state.model_dump_json(), title, json.dumps(messages, ensure_ascii=False), time.time(),
             conversation_id, user_id),
        )

    def list_conversations(self, user_id: str) -> list[StoredConversation]:
        rows = self._run(
            """SELECT id, tab, title, updated_at FROM conversations
               WHERE user_id = ? AND messages_json != '[]' ORDER BY updated_at DESC LIMIT 200""",
            (user_id,), fetch="all",
        )
        return [StoredConversation(id=r["id"], tab=r["tab"], title=r["title"],
                                   state=ConversationState.new(r["id"]), updated=r["updated_at"]) for r in rows]

    def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        return self._run("DELETE FROM conversations WHERE id = ? AND user_id = ?",
                         (conversation_id, user_id)) > 0

    def delete_all_conversations(self, user_id: str) -> int:
        return self._run("DELETE FROM conversations WHERE user_id = ?", (user_id,))
