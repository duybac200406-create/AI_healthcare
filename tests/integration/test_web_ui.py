"""Web UI: API and presenter, on the scripted ConversationService rig."""

import importlib.util
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from ai_healthcare.web.server import create_app
from ai_healthcare.web.store import AppStore

_spec = importlib.util.spec_from_file_location(
    "conversation_rig", Path(__file__).resolve().parent / "test_conversation_service.py")
_rig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rig)


DB = None


@pytest.fixture(autouse=True)
def _db(tmp_path):
    global DB
    DB = tmp_path / "app.sqlite3"


def logged_in(app, username="nguoi.dung", password="matkhau123"):
    client = TestClient(app)
    response = client.post("/api/auth/register", json={"username": username, "password": password,
                                                       "display_name": "Người dùng"})
    assert response.status_code == 200, response.text
    return client


def build(service_factory, **kwargs):
    return create_app(service_factory, store=AppStore(DB), **kwargs)


def make_client(**rig_kwargs):
    rig = _rig.Rig(**rig_kwargs)
    return logged_in(build(lambda: rig.service)), rig


def _new(client, tab="health"):
    response = client.post("/api/conversations", json={"tab": tab})
    assert response.status_code == 200
    return response.json()["id"]


def test_pages_require_login_and_static_assets_are_served():
    anonymous = TestClient(build(lambda: None))
    assert anonymous.get("/", follow_redirects=False).headers["location"] == "/login"
    assert anonymous.get("/api/conversations").status_code == 401
    assert "VẠN PHÚC" in anonymous.get("/login").text
    client, _ = make_client()
    page = client.get("/")
    assert page.status_code == 200 and "VẠN PHÚC" in page.text
    for asset in ("app.js", "styles.css", "logo.svg", "login.js", "profile.js"):
        assert client.get(f"/static/{asset}").status_code == 200


def test_general_question_shows_claims_with_numbered_sources_and_the_agent_that_ran():
    client, _ = make_client()
    cid = _new(client)
    reply = client.post(f"/api/conversations/{cid}/messages", json={"message": "[info] general question"}).json()["reply"]
    medical = [b for b in reply["blocks"] if b["type"] == "medical"][0]
    assert medical["claims"] and medical["claims"][0]["refs"] == [1]
    assert medical["sources"][0]["n"] == 1
    assert reply["meta"]["agents"] == ["medical_rag"]


def test_conversation_state_carries_over_between_turns_and_history_is_listed():
    client, rig = make_client()
    cid = _new(client, "symptom")
    first = client.post(f"/api/conversations/{cid}/messages", json={"message": "I have symptom-X."}).json()
    assert first["reply"]["kind"] == "clarification"
    assert [b["type"] for b in first["reply"]["blocks"]] == ["questions"]
    second = client.post(f"/api/conversations/{cid}/messages", json={"message": "Since yesterday and it is severe."}).json()
    assert second["reply"]["kind"] == "answer"
    assert len(rig.cmd.calls) == 1  # the reply resumed the episode
    listed = client.get("/api/conversations").json()["conversations"]
    assert [c["id"] for c in listed] == [cid] and listed[0]["tab"] == "symptom"
    assert len(client.get(f"/api/conversations/{cid}").json()["messages"]) == 4


def test_emergency_shows_only_the_115_alert():
    client, _ = make_client(red_flag=True)
    cid = _new(client)
    reply = client.post(f"/api/conversations/{cid}/messages", json={"message": "Mẹ tôi vừa ngất xỉu trong bếp."}).json()["reply"]
    assert [b["type"] for b in reply["blocks"]] == ["alert"]
    assert reply["blocks"][0]["level"] == "emergency" and "115" in reply["blocks"][0]["text"]


def test_unaccented_message_shows_the_rewrite_request():
    client, _ = make_client()
    cid = _new(client)
    reply = client.post(f"/api/conversations/{cid}/messages", json={"message": "toi bi dau bung tu toi qua"}).json()["reply"]
    assert reply["blocks"][0]["type"] == "text" and "có dấu" in reply["blocks"][0]["text"]
    assert reply["meta"]["agents"] == []


def test_bad_requests_and_delete():
    client, _ = make_client()
    assert client.post("/api/conversations/nope/messages", json={"message": "x"}).status_code == 404
    cid = _new(client)
    assert client.post(f"/api/conversations/{cid}/messages", json={"message": "  "}).status_code == 400
    assert client.post(f"/api/conversations/{cid}/messages", json={"message": "x" * 9000}).status_code == 400
    assert client.delete(f"/api/conversations/{cid}").json() == {"deleted": True}
    assert client.get(f"/api/conversations/{cid}").status_code == 404


def test_a_failing_service_returns_a_safe_error_block():
    class Broken:
        def handle_turn(self, state, message):
            raise RuntimeError("secret internals")

    client = logged_in(build(lambda: Broken()))
    cid = _new(client)
    reply = client.post(f"/api/conversations/{cid}/messages", json={"message": "hello there"}).json()["reply"]
    assert reply["kind"] == "error" and "secret" not in str(reply)


def test_service_is_built_and_used_on_one_thread():
    # The medication store's SQLite connection only works on its creating thread.
    import threading

    _, rig = make_client()
    seen = []

    class Recording:
        def __init__(self):
            seen.append(threading.get_ident())

        def handle_turn(self, state, message):
            seen.append(threading.get_ident())
            return rig.service.handle_turn(state, message)

    client = logged_in(build(Recording), "mot.luong")
    for _ in range(2):
        cid = _new(client)
        client.post(f"/api/conversations/{cid}/messages", json={"message": "[info] general question"})
    assert len(seen) == 3 and len(set(seen)) == 1



def test_medication_tab_of_each_message_requires_the_medication_agent():
    """User decision 2026-12-11: the tab chosen when sending is enforced for Thuốc."""
    _, rig = make_client()
    calls = []

    class Recording:
        def handle_turn(self, state, message, **options):
            calls.append(options)
            return rig.service.handle_turn(state, message)

    client = logged_in(build(Recording), "tab.check")
    cid = _new(client)
    client.post(f"/api/conversations/{cid}/messages", json={"message": "[info] a", "tab": "medication"})
    client.post(f"/api/conversations/{cid}/messages", json={"message": "[info] b", "tab": "health"})
    client.post(f"/api/conversations/{cid}/messages", json={"message": "[info] c", "tab": "nonsense"})
    assert calls == [{"required_agent": "medication"}, {}, {}]

# ------------------------------------------------------------ accounts
def test_session_cookie_flags_and_logout():
    client, _ = make_client()
    raw = TestClient(build(lambda: None)).post(
        "/api/auth/register", json={"username": "cookie.chk", "password": "matkhau123"})
    cookie = raw.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert client.get("/api/me").json()["username"] == "nguoi.dung"
    client.post("/api/auth/logout")
    assert client.get("/api/me").status_code == 401


def test_login_with_wrong_password_is_rejected():
    app = build(lambda: None)
    logged_in(app, "dang.nhap")
    other = TestClient(app)
    assert other.post("/api/auth/login", json={"username": "dang.nhap", "password": "sai-mat-khau"}).status_code == 401
    assert other.post("/api/auth/login", json={"username": "dang.nhap", "password": "matkhau123"}).status_code == 200


def test_users_cannot_see_each_others_conversations_or_profiles():
    rig = _rig.Rig()
    app = build(lambda: rig.service)
    alice, bob = logged_in(app, "alice"), logged_in(app, "bob.b")
    cid = _new(alice)
    alice.post(f"/api/conversations/{cid}/messages", json={"message": "[info] general question"})
    alice.put("/api/profile", json={"sex": "nữ", "pregnant": True})
    assert bob.get(f"/api/conversations/{cid}").status_code == 404
    assert bob.post(f"/api/conversations/{cid}/messages", json={"message": "x"}).status_code == 404
    assert bob.delete(f"/api/conversations/{cid}").json() == {"deleted": False}
    assert bob.get("/api/conversations").json()["conversations"] == []
    assert bob.get("/api/profile").json()["pregnant"] is False


def test_history_survives_a_server_restart():
    rig = _rig.Rig()
    client = logged_in(build(lambda: rig.service), "luu.tru")
    cid = _new(client, "symptom")
    client.post(f"/api/conversations/{cid}/messages", json={"message": "I have symptom-X."})
    restarted = TestClient(build(lambda: rig.service))
    restarted.post("/api/auth/login", json={"username": "luu.tru", "password": "matkhau123"})
    data = restarted.get(f"/api/conversations/{cid}").json()
    assert len(data["messages"]) == 2
    # The open clarification episode resumes after the restart.
    second = restarted.post(f"/api/conversations/{cid}/messages", json={"message": "Since yesterday and it is severe."})
    assert second.json()["reply"]["kind"] == "answer"


def test_profile_validation_and_roundtrip():
    client, _ = make_client()
    bad = client.put("/api/profile", json={"sex": "nam", "pregnant": True})
    assert bad.status_code == 422
    good = {"sex": "nữ", "breastfeeding": True, "date_of_birth": "1995-04-02",
            "allergies": [{"text": "penicillin", "term": "penicillin", "rxcui": "70618"}],
            "current_medications": [{"text": "thuốc huyết áp gì đó"}], "chronic_conditions": ["tăng huyết áp"]}
    assert client.put("/api/profile", json=good).status_code == 200
    assert client.get("/api/profile").json()["allergies"][0]["rxcui"] == "70618"
    assert client.get("/api/me").json()["profile_empty"] is False


def test_profile_warnings_are_added_after_alerts_and_never_replace_the_answer():
    rig = _rig.Rig()
    checks = []

    def checker_factory(service):
        def check(profile, result):
            checks.append(profile.pregnant)
            return [{"type": "profile", "items": [{"level": "warning", "text": "Lưu ý theo hồ sơ"}]}]
        return check

    client = logged_in(build(lambda: rig.service, profile_checker=checker_factory))
    client.put("/api/profile", json={"sex": "nữ", "pregnant": True})
    cid = _new(client)
    reply = client.post(f"/api/conversations/{cid}/messages", json={"message": "[info] general question"}).json()["reply"]
    assert [b["type"] for b in reply["blocks"]] == ["profile", "medical"]
    assert checks == [True]


def test_profile_never_reaches_the_llm_providers():
    rig = _rig.Rig()
    client = logged_in(build(lambda: rig.service))
    client.put("/api/profile", json={"sex": "nữ", "pregnant": True, "chronic_conditions": ["BENH-BI-MAT-XYZ"],
                                     "allergies": [{"text": "DI-UNG-BI-MAT"}]})
    cid = _new(client)
    client.post(f"/api/conversations/{cid}/messages", json={"message": "I have symptom-X."})
    client.post(f"/api/conversations/{cid}/messages", json={"message": "Since yesterday and it is severe."})
    sent = " ".join(rig.cmd.calls + rig.sym.calls + rig.rag.calls)
    assert sent and "BENH-BI-MAT" not in sent and "DI-UNG-BI-MAT" not in sent


def test_each_profile_warning_is_shown_once_per_conversation_except_emergencies():
    rig = _rig.Rig()

    def checker_factory(service):
        def check(profile, result):
            return [{"type": "profile", "items": [
                {"level": "warning", "text": "Cảnh báo A"},
                {"level": "emergency", "text": "Cấp cứu B"},
            ]}]
        return check

    client = logged_in(build(lambda: rig.service, profile_checker=checker_factory))
    cid = _new(client)
    first = client.post(f"/api/conversations/{cid}/messages", json={"message": "[info] q1"}).json()["reply"]
    second = client.post(f"/api/conversations/{cid}/messages", json={"message": "[info] q2"}).json()["reply"]
    texts = lambda r: [i["text"] for b in r["blocks"] if b["type"] == "profile" for i in b["items"]]  # noqa: E731
    assert texts(first) == ["Cảnh báo A", "Cấp cứu B"]
    assert texts(second) == ["Cấp cứu B"]
    other = _new(client)  # a new conversation shows it again
    third = client.post(f"/api/conversations/{other}/messages", json={"message": "[info] q3"}).json()["reply"]
    assert texts(third) == ["Cảnh báo A", "Cấp cứu B"]


def test_streamed_turn_sends_fixed_progress_labels_then_the_same_reply():
    import json as _json
    from types import SimpleNamespace

    from ai_healthcare.services import call_trace
    from ai_healthcare.web.progress import DEFAULT_LABEL

    rig = _rig.Rig()
    handle = rig.service.handle_turn

    def handle_with_a_model_call(state, message, **kw):
        client = SimpleNamespace(post=lambda url, json: SimpleNamespace(status_code=200, json=lambda: {}))
        call_trace.timed_post(client, "http://x", {"model": "m"}, endpoint="chat", attempt=1)
        return handle(state, message, **kw)

    rig.service.handle_turn = handle_with_a_model_call
    client = logged_in(build(lambda: rig.service))
    cid = _new(client)
    plain = client.post(f"/api/conversations/{cid}/messages", json={"message": "[info] general question"}).json()
    response = client.post(f"/api/conversations/{cid}/messages",
                           json={"message": "[info] general question", "stream": True})
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [_json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert events[0] == {"type": "progress", "label": DEFAULT_LABEL}
    assert events[-1]["type"] == "done"
    assert events[-1]["reply"]["blocks"] == plain["reply"]["blocks"]
    # Only fixed labels travel before the answer: no user or model text.
    assert all(set(e) == {"type", "label"} for e in events[:-1])
