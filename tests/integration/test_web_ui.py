"""bucki web UI: API and presenter, on the scripted ConversationService rig."""

import importlib.util
from pathlib import Path

from starlette.testclient import TestClient

from ai_healthcare.web.server import create_app

_spec = importlib.util.spec_from_file_location(
    "conversation_rig", Path(__file__).resolve().parent / "test_conversation_service.py")
_rig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rig)


def make_client(**rig_kwargs):
    rig = _rig.Rig(**rig_kwargs)
    return TestClient(create_app(lambda: rig.service)), rig


def _new(client, tab="health"):
    response = client.post("/api/conversations", json={"tab": tab})
    assert response.status_code == 200
    return response.json()["id"]


def test_index_and_static_assets_are_served():
    client, _ = make_client()
    page = client.get("/")
    assert page.status_code == 200 and "bucki" in page.text
    for asset in ("app.js", "styles.css", "logo.svg"):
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

    client = TestClient(create_app(lambda: Broken()))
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

    client = TestClient(create_app(Recording))
    for _ in range(2):
        cid = _new(client)
        client.post(f"/api/conversations/{cid}/messages", json={"message": "[info] general question"})
    assert len(seen) == 3 and len(set(seen)) == 1
