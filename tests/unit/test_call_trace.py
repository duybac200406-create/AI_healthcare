import json

import httpx
import pytest

from ai_healthcare.providers.ollama_provider import OllamaProvider
from ai_healthcare.services import call_trace


@pytest.fixture
def trace_file(tmp_path, monkeypatch):
    monkeypatch.delenv(call_trace.ENV_VAR, raising=False)
    path = call_trace.enable(tmp_path / "trace.jsonl")
    yield path
    call_trace.disable()


def _records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _ollama(handler):
    return OllamaProvider(client=httpx.Client(transport=httpx.MockTransport(handler)), retry_delay_seconds=0)


OK = {"message": {"content": '{"a": 1}'}, "prompt_eval_count": 120, "eval_count": 7,
      "load_duration": 2_500_000_000, "prompt_eval_duration": 400_000_000, "eval_duration": 100_000_000}


def test_call_and_turn_recorded_without_text(trace_file):
    provider = _ollama(lambda request: httpx.Response(200, json=OK))
    with call_trace.turn_scope() as turn:
        provider.generate_json("SECRET SYSTEM", "SECRET USER bị cảm", {"type": "object"})
        turn["kind"] = "answer"
    call, summary = _records(trace_file)
    assert call["type"] == "call" and call["turn"] == summary["turn"]
    assert call["model"] == "qwen3:8b" and call["status"] == 200 and call["attempt"] == 1
    assert call["prompt_eval_count"] == 120 and call["eval_count"] == 7 and call["load_s"] == 2.5
    assert call["step"] == "?"  # the caller is outside the ai_healthcare package
    assert summary == {**summary, "type": "turn", "calls": 1, "load_s": 2.5, "retries": 0, "kind": "answer"}
    assert "SECRET" not in trace_file.read_text(encoding="utf-8")
    assert "cảm" not in trace_file.read_text(encoding="utf-8")


def test_server_error_retries_are_each_recorded(trace_file):
    responses = iter([httpx.Response(500, json={"error": "loading"}), httpx.Response(200, json=OK)])
    provider = _ollama(lambda request: next(responses))
    with call_trace.turn_scope():
        provider.generate_json("s", "u", {"type": "object"})
    first, second, summary = _records(trace_file)
    assert (first["status"], first["attempt"]) == (500, 1)
    assert (second["status"], second["attempt"]) == (200, 2)
    assert summary["retries"] == 1


def test_disabled_writes_nothing(tmp_path):
    call_trace.disable()
    provider = _ollama(lambda request: httpx.Response(200, json=OK))
    with call_trace.turn_scope():
        provider.generate_json("s", "u", {"type": "object"})
    assert list(tmp_path.iterdir()) == []


def test_env_off_keeps_tracing_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv(call_trace.ENV_VAR, "off")
    assert call_trace.enable(tmp_path / "t.jsonl") is None
    assert not call_trace.enabled()


def test_progress_scope_reports_the_pipeline_module_of_each_first_attempt():
    from types import SimpleNamespace

    from ai_healthcare.services import call_trace
    from ai_healthcare.web.progress import progress_label

    seen = []
    client = SimpleNamespace(post=lambda url, json: SimpleNamespace(status_code=200, json=lambda: {}))
    with call_trace.progress_scope(seen.append):
        call_trace.timed_post(client, "http://x", {"model": "m"}, endpoint="chat", attempt=1)
        call_trace.timed_post(client, "http://x", {"model": "m"}, endpoint="chat", attempt=2)  # retry: silent
    call_trace.timed_post(client, "http://x", {"model": "m"}, endpoint="chat", attempt=1)  # outside: silent
    assert len(seen) == 1
    assert progress_label("agents/medical_rag.py") == "Đang chọn thông tin từ tài liệu"
    assert progress_label("agents/medication_verifier.py") == "Đang đối chiếu với tài liệu"
    assert progress_label("agents/medication.py") == "Đang tra cứu thông tin thuốc"
    assert progress_label("services/medical_translator.py") == "Đang dịch sang tiếng Việt"
