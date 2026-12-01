import json

import httpx
import pytest

from ai_healthcare.providers.ollama_provider import OllamaHTTPError, OllamaProvider


def _client(statuses):
    calls = []

    def handler(request):
        calls.append(request)
        status = statuses[min(len(calls) - 1, len(statuses) - 1)]
        if status != 200:
            return httpx.Response(status, json={"error": "model failed to load"})
        return httpx.Response(200, json={"message": {"content": json.dumps({"ok": True})}, "done": True})

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_server_error_is_retried_then_succeeds():
    client, calls = _client([500, 500, 200])
    provider = OllamaProvider(client=client, retry_delay_seconds=0)
    assert json.loads(provider.generate_json("s", "u", {"type": "object"})) == {"ok": True}
    assert len(calls) == 3


def test_server_error_gives_up_after_retries():
    client, calls = _client([500])
    provider = OllamaProvider(client=client, retry_delay_seconds=0, server_error_retries=2)
    with pytest.raises(OllamaHTTPError):
        provider.generate_json("s", "u", {"type": "object"})
    assert len(calls) == 3


def test_client_error_is_not_retried():
    client, calls = _client([400])
    provider = OllamaProvider(client=client, retry_delay_seconds=0)
    with pytest.raises(OllamaHTTPError):
        provider.generate_json("s", "u", {"type": "object"})
    assert len(calls) == 1
