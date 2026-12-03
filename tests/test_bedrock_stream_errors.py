from __future__ import annotations

import json
import sys
import types

from aiohttp.test_utils import TestClient, TestServer

from codex_shim.server import ShimServer


MODEL = "anthropic.test-v1:0"


def _settings(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "model": MODEL,
                        "display_name": "Bedrock test",
                        "provider": "bedrock",
                        "base_url": "https://bedrock.invalid",
                        "aws_profile": "search-logs",
                        "aws_region": "us-east-1",
                    }
                ]
            }
        )
    )
    return path


def _events(text: str) -> list[dict]:
    return [
        json.loads(line[6:])
        for line in text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def _chunk(event: dict) -> dict:
    return {"chunk": {"bytes": json.dumps(event).encode()}}


async def _post(tmp_path, monkeypatch, session_factory):
    monkeypatch.setitem(
        sys.modules,
        "boto3",
        types.SimpleNamespace(Session=session_factory),
    )
    client = TestClient(TestServer(ShimServer(_settings(tmp_path)).app()))
    await client.start_server()
    response = await client.post(
        "/v1/responses",
        json={
            "model": MODEL,
            "stream": True,
            "input": "hello",
        },
    )
    return client, response


async def test_profile_initialization_failure_is_json_502_without_sse_created(
    tmp_path, monkeypatch
):
    def fail_session(*, profile_name):
        assert profile_name == "search-logs"
        raise RuntimeError("profile search-logs missing")

    client, response = await _post(tmp_path, monkeypatch, fail_session)
    try:
        assert response.status == 502
        assert response.content_type == "application/json"
        payload = await response.json()
        assert payload == {
            "error": {
                "type": "server_error",
                "code": "bedrock_configuration_error",
                "message": (
                    "Bedrock initialization failed: profile search-logs missing"
                ),
            }
        }
        assert "response.created" not in await response.text()
    finally:
        await client.close()


async def test_invoke_failure_emits_response_failed_with_created_id(
    tmp_path, monkeypatch
):
    class Session:
        def __init__(self, *, profile_name):
            assert profile_name == "search-logs"

        def client(self, service_name, **kwargs):
            assert service_name == "bedrock-runtime"
            return self

        def invoke_model_with_response_stream(self, **kwargs):
            raise RuntimeError("invoke rejected")

    client, response = await _post(tmp_path, monkeypatch, Session)
    try:
        assert response.status == 200
        events = _events(await response.text())
        created = next(event for event in events if event["type"] == "response.created")
        failed = next(event for event in events if event["type"] == "response.failed")

        assert failed["response"]["id"] == created["response"]["id"]
        assert failed["response"]["object"] == "response"
        assert failed["response"]["model"] == created["response"]["model"]
        assert failed["response"]["status"] == "failed"
        assert failed["response"]["error"] == {
            "code": "server_error",
            "message": "Bedrock invocation failed: invoke rejected",
        }
        assert not any(event["type"] == "response.completed" for event in events)
    finally:
        await client.close()


async def test_successful_anthropic_chunks_still_emit_response_completed(
    tmp_path, monkeypatch
):
    chunks = [
        _chunk(
            {
                "type": "message_start",
                "message": {"usage": {"input_tokens": 1}},
            }
        ),
        _chunk(
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            }
        ),
        _chunk(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "ok"},
            }
        ),
        _chunk({"type": "content_block_stop", "index": 0}),
        _chunk(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 1},
            }
        ),
        _chunk({"type": "message_stop"}),
    ]

    class Session:
        def __init__(self, *, profile_name):
            assert profile_name == "search-logs"

        def client(self, service_name, **kwargs):
            assert service_name == "bedrock-runtime"
            return self

        def invoke_model_with_response_stream(self, **kwargs):
            return {"body": chunks}

    client, response = await _post(tmp_path, monkeypatch, Session)
    try:
        assert response.status == 200
        events = _events(await response.text())
        completed = [
            event for event in events if event["type"] == "response.completed"
        ]
        assert len(completed) == 1
        assert completed[0]["response"]["status"] == "completed"
        assert not any(event["type"] == "response.failed" for event in events)
    finally:
        await client.close()
