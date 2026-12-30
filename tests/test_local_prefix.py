import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from codex_shim import server as srv


def _settings_path(tmp_path):
    models = [
        ("local-qwen3-8-27b-fast", "qwen3.8:27b-fast"),
        ("local-qwen3-8-27b", "qwen3.8:27b"),
        ("local-qwen3-coder-next", "qwen3-coder-next:latest"),
    ]
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "slug": slug,
                        "model": model,
                        "provider": "generic-chat-completion-api",
                        "base_url": "http://ai.match.sh:11434/v1",
                        "api_key": "test-key",
                    }
                    for slug, model in models
                ]
            }
        )
    )
    return settings


def _response_json():
    return web.json_response(
        {
            "id": "resp_test",
            "object": "response",
            "status": "completed",
            "model": "qwen3.8:27b-fast",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                }
            ],
        }
    )


@pytest.mark.parametrize(
    ("text", "expected_platform"),
    [
        ("[local-qwen3.8:27b-fast] hello", "local-qwen3.8:27b-fast"),
        ("[local-qwen3.8:27b] hello", "local-qwen3.8:27b"),
        ("[local-qwen3-coder-next] hello", "local-qwen3-coder-next"),
    ],
)
def test_local_prefix_is_stripped(text, expected_platform):
    body, platform = srv._check_and_strip_platform_prefix({"input": text})

    assert platform == expected_platform
    assert body == {"input": "hello"}


def test_local_source_tag_is_stripped():
    assert (
        srv._strip_leading_source_tags("[local-qwen3.8:27b-fast] hello")
        == "hello"
    )


@pytest.mark.parametrize(
    ("prefix", "expected_slug", "expected_model"),
    [
        (
            "local-qwen3.8:27b-fast",
            "local-qwen3-8-27b-fast",
            "qwen3.8:27b-fast",
        ),
        ("local-qwen3.8:27b", "local-qwen3-8-27b", "qwen3.8:27b"),
        (
            "local-qwen3-coder-next",
            "local-qwen3-coder-next",
            "qwen3-coder-next:latest",
        ),
    ],
)
async def test_local_prefix_routes_to_external_model(
    monkeypatch, tmp_path, prefix, expected_slug, expected_model
):
    calls = []

    async def post_openai_chat(self, request, route, body, as_responses):
        calls.append({"route": route, "body": body})
        return _response_json()

    monkeypatch.setattr(srv.ShimServer, "_post_openai_chat", post_openai_chat)

    shim = srv.ShimServer(_settings_path(tmp_path))
    async with TestClient(TestServer(shim.app())) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "workbuddy-cheap",
                "prompt_cache_key": f"local-{prefix}",
                "input": f"[{prefix}] hello",
            },
        )
        assert response.status == 200, await response.text()

    assert len(calls) == 1
    assert calls[0]["route"].slug == expected_slug
    assert calls[0]["route"].model == expected_model
    assert calls[0]["route"].base_url == "http://ai.match.sh:11434/v1"
    assert calls[0]["route"].api_key == "test-key"
    assert calls[0]["body"]["messages"] == [{"role": "user", "content": "hello"}]


async def test_local_prefix_persists_for_session(monkeypatch, tmp_path):
    calls = []

    async def post_openai_chat(self, request, route, body, as_responses):
        calls.append(route.model)
        return _response_json()

    monkeypatch.setattr(srv.ShimServer, "_post_openai_chat", post_openai_chat)

    shim = srv.ShimServer(_settings_path(tmp_path))
    session = "local-session"
    async with TestClient(TestServer(shim.app())) as client:
        first = await client.post(
            "/v1/responses",
            json={
                "model": "workbuddy-cheap",
                "prompt_cache_key": session,
                "input": "[local-qwen3.8:27b-fast] hello",
            },
        )
        assert first.status == 200, await first.text()

        second = await client.post(
            "/v1/responses",
            json={
                "model": "workbuddy-cheap",
                "prompt_cache_key": session,
                "input": "continue",
            },
        )
        assert second.status == 200, await second.text()

    assert calls == ["qwen3.8:27b-fast", "qwen3.8:27b-fast"]
    assert shim._session_platforms[session] == "local-qwen3.8:27b-fast"


async def test_unknown_local_prefix_is_rejected(tmp_path):
    shim = srv.ShimServer(_settings_path(tmp_path))
    async with TestClient(TestServer(shim.app())) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "workbuddy-cheap",
                "prompt_cache_key": "missing-local",
                "input": "[local-missing] hello",
            },
        )
        assert response.status == 404
