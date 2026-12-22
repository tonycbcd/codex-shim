import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from codex_shim import server as srv


def _settings_path(tmp_path):
    models = [
        ("workbuddy-cheap", "gpt-6-luna"),
        ("workbuddy-glm-flash", "glm-5.3-flash"),
        ("workbuddy-deepseek-flash", "deepseek-v4.1-flash"),
        ("workbuddy-hy4-flash", "hy4flash-free"),
        ("workbuddy-sol", "gpt-6.1-sol"),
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
                        "base_url": "http://127.0.0.1:8788/v1",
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
            "model": "deepseek-v4.1-flash",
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
    ("text", "expected_text", "expected_platform"),
    [
        (
            "[workbuddy-deepseek-flash] hello",
            "hello",
            "workbuddy-deepseek-flash",
        ),
        (
            "[workbuddy-hy4-flash] hello",
            "hello",
            "workbuddy-hy4-flash",
        ),
        (
            "[WORKBUDDY-GLM-FLASH] hello",
            "hello",
            "workbuddy-glm-flash",
        ),
        (
            "# Context from my IDE setup:\n"
            "## My request:\n"
            "[workbuddy-deepseek-flash] 你继续研发",
            "# Context from my IDE setup:\n"
            "## My request:\n"
            "你继续研发",
            "workbuddy-deepseek-flash",
        ),
    ],
)
def test_workbuddy_prefix_is_recognized_and_stripped(
    text, expected_text, expected_platform
):
    body, platform = srv._check_and_strip_platform_prefix({"input": text})

    assert platform == expected_platform
    assert body["input"] == expected_text


@pytest.mark.parametrize("prefix", ["workbuddy-", "workbuddy-bad/name"])
def test_invalid_workbuddy_prefix_is_not_recognized(prefix):
    original = {"input": f"[{prefix}] hello"}

    body, platform = srv._check_and_strip_platform_prefix(original)

    assert platform is None
    assert body == original


async def test_responses_routes_workbuddy_prefix_to_configured_model(
    monkeypatch, tmp_path
):
    captured = {}

    async def post_openai_chat(self, request, route, body, as_responses):
        captured["route"] = route
        captured["body"] = body
        captured["as_responses"] = as_responses
        return _response_json()

    async def chatgpt_passthrough(*args, **kwargs):
        pytest.fail("ChatGPT passthrough must not be called for a WorkBuddy prefix")

    async def claude_fallback(*args, **kwargs):
        pytest.fail("Claude fallback must not be called for a WorkBuddy prefix")

    monkeypatch.setattr(srv, "chatgpt_passthrough_available", lambda: True)
    monkeypatch.setattr(srv.ShimServer, "_post_openai_chat", post_openai_chat)
    monkeypatch.setattr(srv.ShimServer, "_chatgpt_passthrough", chatgpt_passthrough)
    monkeypatch.setattr(srv.ShimServer, "_claude_gateway_fallback", claude_fallback)

    shim = srv.ShimServer(_settings_path(tmp_path))
    async with TestClient(TestServer(shim.app())) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "us-anthropic-claude-opus-5",
                "first_platform": "workbuddy-cheap",
                "input": "[workbuddy-hy4-flash] hello",
                "stream": False,
            },
        )
        assert response.status == 200, await response.text()

    assert captured["route"].slug == "workbuddy-hy4-flash"
    assert captured["route"].model == "hy4flash-free"
    assert captured["as_responses"] is True
    assert captured["body"]["model"] == "hy4flash-free"
    assert captured["body"]["messages"] == [
        {"role": "user", "content": "hello"}
    ]
    assert "[workbuddy-hy4-flash]" not in json.dumps(
        captured["body"], ensure_ascii=False
    )


async def test_workbuddy_prefix_overrides_sticky_chatgpt_session(
    monkeypatch, tmp_path
):
    chatgpt_calls = []
    workbuddy_routes = []

    async def chatgpt_passthrough(
        self, request, body, response_model_override=None, upstream_model=None
    ):
        chatgpt_calls.append(upstream_model)
        return web.json_response({"platform": "chatgpt"})

    async def post_openai_chat(self, request, route, body, as_responses):
        workbuddy_routes.append(route)
        return _response_json()

    async def unexpected_fallback(*args, **kwargs):
        pytest.fail("ChatGPT/Claude fallback must not be called after WorkBuddy switch")

    monkeypatch.setattr(srv, "chatgpt_passthrough_available", lambda: True)
    monkeypatch.setattr(srv.ShimServer, "_chatgpt_passthrough", chatgpt_passthrough)
    monkeypatch.setattr(srv.ShimServer, "_post_openai_chat", post_openai_chat)
    monkeypatch.setattr(
        srv.ShimServer, "_claude_gateway_fallback", unexpected_fallback
    )

    shim = srv.ShimServer(_settings_path(tmp_path))
    prompt_cache_key = "workbuddy-override-session"
    async with TestClient(TestServer(shim.app())) as client:
        first = await client.post(
            "/v1/responses",
            json={
                "model": "us-anthropic-claude-opus-5",
                "prompt_cache_key": prompt_cache_key,
                "input": "[chatgpt-5.6] first",
            },
        )
        assert first.status == 200, await first.text()

        second = await client.post(
            "/v1/responses",
            json={
                "model": "us-anthropic-claude-opus-5",
                "prompt_cache_key": prompt_cache_key,
                "input": "[workbuddy-deepseek-flash] 你继续研发",
            },
        )
        assert second.status == 200, await second.text()

    assert len(chatgpt_calls) == 1
    assert [(route.slug, route.model) for route in workbuddy_routes] == [
        ("workbuddy-deepseek-flash", "deepseek-v4.1-flash")
    ]
    assert shim._session_platforms[prompt_cache_key] == "workbuddy-deepseek-flash"


async def test_workbuddy_session_keeps_route_for_compact(monkeypatch, tmp_path):
    routes = []

    async def post_openai_chat(self, request, route, body, as_responses):
        routes.append((route.slug, route.model, body))
        return _response_json()

    async def unexpected_fallback(*args, **kwargs):
        pytest.fail("Compact must keep the WorkBuddy route")

    monkeypatch.setattr(srv.ShimServer, "_post_openai_chat", post_openai_chat)
    monkeypatch.setattr(
        srv.ShimServer, "_chatgpt_passthrough", unexpected_fallback
    )
    monkeypatch.setattr(
        srv.ShimServer, "_chatgpt_compact_passthrough", unexpected_fallback
    )
    monkeypatch.setattr(
        srv.ShimServer, "_claude_gateway_fallback", unexpected_fallback
    )
    monkeypatch.setattr(
        srv.ShimServer, "_claude_gateway_compact", unexpected_fallback
    )

    shim = srv.ShimServer(_settings_path(tmp_path))
    prompt_cache_key = "workbuddy-compact-session"
    async with TestClient(TestServer(shim.app())) as client:
        first = await client.post(
            "/v1/responses",
            json={
                "model": "us-anthropic-claude-opus-5",
                "prompt_cache_key": prompt_cache_key,
                "input": "[workbuddy-deepseek-flash] 你继续研发",
                "stream": False,
            },
        )
        assert first.status == 200, await first.text()

        compacted = await client.post(
            "/v1/responses/compact",
            json={
                "model": "us-anthropic-claude-opus-5",
                "prompt_cache_key": prompt_cache_key,
                "input": [{"role": "user", "content": "你继续研发"}],
            },
        )
        assert compacted.status == 200, await compacted.text()

    assert [(slug, model) for slug, model, _ in routes] == [
        ("workbuddy-deepseek-flash", "deepseek-v4.1-flash"),
        ("workbuddy-deepseek-flash", "deepseek-v4.1-flash"),
    ]
    assert "[workbuddy-deepseek-flash]" not in json.dumps(
        routes[1][2], ensure_ascii=False
    )


async def test_unknown_workbuddy_prefix_returns_404_without_polluting_session(
    tmp_path,
):
    shim = srv.ShimServer(_settings_path(tmp_path))
    prompt_cache_key = "workbuddy-unknown-session"
    async with TestClient(TestServer(shim.app())) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "us-anthropic-claude-opus-5",
                "prompt_cache_key": prompt_cache_key,
                "input": "[workbuddy-does-not-exist] hello",
            },
        )
        assert response.status == 404
        assert "workbuddy-does-not-exist" in await response.text()

    assert prompt_cache_key not in shim._session_platforms
