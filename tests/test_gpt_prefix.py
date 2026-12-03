import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from codex_shim import server as srv
from codex_shim.settings import chatgpt_upstream_model, is_chatgpt_passthrough_slug


@pytest.mark.parametrize('model', ['gpt-6.1-sol', 'gpt-6.1-terra', 'gpt-future-9'])
def test_exact_model_and_strip(model):
    body, platform = srv._check_and_strip_platform_prefix({'input': f'[{model}] hello'})
    assert platform == model
    assert body['input'] == 'hello'
    assert srv._chatgpt_platform_upstream_model(platform) == model
    assert chatgpt_upstream_model(model) == model
    assert is_chatgpt_passthrough_slug(model)
    assert srv._strip_leading_source_tags(f'[{model}] hello') == 'hello'


@pytest.mark.parametrize('prefix', ['gpt-', 'gpt-bad/name', 'gpt-foo bar'])
def test_invalid_prefix_not_routed(prefix):
    _, platform = srv._check_and_strip_platform_prefix({'input': f'[{prefix}] hello'})
    assert platform is None


@pytest.mark.parametrize('endpoint', ['/v1/responses', '/v1/responses/compact'])
@pytest.mark.parametrize('model', ['gpt-6.1-sol', 'gpt-6.1-terra'])
async def test_endpoint_routes_exact_model(monkeypatch, tmp_path, endpoint, model):
    captured = {}
    async def passthrough(self, request, body, **kwargs):
        captured.update(kwargs)
        captured['body'] = body
        return web.json_response({'ok': True})
    monkeypatch.setattr(srv, 'chatgpt_passthrough_available', lambda: True)
    monkeypatch.setattr(srv.ShimServer, '_chatgpt_passthrough', passthrough)
    monkeypatch.setattr(srv.ShimServer, '_chatgpt_compact_passthrough', passthrough)
    settings = tmp_path / 'settings.json'
    settings.write_text(json.dumps({'customModels': []}))
    async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
        response = await client.post(endpoint, json={'model': 'us-anthropic-claude-opus-5', 'input': f'[{model}] hello', 'stream': True})
        assert response.status == 200, await response.text()
    assert captured['upstream_model'] == model
    assert captured['body']['model'] == model
    assert captured['body']['input'] == 'hello'


async def test_endpoint_routes_ide_wrapped_chatgpt_56_over_claude_model(
    monkeypatch, tmp_path
):
    captured = {}

    async def passthrough(self, request, body, **kwargs):
        captured.update(kwargs)
        captured["body"] = body
        return web.json_response({"ok": True})

    monkeypatch.setattr(srv, "chatgpt_passthrough_available", lambda: True)
    monkeypatch.setattr(srv.ShimServer, "_chatgpt_passthrough", passthrough)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    ide_prompt = (
        "# Context from my IDE setup:\n\n"
        "## Active file: search-service/server/modules/search_settings.go\n\n"
        "## My request:\n"
        "[chatgpt-5.6] 继续研发"
    )
    request_input = [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": ide_prompt}],
        }
    ]

    async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "us-anthropic-claude-opus-5",
                "input": request_input,
                "stream": True,
            },
        )
        assert response.status == 200, await response.text()

    assert captured["upstream_model"] == "gpt-5.6-sol"
    assert captured["body"]["model"] == "gpt-5.6-sol"
    routed_text = captured["body"]["input"][0]["content"][0]["text"]
    assert "## My request:\n继续研发" in routed_text
    assert "[chatgpt-5.6]" not in routed_text


@pytest.mark.parametrize('status,error', [(400, 'unknown model'), (429, 'at capacity')])
async def test_explicit_model_error_never_switches(monkeypatch, tmp_path, status, error):
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"tokens": {"access_token": "stub", "account_id": "acct"}}))
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", auth)
    monkeypatch.setattr(srv, "DEFAULT_CODEX_AUTH", auth)
    calls = []
    class FailedResponse:
        def __init__(self):
            self.status = status
        async def text(self):
            return error
        def release(self):
            pass
    class Session:
        async def post(self, *args, **kwargs):
            calls.append(kwargs['json']['model'])
            return FailedResponse()
    async def session(self):
        return Session()
    monkeypatch.setattr(srv.ShimServer, '_get_session', session)
    settings = tmp_path / 'settings.json'
    settings.write_text(json.dumps({'customModels': []}))
    async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
        response = await client.post('/v1/responses', json={'model': 'gpt-5.6-sol', 'input': '[gpt-6.1-terra] hello', 'stream': True})
        text = await response.text()
        assert 'provider fallback is disabled' in text
    assert calls and set(calls) == {'gpt-6.1-terra'}
