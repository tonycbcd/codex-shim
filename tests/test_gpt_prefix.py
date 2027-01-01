import asyncio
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


def test_strip_stacked_hy4flash_source_tags():
    text = '[hy4flash-free] [hy4flash-full] [hy4flash-free] hello'
    assert srv._strip_leading_source_tags(text) == 'hello'


def test_gpt_6_1_astra_alias_maps_to_catalog_model():
    assert srv._chatgpt_platform_upstream_model('gpt-6.1-astra') == 'gpt-6-astra'
    assert chatgpt_upstream_model('gpt-6.1-astra') == 'gpt-6-astra'


def test_strip_stacked_workbuddy_source_tags():
    text = '[workbuddy-cheap] [workbuddy-hy4-flash] hello'
    assert srv._strip_leading_source_tags(text) == 'hello'


def test_strip_stacked_hy4flash_source_tags_from_chat_completion_content():
    text = '[hy4flash-free] [hy4flash-full] [hy4flash-free] hello'
    assert srv._strip_leading_source_tags(text.strip()) == 'hello'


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


async def test_configured_gpt_prefix_uses_configured_provider(monkeypatch, tmp_path):
    captured = {}

    async def post_openai_chat(self, request, route, body, **kwargs):
        captured["route"] = route
        captured["body"] = body
        return web.json_response({"ok": True})

    async def unexpected_passthrough(*args, **kwargs):
        pytest.fail("configured gpt model must not use ChatGPT passthrough")

    monkeypatch.setattr(srv, "chatgpt_passthrough_available", lambda: True)
    monkeypatch.setattr(srv.ShimServer, "_post_openai_chat", post_openai_chat)
    monkeypatch.setattr(srv.ShimServer, "_chatgpt_passthrough", unexpected_passthrough)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "customModels": [{
            "slug": "gpt-6-luna",
            "model": "gpt-6-luna",
            "provider": "generic-chat-completion-api",
            "baseUrl": "http://example.invalid/v1",
            "apiKey": "test-key",
        }],
    }))

    async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
        response = await client.post("/v1/responses", json={
            "model": "us-anthropic-claude-opus-5",
            "input": "[gpt-6-luna] hello",
            "stream": True,
        })
        assert response.status == 200, await response.text()

    assert captured["route"].provider == "generic-chat-completion-api"
    assert captured["route"].model == "gpt-6-luna"
    assert captured["body"]["model"] == "gpt-6-luna"


async def test_configured_gpt_prefix_compact_uses_configured_provider(monkeypatch, tmp_path):
    captured = {}

    async def post_openai_chat(self, request, route, body, **kwargs):
        captured["route"] = route
        captured["body"] = body
        return web.json_response({
            "choices": [{"message": {"content": "summary"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    monkeypatch.setattr(srv, "chatgpt_passthrough_available", lambda: True)
    monkeypatch.setattr(srv.ShimServer, "_post_openai_chat", post_openai_chat)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({
        "customModels": [{
            "slug": "gpt-6-luna",
            "model": "gpt-6-luna",
            "provider": "generic-chat-completion-api",
            "baseUrl": "http://example.invalid/v1",
            "apiKey": "test-key",
        }],
    }))

    async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
        response = await client.post("/v1/responses/compact", json={
            "model": "us-anthropic-claude-opus-5",
            "input": "[gpt-6-luna] summarize",
        })
        assert response.status == 200, await response.text()

    assert captured["route"].provider == "generic-chat-completion-api"
    assert captured["route"].model == "gpt-6-luna"
    assert captured["body"]["model"] == "gpt-6-luna"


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


def _sse_json_events(text):
    events = []
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line.removeprefix("data:").strip()
        if payload != "[DONE]":
            events.append(json.loads(payload))
    return events


@pytest.mark.parametrize(
    "status,error",
    [
        (403, "<html><body>SECRET-UPSTREAM-DENIAL</body></html>"),
        (400, "unknown model"),
        (400, "Missing required parameter: 'input[106].content'. SECRET-UPSTREAM-DENIAL"),
        (429, "at capacity"),
    ],
)
async def test_explicit_model_error_never_switches(monkeypatch, tmp_path, status, error):
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"tokens": {"access_token": "stub", "account_id": "acct"}}))
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", auth)
    monkeypatch.setattr(srv, "DEFAULT_CODEX_AUTH", auth)
    async def no_sleep(_delay):
        return None
    monkeypatch.setattr(asyncio, "sleep", no_sleep)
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
    async def no_claude(*args, **kwargs):
        pytest.fail("explicit model failure must not call Claude fallback")
    async def no_openai(*args, **kwargs):
        pytest.fail("explicit model failure must not call OpenAI fallback")
    monkeypatch.setattr(srv.ShimServer, "_claude_gateway_fallback", no_claude)
    monkeypatch.setattr(srv.ShimServer, "_openai_api_fallback", no_openai)
    settings = tmp_path / 'settings.json'
    settings.write_text(json.dumps({'customModels': []}))
    async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
        response = await client.post('/v1/responses', json={'model': 'gpt-5.6-sol', 'input': '[gpt-6.1-terra] hello', 'stream': True})
        text = await response.text()
        events = _sse_json_events(text)
        failed = [event for event in events if event["type"] == "response.failed"]
        assert len(failed) == 1
        assert not any(event["type"] == "response.completed" for event in events)
        assert failed[0]["response"]["status"] == "failed"
        assert failed[0]["response"]["error"] == {
            "code": "explicit_model_failed",
            "message": ("ChatGPT HTTP 400: missing input[106].content; provider fallback is disabled"
                        if 'input[106]' in error else
                        "Explicit ChatGPT model failed; provider fallback is disabled"),
        }
        assert failed[0]["response"]["output"] == []
        assert error not in text
        assert "SECRET-UPSTREAM-DENIAL" not in text
    assert calls and set(calls) == {'gpt-6.1-terra'}


async def test_explicit_model_early_stream_error_uses_failed_terminal(monkeypatch, tmp_path):
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"tokens": {"access_token": "stub", "account_id": "acct"}}))
    monkeypatch.setattr("codex_shim.settings.DEFAULT_CODEX_AUTH", auth)
    monkeypatch.setattr(srv, "DEFAULT_CODEX_AUTH", auth)
    calls = []

    class ErrorContent:
        async def iter_chunked(self, _size):
            yield b'data: {"type":"error","error":{"message":"server_error SECRET-STREAM"}}\n\n'

    class StreamErrorResponse:
        status = 200
        content = ErrorContent()

        def release(self):
            pass

    class Session:
        async def post(self, *args, **kwargs):
            calls.append(kwargs["json"]["model"])
            return StreamErrorResponse()

    async def session(self):
        return Session()

    async def no_claude(*args, **kwargs):
        pytest.fail("explicit model stream failure must not call Claude fallback")

    async def no_openai(*args, **kwargs):
        pytest.fail("explicit model stream failure must not call OpenAI fallback")

    monkeypatch.setattr(srv.ShimServer, "_get_session", session)
    monkeypatch.setattr(srv.ShimServer, "_claude_gateway_fallback", no_claude)
    monkeypatch.setattr(srv.ShimServer, "_openai_api_fallback", no_openai)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))

    async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "gpt-5.6-sol",
                "input": "[gpt-6.1-terra] hello",
                "stream": True,
            },
        )
        text = await response.text()

    events = _sse_json_events(text)
    failed = [event for event in events if event["type"] == "response.failed"]
    assert len(failed) == 1
    assert not any(event["type"] == "response.completed" for event in events)
    assert failed[0]["response"]["status"] == "failed"
    assert failed[0]["response"]["error"]["code"] == "explicit_model_failed"
    assert failed[0]["response"]["output"] == []
    assert "SECRET-STREAM" not in text
    assert calls == ["gpt-6.1-terra"]


def test_astra_invalid_reasoning_recovery_is_selective():
    items = [{'type': 'reasoning', 'encrypted_content': 'abcd-foreign-1234'},
             {'type': 'reasoning', 'encrypted_content': 'valid'},
             {'type': 'compaction', 'encrypted_content': 'opaque'},
             {'type': 'custom_tool_call', 'name': 'exec', 'call_id': 'x'},
             {'type': 'custom_tool_call_output', 'call_id': 'x', 'output': 'ok'},
             {'role': 'user', 'content': 'hello'}]
    body = {'model': 'gpt-6.3-astra', 'input': items}
    error = json.dumps({'error': {'message': 'The encrypted content abcd...1234 could not be verified. '
                                  'Reason: Encrypted content could not be decrypted or parsed.'}})
    assert srv._recover_encrypted_history(body, error) == dict(body, input=items[1:])
    assert len(body['input']) == 6
    assert srv._recover_encrypted_history(body, 'bad request') is None
    assert srv._recover_encrypted_history(body, error.replace('abcd', 'zzzz')) is None
    assert srv._recover_encrypted_history(body, '{"error":{"code":"invalid_encrypted_content"}}')['input'] == items[2:]


def test_astra_repeated_decryption_failure_preserves_visible_history():
    visible = [{'role': 'user', 'content': 'remember'},
               {'type': 'compaction', 'encrypted_content': 'opaque'},
               {'type': 'reasoning', 'summary': []},
               {'type': 'custom_tool_call', 'call_id': 'x', 'name': 'exec'},
               {'type': 'custom_tool_call_output', 'call_id': 'x', 'output': 'ok'}]
    body = {'model': 'gpt-6.3-astra', 'input': visible + [
        {'type': 'reasoning', 'encrypted_content': f'bad!-reasoning-{i:04d}'} for i in range(6)]}
    def error(i):
        return json.dumps({'error': {'code': 'invalid_encrypted_content',
            'message': f'The encrypted content bad!...{i:04d} could not be verified.'}})
    first = srv._recover_encrypted_history(body, error(0))
    assert len(first['input']) == len(visible) + 5
    assert srv._recover_encrypted_history(first, error(0), repeated=True) is None
    assert srv._recover_encrypted_history(first, 'unrelated', repeated=True) is None
    assert srv._recover_encrypted_history(first, error(1), repeated=True) == dict(body, input=visible)


@pytest.mark.parametrize('content', ['rules', [{'type': 'input_text', 'text': 'rules'}], None])
def test_astra_implicit_developer_history(content):
    history = [{'type': 'message', 'role': 'user', 'content': 'test'} for _ in range(125)]
    history[106] = {'role': 'developer', 'content': content, 'id': 'invalid-id'}
    history[107] = {'type': 'function_call', 'content': 'invalid', 'name': 'exec'}
    result = srv._sanitize_chatgpt_passthrough_body({'input': history})['input']
    assert result[106] == {'role': 'developer', 'content': content or [], 'id': 'msg_invalid-id'}
    assert 'content' not in result[107]
    assert len(result) == 125




def test_recover_missing_input_content():
    items = [{'type': 'message', 'role': 'user', 'content': 'hello'},
             {'type': 'compaction', 'encrypted_content': 'opaque'},
             {'type': 'message', 'role': 'assistant'}]
    body = {'model': 'gpt-6.3-astra', 'input': items}
    err = json.dumps({'error': {'message': 'ChatGPT HTTP 400: missing input[2].content'}})
    repaired = srv._recover_missing_input_content(body, err)
    assert repaired['input'][2]['content'] == []
    assert repaired['input'][0] == items[0]
    assert srv._recover_missing_input_content(repaired, err) is None


def test_strip_hy4_stop_tags():
    sample = '[hy4flash-free] `[hy4停止] [hy4停止] hello`'
    assert srv._strip_leading_source_tags(sample) == 'hello`'
    assert srv._strip_leading_source_tags('[hy4停止] [hy4停止] hello') == 'hello'
