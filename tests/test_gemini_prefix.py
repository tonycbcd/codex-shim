"""Tests for [gemini] platform prefix routing in codex-shim."""
from __future__ import annotations

import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from codex_shim import server as srv
from codex_shim.settings import ShimModel


# ---------------------------------------------------------------------------
# 1. prefix strip – string input
# ---------------------------------------------------------------------------

def test_gemini_strip_string_input():
    body, platform = srv._check_and_strip_platform_prefix({"input": "[gemini] hello world"})
    assert platform == "gemini"
    assert body["input"] == "hello world"


def test_gemini_strip_case_insensitive():
    body, platform = srv._check_and_strip_platform_prefix({"input": "[Gemini] hello"})
    assert platform == "gemini"
    assert body["input"] == "hello"


# ---------------------------------------------------------------------------
# 2. prefix strip – structured message content
# ---------------------------------------------------------------------------

def test_gemini_strip_structured_message():
    input_data = [
        {"role": "user", "content": [{"type": "input_text", "text": "[gemini] do something"}]}
    ]
    body, platform = srv._check_and_strip_platform_prefix({"input": input_data})
    assert platform == "gemini"
    stripped_text = body["input"][0]["content"][0]["text"]
    assert stripped_text == "do something"


def test_non_gemini_prefix_unaffected():
    body, platform = srv._check_and_strip_platform_prefix({"input": "[claude] hello"})
    assert platform == "claude"


def test_no_gemini_prefix_returns_none():
    body, platform = srv._check_and_strip_platform_prefix({"input": "just a plain message"})
    assert platform is None
    assert body["input"] == "just a plain message"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

FAKE_CHAT_RESPONSE = {
    "id": "chatcmpl-fake",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gemini-4-hydrogen",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "pong"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}

FAKE_CHAT_SSE = (
    b"data: " + json.dumps({
        "id": "chatcmpl-s1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gemini-4-hydrogen",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
    }).encode() + b"\n\n"
    + b"data: " + json.dumps({
        "id": "chatcmpl-s1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gemini-4-hydrogen",
        "choices": [{"index": 0, "delta": {"content": "pong"}, "finish_reason": None}],
    }).encode() + b"\n\n"
    + b"data: " + json.dumps({
        "id": "chatcmpl-s1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gemini-4-hydrogen",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }).encode() + b"\n\n"
    + b"data: [DONE]\n\n"
)


async def _make_fake_upstream(captured: dict):
    """Build a local aiohttp app simulating an OpenAI-compatible /chat/completions upstream."""

    async def handle_chat(req: web.Request) -> web.Response:
        captured["path"] = req.path
        captured["auth"] = req.headers.get("Authorization", "")
        body = await req.json()
        captured["model"] = body.get("model")
        captured["messages"] = body.get("messages", [])
        captured["stream"] = body.get("stream", False)

        if body.get("stream"):
            resp = web.StreamResponse(status=200, headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
            })
            await resp.prepare(req)
            await resp.write(FAKE_CHAT_SSE)
            await resp.write_eof()
            return resp
        return web.Response(
            status=200,
            content_type="application/json",
            body=json.dumps(FAKE_CHAT_RESPONSE).encode(),
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle_chat)
    return app


# ---------------------------------------------------------------------------
# 3. /v1/responses returns 503 when no API key
# ---------------------------------------------------------------------------

@pytest.fixture()
def _no_gemini_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")


async def test_responses_no_key_returns_503(monkeypatch, tmp_path, _no_gemini_key):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
        resp = await client.post(
            "/v1/responses",
            json={"model": "gemini", "input": "[gemini] hello", "stream": False},
        )
        assert resp.status == 503
        text = await resp.text()
        assert "GEMINI_API_KEY" in text or "GOOGLE_API_KEY" in text


# ---------------------------------------------------------------------------
# 4. /v1/responses with real local upstream (FAIL 3 fix)
# ---------------------------------------------------------------------------

async def test_responses_routes_to_gemini_upstream(monkeypatch, tmp_path):
    """
    Starts a local aiohttp server that speaks OpenAI Chat Completions.
    Points GEMINI_BASE_URL at it.  Verifies that _post_openai_chat actually
    hits /chat/completions with the correct Authorization header, model, and
    stripped prefix, then returns a Responses-formatted payload.
    """
    captured: dict = {}
    upstream_app = await _make_fake_upstream(captured)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-abc")
    monkeypatch.setenv("GEMINI_MODEL", "")

    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))

    async with TestServer(upstream_app) as upstream_server:
        base_url = f"http://127.0.0.1:{upstream_server.port}"
        monkeypatch.setenv("GEMINI_BASE_URL", base_url)

        async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
            resp = await client.post(
                "/v1/responses",
                json={"model": "gemini", "input": "[gemini] ping", "stream": False},
            )
            assert resp.status == 200, await resp.text()
            payload = await resp.json()

    # --- upstream assertions ---
    assert captured.get("path") == "/v1/chat/completions"
    assert captured.get("auth") == "Bearer test-key-abc"
    assert captured.get("model") == srv.GEMINI_DEFAULT_MODEL

    # prefix must be stripped from forwarded messages
    for msg in captured.get("messages", []):
        if msg.get("role") == "user":
            assert "[gemini]" not in str(msg.get("content", "")).lower(), \
                f"prefix not stripped in message: {msg}"

    # --- Responses-API shape assertions ---
    assert payload.get("object") == "response" or "output" in payload, \
        f"unexpected payload shape: {list(payload.keys())}"
    output = payload.get("output", [])
    texts = []
    for item in output:
        if item.get("type") == "message":
            for block in item.get("content", []):
                if block.get("type") == "output_text":
                    texts.append(block.get("text", ""))
    assert any("pong" in t for t in texts), f"expected 'pong' in output texts: {texts}"


async def test_responses_env_model_override(monkeypatch, tmp_path):
    """GEMINI_MODEL env var overrides the default model forwarded to upstream."""
    captured: dict = {}
    upstream_app = await _make_fake_upstream(captured)

    monkeypatch.setenv("GEMINI_API_KEY", "key-xyz")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom-model")

    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))

    async with TestServer(upstream_app) as upstream_server:
        base_url = f"http://127.0.0.1:{upstream_server.port}"
        monkeypatch.setenv("GEMINI_BASE_URL", base_url)

        async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
            resp = await client.post(
                "/v1/responses",
                json={"model": "gemini", "input": "[gemini] hi", "stream": False},
            )
            assert resp.status == 200

    assert captured.get("model") == "gemini-custom-model"


# ---------------------------------------------------------------------------
# 5. streaming – real SSE through _post_openai_chat (FAIL 4 fix)
# ---------------------------------------------------------------------------

async def test_responses_stream_sse_events(monkeypatch, tmp_path):
    """
    Upstream returns an OpenAI Chat Completions SSE stream.
    Client must receive response.created, at least one response.output_text.delta
    containing 'pong', and response.completed.
    """
    captured: dict = {}
    upstream_app = await _make_fake_upstream(captured)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-stream")
    monkeypatch.setenv("GEMINI_MODEL", "")

    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))

    async with TestServer(upstream_app) as upstream_server:
        base_url = f"http://127.0.0.1:{upstream_server.port}"
        monkeypatch.setenv("GEMINI_BASE_URL", base_url)

        async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
            resp = await client.post(
                "/v1/responses",
                json={"model": "gemini", "input": "[gemini] stream test", "stream": True},
            )
            assert resp.status == 200
            raw = await resp.read()

    # Parse SSE events
    events = []
    for line in raw.decode().splitlines():
        line = line.strip()
        if line.startswith("data:") and line[5:].strip() not in ("[DONE]", ""):
            try:
                events.append(json.loads(line[5:].strip()))
            except json.JSONDecodeError:
                pass

    event_types = [e.get("type") for e in events]

    assert "response.created" in event_types, \
        f"missing response.created; got: {event_types}"
    assert "response.completed" in event_types, \
        f"missing response.completed; got: {event_types}"

    # At least one delta must contain 'pong'
    delta_texts = [
        e.get("delta", "")
        for e in events
        if e.get("type") == "response.output_text.delta"
    ]
    assert any("pong" in str(t) for t in delta_texts), \
        f"expected 'pong' in output_text.delta events; deltas: {delta_texts}"

    assert captured.get("stream") is True


# ---------------------------------------------------------------------------
# 6. /v1/responses/compact – gemini 503 when no key
# ---------------------------------------------------------------------------

async def test_compact_no_key_returns_503(monkeypatch, tmp_path, _no_gemini_key):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
        resp = await client.post(
            "/v1/responses/compact",
            json={"model": "gemini", "input": "[gemini] compact", "stream": False},
        )
        assert resp.status == 503


async def test_compact_success(monkeypatch, tmp_path):
    """
    /v1/responses/compact with [gemini]: upstream must receive stream=False and
    compaction instructions; response must be compact-shaped with status=completed
    and output text containing 'pong'.
    """
    captured: dict = {}
    upstream_app = await _make_fake_upstream(captured)

    monkeypatch.setenv("GEMINI_API_KEY", "compact-key")
    monkeypatch.setenv("GEMINI_MODEL", "")

    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))

    async with TestServer(upstream_app) as upstream_server:
        base_url = f"http://127.0.0.1:{upstream_server.port}"
        monkeypatch.setenv("GEMINI_BASE_URL", base_url)

        async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
            resp = await client.post(
                "/v1/responses/compact",
                json={"model": "gemini", "input": "[gemini] summarise this", "stream": False},
            )
            assert resp.status == 200, await resp.text()
            payload = await resp.json()

    # upstream must have received stream=False
    assert captured.get("stream") is False, f"expected stream=False, got {captured.get('stream')}"

    # compact response shape: object=response, status=completed, model slug=gemini
    assert payload.get("object") == "response" or "output" in payload,         f"unexpected shape: {list(payload.keys())}"
    assert payload.get("status") == "completed", f"expected status=completed: {payload}"

    # output text must contain 'pong' (from FAKE_CHAT_RESPONSE)
    output = payload.get("output", [])
    texts = []
    for item in output:
        if item.get("type") == "message":
            for block in item.get("content", []):
                if block.get("type") == "output_text":
                    texts.append(block.get("text", ""))
    assert any("pong" in t for t in texts), f"expected 'pong' in output texts: {texts}"


# ---------------------------------------------------------------------------
# 7. Non-[gemini] prefix is unaffected
# ---------------------------------------------------------------------------

async def test_non_gemini_prefix_not_routed_to_gemini(monkeypatch, tmp_path):
    """[claude] prefix must NOT reach _gemini_passthrough."""
    gemini_called = []

    async def fake_gemini(self_inner, request, body):
        gemini_called.append(True)
        return web.json_response({"error": "should not be called"})

    monkeypatch.setattr(srv.ShimServer, "_gemini_passthrough", fake_gemini)

    async def fake_claude(self_inner, request, body, **kwargs):
        return web.json_response({"ok": True})

    monkeypatch.setattr(srv.ShimServer, "_claude_gateway_fallback", fake_claude)

    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
        resp = await client.post(
            "/v1/responses",
            json={"model": "claude", "input": "[claude] hello", "stream": False},
        )

    assert not gemini_called, "_gemini_passthrough must not be called for [claude]"


@pytest.mark.parametrize('tag,model', [
    ('gemini', 'gemini-3.6-flash'), ('ge`mini-4-hydro`gen', 'gemini-4-hydrogen'),
    ('`gemini-4-neon`', 'gemini-4-neon'), ('gemini-3.8-flash', 'gemini-3.8-flash'),
])
@pytest.mark.asyncio
async def test_gemini_explicit_sticky_and_compact(tag, model, monkeypatch, tmp_path):
    monkeypatch.setenv('GEMINI_API_KEY', 'fixture')
    monkeypatch.delenv('GEMINI_MODEL', raising=False)
    seen = []
    async def post(self, request, route, body, as_responses):
        seen.append(route.model)
        return web.json_response({'object': 'response', 'output': [], 'status': 'completed'})
    monkeypatch.setattr(srv.ShimServer, '_post_openai_chat', post)
    async with TestClient(TestServer(srv.ShimServer(tmp_path / 'settings').app())) as client:
        for path, text in [('', f'[{tag}] hello'), ('', 'again'), ('/compact', 'compact')]:
            r = await client.post('/v1/responses' + path, headers={'session_id': 'test'},
                                  json={'model': 'gpt-5', 'input': text})
            assert r.status == 200
    assert seen == [model] * 3


def test_gemini_signed_replay():
    cache = srv.GeminiCalls()
    extra = {'google': {'thought_signature': 'opaque'}}
    for key in ('message', 'delta'):
        call = {'id': 'native', 'extra_content': extra}
        cache.capture('model', {'choices': [{key: {'tool_calls': [call]}}]})
        assert call['id'] != 'native'
        replay = [{'tool_calls': [{'id': call['id']}]}, {'tool_call_id': call['id']}]
        cache.restore('other', replay)
        assert 'extra_content' not in replay[0]['tool_calls'][0]
        cache.restore('model', replay)
        assert replay == [{'tool_calls': [{'id': 'native', 'extra_content': extra}]}, {'tool_call_id': 'native'}]


def test_gemini_history_pairs_by_id_before_signature_restore():
    cache = srv.GeminiCalls()
    cache.calls['call_gm_a'] = ('model', 'native', 'opaque')
    messages = srv.responses_to_chat({'input': [
        {'type': 'function_call', 'call_id': cid, 'name': name, 'arguments': '{}'}
        for cid, name in [('call_gm_a', 'read'), ('b', 'list_files')]
    ] + [{'type': 'function_call_output', 'call_id': cid, 'output': 'value'}
         for cid in ['b', 'call_gm_a', 'b']]}, 'model')['messages']
    cache.restore('model', messages)
    assert [(m['tool_call_id'], m['name']) for m in messages if m['role'] == 'tool'] == [
        ('b', 'list_files'), ('native', 'read')]
    assert messages[-1]['role'] == 'assistant'


@pytest.mark.parametrize('kind', ['function_call_output', 'custom_tool_call_output'])
def test_gemini_orphan_result_is_data_not_a_tool_or_user_instruction(kind):
    body = srv.CodexTools().prepare({'input': [
        {'role': 'user', 'content': 'test'},
        {'type': kind, 'call_id': 'old', 'output': 'progress=73%'},
        {'role': 'user', 'content': 'check progress'}]})
    messages = srv.responses_to_chat(srv.GeminiCalls.prepare_history(body), 'model')['messages']
    srv.GeminiCalls().restore('model', messages)
    assert [m['role'] for m in messages] == ['user', 'assistant', 'user']
    assert 'progress=73%' in messages[1]['content']
    assert 'tool_call_id' not in messages[1]


@pytest.mark.parametrize('scenario, attempts, success', [
    ('quota', 1, False), ('recover', 2, True), ('busy', 2, False), ('invalid', 1, False),
    ('truncated', 1, False), ('timeout', 1, False), ('error', 1, False),
])
async def test_gemini_stream_lifecycle(scenario, attempts, success, monkeypatch, tmp_path):
    import asyncio
    seen = []

    async def handler(request):
        seen.append(await request.json())
        if scenario == 'busy' or (scenario == 'recover' and len(seen) == 1):
            return web.Response(status=503, headers={'Retry-After': '0'})
        if scenario == 'quota':
            return web.json_response({'error': {'message': 'private', 'details': [
                {'violations': [{'quotaId': 'RequestsPerMinutePerProject'}]},
                {'retryDelay': '42s'}]}}, status=429)
        if scenario == 'invalid':
            return web.Response(status=400)
        if scenario == 'error':
            return web.Response(body=b'data: {"error":{"message":"private"}}\n\n')
        if scenario == 'truncated':
            return web.Response(body=FAKE_CHAT_SSE.split(b'\n\n')[0] + b'\n\n')
        await asyncio.sleep(.15 if scenario == 'timeout' else .04)
        return web.Response(body=FAKE_CHAT_SSE, content_type='text/event-stream')

    app = web.Application()
    app.router.add_post('/v1/chat/completions', handler)
    monkeypatch.setenv('GEMINI_API_KEY', 'fake')
    monkeypatch.setattr(srv, '_GEMINI_HEARTBEAT', .005)
    settings = tmp_path / 'settings.json'
    settings.write_text('{"customModels": []}')
    async with TestServer(app) as upstream:
        monkeypatch.setenv('GEMINI_BASE_URL', f'http://127.0.0.1:{upstream.port}')
        shim = srv.ShimServer(settings)
        if scenario == 'timeout':
            shim.timeout = srv.ClientTimeout(total=.06)
        async with TestClient(TestServer(shim.app())) as client:
            resp = await client.post('/v1/responses', json={
                'model': 'gpt-5', 'input': '[gemini] ping', 'stream': True})
            text = await resp.text()
    assert len(seen) == attempts and all(body == seen[0] for body in seen)
    if scenario in ('recover', 'timeout'):
        assert ': codex-shim keep-alive' in text
    assert 'private' not in text
    if scenario == 'quota':
        assert 'HTTP 429: per-minute limit; retry after 42s' in text
    events = [json.loads(line[6:])['type'] for line in text.splitlines() if line.startswith('data: {')]
    assert events.count('response.created') == 1
    assert events.count('response.completed') == int(success)
    assert events.count('response.failed') == int(not success)


@pytest.mark.parametrize('text', [
    'example:\n```\n[gemini-web] example\n```',
    '```text\n[gemini-web] example\n```',
    '```\n[gemini-web] example\n```\n```\nmore\n```',
    '```\n[gemini-web] example\n```\nmore',
])
def test_web_examples_do_not_route(text):
    body = {'input': text}
    assert srv._check_and_strip_platform_prefix(body) == (body, None)


@pytest.mark.parametrize('content', ['[gemini-web] old', [{'type': 'input_text', 'text': '```\n[gemini-web] old\n```'}]])
def test_web_history_restores_latest_route(content):
    body = {'input': [{'role': 'user', 'content': content}, {'role': 'user', 'content': 'new'}]}
    assert srv._check_and_strip_platform_prefix(body)[1] == 'gemini-web'
    assert srv._check_and_strip_platform_prefix(body, latest_only=True) == (body, None)


@pytest.mark.parametrize('message', [
    '[gemini-web] <test>',
    [{'type': 'input_text', 'text': '```\n[gemini-web] <test>\n```\n'}],
])
async def test_manual_web_ticket(monkeypatch, tmp_path, message):
    import re
    monkeypatch.setenv('SHIM_GEMINI_WEB_MANUAL', '1')
    settings = tmp_path / 'settings.json'
    settings.write_text('{"customModels": []}')
    shim = srv.ShimServer(settings, host='127.0.0.1')
    body = {'model': 'us-anthropic-claude-opus-5', 'stream': True, 'input': [
        {'role': 'user', 'content': 'private history'},
        {'role': 'user', 'content': message}]}
    async with TestClient(TestServer(shim.app())) as client:
        r = await client.post('/v1/responses', json=body)
        assert r.status == 200
        while line := await r.content.readline():
            match = re.search(r'/gemini-web/[A-Za-z0-9_-]+', line.decode())
            if match:
                break
        assert match
        path = match[0]
        page = await (await client.get(path)).text()
        assert '&lt;test&gt;' in page and 'private history' not in page
        assert (await client.post(path, data={'answer': 'wrong'})).status == 403
        origin = str(client.make_url('/')).rstrip('/')
        reply = await client.post(path, data={'answer': '739'}, headers={'Origin': origin})
        assert reply.status == 200
        result = (await r.read()).decode()
        assert '739' in result and 'response.completed' in result and 'function_call' not in result
        assert (await client.get(path)).status == 404
        assert not shim._web_pending
    assert not srv.ShimServer(settings, host='0.0.0.0')._web_enabled


async def test_web_never_becomes_google_api_model(monkeypatch, tmp_path):
    monkeypatch.delenv('SHIM_GEMINI_WEB_MANUAL', raising=False)
    monkeypatch.setenv('GEMINI_API_KEY', 'fake')
    settings = tmp_path / 'settings.json'
    settings.write_text('{"customModels": []}')
    shim = srv.ShimServer(settings)
    with pytest.raises(web.HTTPBadRequest):
        shim._gemini_route('gemini-web')
    async with TestClient(TestServer(shim.app())) as client:
        for path in ['/v1/responses', '/v1/responses/compact']:
            resp = await client.post(path, json={'input': '[gemini-web] test', 'stream': True})
            assert resp.status == 503 and 'manual bridge disabled' in await resp.text()


async def test_web_proxy_turn(monkeypatch, tmp_path):
    import re
    monkeypatch.setenv('SHIM_GEMINI_WEB_MANUAL', 'proxy')
    settings = tmp_path / 'settings.json'
    settings.write_text('{"customModels": []}')
    shim = srv.ShimServer(settings, host='0.0.0.0')
    shim._ds_proxy_ip = '172.17.0.1'
    monkeypatch.setattr(web.Request, 'remote', '172.17.0.1')
    async with TestClient(TestServer(shim.app())) as client:
        data = {'input': '[gemini-web] synthetic', 'stream': True}
        r = await client.post('/v1/responses', json=data)
        assert r.status == 200
        while line := await r.content.readline():
            match = re.search(r'https://work\.match\.sh/codex(/v1/gemini-web/[\w-]+)', line.decode())
            if match:
                break
        assert match
        path = match[1]
        assert 'synthetic' in await (await client.get(path)).text()
        monkeypatch.setattr(web.Request, 'remote', '192.0.2.1')
        assert (await client.get(path, headers={'X-Forwarded-For': shim._ds_proxy_ip})).status == 404
        monkeypatch.setattr(web.Request, 'remote', shim._ds_proxy_ip)
        reply = await client.post(path, data={'answer': '619'}, headers={'Origin': 'https://work.match.sh'})
        assert reply.status == 200
        output = (await r.read()).decode()
        assert '619' in output and 'response.completed' in output
        assert (await client.get(path)).status == 404


async def test_web_concurrent_handoffs(monkeypatch, tmp_path):
    import re
    monkeypatch.setenv('SHIM_GEMINI_WEB_MANUAL', 'proxy')
    settings = tmp_path / 'settings.json'
    settings.write_text('{"customModels": []}')
    shim = srv.ShimServer(settings, host='127.0.0.1')
    shim._ds_proxy_ip = '172.17.0.1'
    async with TestClient(TestServer(shim.app())) as client:
        local = str(client.make_url('/')).rstrip('/')
        proxy = 'https://work.match.sh'

        async def start(prompt):
            return await client.post('/v1/responses', json={
                'input': f'[gemini-web] {prompt}', 'stream': True})

        async def ticket(response):
            assert response.status == 200
            while line := await response.content.readline():
                match = re.search(r'/gemini-web/[\w-]+', line.decode())
                if match:
                    return match[0]
            pytest.fail('missing handoff link')

        async def finish(response, path, origin, answer):
            reply = await client.post(path, data={'answer': answer}, headers={'Origin': origin})
            assert reply.status == 200
            text = await response.text()
            assert answer in text and 'response.completed' in text
            assert (await client.get(path)).status == 404

        monkeypatch.setattr(srv, '_WEB_PENDING_PER_BASE', 2)
        first = await start('local-one')
        one = await ticket(first)
        second = await start('local-two')
        two = await ticket(second)
        assert one != two
        assert (await start('overflow')).status == 429
        monkeypatch.setattr(web.Request, 'remote', shim._ds_proxy_ip)
        remote = await start('remote-three')
        three = await ticket(remote)
        assert (await client.get(one)).status == 404
        assert 'remote-three' in await (await client.get(three)).text()
        monkeypatch.setattr(web.Request, 'remote', '127.0.0.1')
        assert (await client.get(three)).status == 404
        assert 'local-two' in await (await client.get(two)).text()
        await finish(second, two, local, 'answer-two')
        monkeypatch.setattr(web.Request, 'remote', shim._ds_proxy_ip)
        await finish(remote, three, proxy, 'answer-three')
        monkeypatch.setattr(web.Request, 'remote', '127.0.0.1')
        await finish(first, one, local, 'answer-one')
        assert not shim._web_pending


@pytest.mark.parametrize('remote', [False, True])
@pytest.mark.parametrize('failure', [False, True])
async def test_guest_turn(monkeypatch, tmp_path, remote, failure):
    monkeypatch.setenv('SHIM_GEMINI_WEB_MANUAL', 'proxy')
    monkeypatch.setenv('SHIM_GEMINI_WEB_AUTO', '1')
    settings = tmp_path / 'settings.json'
    settings.write_text('{"customModels": []}')
    shim = srv.ShimServer(settings, host='127.0.0.1')
    shim._ds_proxy_ip = '172.17.0.1'
    if remote:
        monkeypatch.setattr(web.Request, 'remote', shim._ds_proxy_ip)

    async def guest(prompt):
        assert prompt == 'hello'
        if failure:
            raise RuntimeError('sensitive upstream details')
        return 'guest answer'

    monkeypatch.setattr(shim, '_guest_answer', guest)
    async with TestClient(TestServer(shim.app())) as client:
        r = await client.post('/v1/responses', json={'stream': True, 'input': [
            {'role': 'user', 'content': 'private history'},
            {'role': 'user', 'content': '[gemini-web] hello'}]})
        text = await r.text()
        assert ('response.completed' in text) == (not failure)
        assert ('guest answer' in text) == (not failure)
        assert ('response.failed' in text) == failure
        assert 'sensitive' not in text and '/gemini-web/' not in text
        assert not shim._web_pending


async def test_guest_reconnect_after_manual_notice(monkeypatch, tmp_path):
    monkeypatch.setenv('SHIM_GEMINI_WEB_MANUAL', '1')
    monkeypatch.setenv('SHIM_GEMINI_WEB_AUTO', '1')
    settings = tmp_path / 'settings.json'
    settings.write_text('{"customModels": []}')
    shim = srv.ShimServer(settings, host='127.0.0.1')
    seen = []

    async def guest(prompt):
        seen.append(prompt)
        return 'automatic answer'

    monkeypatch.setattr(shim, '_guest_answer', guest)
    history = [{'role': 'user', 'content': '[gpt-6.3-astra] private'}] * 966
    history.append({'role': 'user', 'content': '[gemini-web] hello'})
    notice = {'role': 'assistant', 'content': [{'type': 'output_text', 'text':
              'Gemini Web 正在等待人工回复。请在 5 分钟内打开 http://127.0.0.1:8765/gemini-web/test'}]}
    async with TestClient(TestServer(shim.app())) as client:
        for tail in [[notice], [notice, {'type': 'reasoning'}]]:
            r = await client.post('/v1/responses', json={'stream': True, 'input': history + tail})
            assert r.status == 200 and 'response.completed' in await r.text()
        for tail in [{'role': 'assistant', 'content': 'real answer'},
                     {'type': 'function_call_output', 'output': 'private'}]:
            r = await client.post('/v1/responses', json={'stream': True, 'input': history + [tail]})
            assert r.status == 400
        assert seen == ['hello', 'hello']


def test_guest_prompt_preserves_question_and_scopes_tasks_to_codex():
    from codex_shim.gemini_guest import guest_prompt
    question = '再看下当前任务进度如何\n已完成 12/40'
    framed = guest_prompt(question)
    assert framed.endswith(question) and framed.count(question) == 1
    assert 'Codex project' in framed and 'no session history' in framed


async def test_web_followup_session_switch_and_replay(monkeypatch, tmp_path):
    monkeypatch.setenv('SHIM_GEMINI_WEB_MANUAL', '1')
    monkeypatch.setenv('SHIM_GEMINI_WEB_AUTO', '1')
    shim = srv.ShimServer(tmp_path / 'settings', host='127.0.0.1')
    seen = []

    async def guest(prompt):
        seen.append(prompt)
        return 'answer'

    monkeypatch.setattr(shim, '_guest_answer', guest)
    history = [{'role': 'user', 'content': '[gpt-6.3-astra] older'},
               {'role': 'user', 'content': '[gemini-web] previous'},
               {'role': 'user', 'content': 'follow up'}]
    async with TestClient(TestServer(shim.app())) as client:
        async def post(text, session='one'):
            r = await client.post('/v1/responses', headers={'session_id': session},
                                  json=dict(model='gpt-6.3-astra', input=text, stream=True))
            assert r.status == 200, await r.text()
            await r.read()

        await post('[gemini-web] first')
        await post('second')
        await post([history[0], history[-1]])
        await post(history, 'two')
        assert seen == ['first', 'second', 'follow up', 'follow up']
        await post('[gemini-web-guest] switch')
        await post(history)
        assert shim._session_platforms == {'one': 'gemini-web-guest', 'two': 'gemini-web'}
        assert seen[-2:] == ['switch', 'follow up']

        async def gpt(request, body, *, upstream_model):
            seen.append(upstream_model)
            return srv.web.json_response({})

        monkeypatch.setattr(srv, 'chatgpt_passthrough_available', lambda: True)
        monkeypatch.setattr(shim, '_chatgpt_passthrough', gpt)
        await post('[gpt-6.1-sol] switch back')
        await post(history)
        await post('still web', 'two')
        await post('new session', 'three')
        assert seen[-4:] == ['gpt-6.1-sol', 'gpt-6.1-sol', 'still web', 'gpt-6.3-astra']
