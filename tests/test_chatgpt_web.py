import asyncio

import pytest
from aiohttp import WSServerHandshakeError, web
from aiohttp.test_utils import ClientSession, TestClient, TestServer

from codex_shim import chatgpt_firefox, server


def _settings(tmp_path):
    path = tmp_path / 'settings.json'
    path.write_text('{"customModels": []}')
    return path


async def _wait_connected(bridge):
    for _ in range(100):
        if bridge.socket is not None:
            return
        await asyncio.sleep(0.01)
    raise AssertionError('ChatGPT bridge did not connect')


@pytest.mark.parametrize('text', [
    '[chatgpt-web] hello',
    '[ChatGPT-Web] hello',
    '[CHATGPT-WEB] hello',
])
def test_chatgpt_web_prefix_strips_case_insensitively(text):
    body, platform = server._check_and_strip_platform_prefix({'input': text})
    assert platform == 'chatgpt-web'
    assert body['input'] == 'hello'


def test_chatgpt_web_prefix_structured_message():
    body, platform = server._check_and_strip_platform_prefix({
        'input': [{'role': 'user', 'content': [{'type': 'input_text', 'text': '[chatgpt-web] inspect'}]}]
    })
    assert platform == 'chatgpt-web'
    assert body['input'][0]['content'][0]['text'] == 'inspect'


def test_chatgpt_web_prefix_ide_envelope():
    text = '# Context from my IDE setup:\n\n## Active file: calc.py\n\n## My request:\n[chatgpt-web] fix it'
    body, platform = server._check_and_strip_platform_prefix({'input': text})
    assert platform == 'chatgpt-web'
    assert '[chatgpt-web]' not in body['input']
    assert body['input'].endswith('## My request:\nfix it')


def test_chatgpt_web_fenced_prompt():
    body, platform = server._check_and_strip_platform_prefix({'input': '```\n[ChatGPT-Web] hi\n```'})
    assert platform == 'chatgpt-web'
    assert body['input'] == 'hi'


@pytest.mark.parametrize('text', [
    'example:\n```\n[chatgpt-web] example\n```',
    '```text\n[chatgpt-web] example\n```',
    '```\n[chatgpt-web] example\n```\n```\nmore\n```',
    '```\n[chatgpt-web] example\n```\nmore',
])
def test_chatgpt_web_code_examples_do_not_route(text):
    body = {'input': text}
    assert server._check_and_strip_platform_prefix(body) == (body, None)


async def test_chatgpt_web_unconfigured_never_falls_back(monkeypatch, tmp_path):
    monkeypatch.delenv('SHIM_CHATGPT_FIREFOX_KEY_FILE', raising=False)
    monkeypatch.setattr(server, 'chatgpt_passthrough_available', lambda: True)
    shim = server.ShimServer(_settings(tmp_path), host='127.0.0.1')

    async def forbidden(*_args, **_kwargs):
        raise AssertionError('ChatGPT web must never fall back to ChatGPT API')

    monkeypatch.setattr(shim, '_chatgpt_passthrough', forbidden)
    monkeypatch.setattr(shim, '_claude_gateway_fallback', forbidden)
    async with TestClient(TestServer(shim.app())) as client:
        response = await client.post('/v1/responses', json={
            'stream': True,
            'input': '[chatgpt-web] hello',
        })
        assert response.status == 503
        assert 'Firefox ChatGPT' in await response.text()


async def test_chatgpt_bridge_pairing_security_and_independent_port(unused_tcp_port):
    with pytest.raises(ValueError):
        chatgpt_firefox.Bridge('short')
    with pytest.raises(ValueError):
        chatgpt_firefox.Bridge('é' * 32)

    bridge = chatgpt_firefox.Bridge('x' * 32)

    class FakeRequest:
        remote = '10.0.0.8'
        headers = {'Origin': 'moz-extension://test'}

    with pytest.raises(web.HTTPForbidden):
        await bridge.connect(FakeRequest())

    app = web.Application()
    bridge.mount(app, unused_tcp_port)
    base = f'http://127.0.0.1:{unused_tcp_port}'
    path = '/local/chatgpt-firefox'
    async with TestClient(TestServer(app)) as main, ClientSession() as client:
        assert (await main.get(path)).status == 404
        assert (await client.post(base + '/v1/responses')).status == 404
        assert (await client.get(base + path)).status == 403
        with pytest.raises(WSServerHandshakeError):
            await client.ws_connect(base + path, origin='https://evil.example')
        async with client.ws_connect(base + path, origin='moz-extension://test') as ws:
            await ws.send_str('wrong-key')
            await ws.receive(timeout=2)
            assert ws.closed
        async with client.ws_connect(base + path, origin='moz-extension://test') as ws:
            await ws.send_str(bridge.key)
            await _wait_connected(bridge)
            assert bridge.socket is not None
    assert bridge.socket is None


async def test_chatgpt_bridge_result_validation():
    bridge = chatgpt_firefox.Bridge('x' * 32)

    class FakeSocket:
        def __init__(self, result):
            self.result = result

        async def send_json(self, _payload):
            bridge.pending[1].set_result(self.result)

    for result in ({}, {'text': ''}, {'text': 123}):
        bridge.socket = FakeSocket(result)
        with pytest.raises(chatgpt_firefox.BridgeError):
            await bridge.answer('chatgpt-web', 'hello')
    bridge.socket = FakeSocket({'error': 'challenge', 'text': 'must not leak'})
    with pytest.raises(chatgpt_firefox.BridgeError) as exc:
        await bridge.answer('chatgpt-web', 'hello')
    assert '人机验证' in str(exc.value)
    assert 'must not leak' not in str(exc.value)


async def test_chatgpt_web_paired_flow_errors_and_compact(monkeypatch, tmp_path):
    key = tmp_path / 'chatgpt-key'
    key.write_text('x' * 32)
    monkeypatch.setenv('SHIM_CHATGPT_FIREFOX_KEY_FILE', str(key))
    monkeypatch.setattr(server, 'chatgpt_passthrough_available', lambda: True)
    shim = server.ShimServer(_settings(tmp_path), host='127.0.0.1')

    async def forbidden(*_args, **_kwargs):
        raise AssertionError('explicit chatgpt-web must not call ChatGPT API or fallback')

    monkeypatch.setattr(shim, '_chatgpt_passthrough', forbidden)
    monkeypatch.setattr(shim, '_chatgpt_compact_passthrough', forbidden)
    monkeypatch.setattr(shim, '_claude_gateway_fallback', forbidden)

    async with TestClient(TestServer(shim.app())) as client:
        async def post_response(content, *, stream=True):
            return await client.post('/v1/responses', json={
                'stream': stream,
                'input': [
                    {'role': 'user', 'content': 'private history'},
                    {'role': 'user', 'content': content},
                ],
            })

        assert (await post_response('[chatgpt-web] hello')).status == 503
        assert (await post_response('[chatgpt-web-bad] hello')).status == 400

        path = '/local/chatgpt-firefox'
        assert (await client.get(path)).status == 403
        async with client.ws_connect(path, origin='moz-extension://test') as ws:
            await ws.send_str(key.read_text())
            await _wait_connected(shim._chatgpt_firefox)

            assert (await post_response('[chatgpt-web] hello', stream=False)).status == 400
            assert (await post_response('[chatgpt-web] ' + 'x' * 32001)).status == 400

            response = await post_response('[chatgpt-web] hello')
            assert response.status == 200
            job = await ws.receive_json(timeout=2)
            assert job['prompt'] == 'hello'
            assert 'private history' not in job['prompt']
            assert 'models' not in job

            busy = await post_response('[chatgpt-web] second')
            assert busy.status == 429
            assert '繁忙' in await busy.text()

            await ws.send_json({'id': job['id'], 'text': 'synthetic answer'})
            completed = await response.text()
            assert 'response.completed' in completed
            assert 'synthetic answer' in completed

            for code in ('busy', 'draft', 'input', 'send', 'temp', 'challenge',
                         'login', 'quota', 'timeout', 'reply', 'page'):
                failed_response = await post_response(f'[chatgpt-web] case-{code}')
                assert failed_response.status == 200
                failed_job = await ws.receive_json(timeout=2)
                await ws.send_json({
                    'id': failed_job['id'],
                    'error': code,
                    'text': 'LEAKED_FAKE_ANSWER',
                })
                failed_text = await failed_response.text()
                assert 'response.failed' in failed_text
                assert 'chatgpt_web_failed' in failed_text
                assert 'LEAKED_FAKE_ANSWER' not in failed_text

            compact = await client.post('/v1/responses/compact', json={
                'stream': True,
                'input': '[chatgpt-web] compact',
            })
            assert compact.status == 400
            assert 'compaction' in await compact.text()


async def test_chatgpt_web_session_stickiness(monkeypatch, tmp_path):
    key = tmp_path / 'chatgpt-key'
    key.write_text('x' * 32)
    monkeypatch.setenv('SHIM_CHATGPT_FIREFOX_KEY_FILE', str(key))
    shim = server.ShimServer(_settings(tmp_path), host='127.0.0.1')

    seen = []
    async with TestClient(TestServer(shim.app())) as client:
        async with client.ws_connect('/local/chatgpt-firefox', origin='moz-extension://test') as ws:
            await ws.send_str(key.read_text())
            await _wait_connected(shim._chatgpt_firefox)

            async def ask(content):
                response = await client.post(
                    '/v1/responses',
                    headers={'session_id': 'web-session'},
                    json={
                        'model': 'gpt-6.3-astra',
                        'stream': True,
                        'input': [{'role': 'user', 'content': content}],
                    },
                )
                assert response.status == 200
                job = await ws.receive_json(timeout=2)
                seen.append(job['prompt'])
                await ws.send_json({'id': job['id'], 'text': 'ok'})
                assert 'response.completed' in await response.text()

            await ask('[chatgpt-web] first')
            await ask('second')
            assert seen == ['first', 'second']
            assert shim._session_platforms == {'web-session': 'chatgpt-web'}
