import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from codex_shim import server
from codex_shim.deepseek_transport import LocalResponses, OfficialResponses
from codex_shim.firefox_runtime import FirefoxHeartbeat


@pytest.mark.parametrize('origin', ['https://example.org', 'http://localhost', 'http://127.0.0.1/a',
                                    'http://user@127.0.0.1', 'http://127.0.0.1?x=1'])
def test_only_local_origin(origin):
    with pytest.raises(ValueError):
        LocalResponses(origin, lambda: None)


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['text', 'tool', 'truncated', 'redirect', 'json', 'restricted'])
async def test_end_to_end(tmp_path, monkeypatch, mode):
    received = []
    async def ready(request):
        assert request.headers['Authorization'] == 'Bearer local-fixture'
        return web.json_response({'ready': True})

    async def respond(request):
        assert request.headers['Authorization'] == 'Bearer local-fixture'
        body = await request.json()
        received.append(body)
        if mode == 'redirect':
            raise web.HTTPTemporaryRedirect('/unexpected')
        if mode == 'restricted':
            return web.json_response({'error': {'code': server.ds.RESTRICTED}}, status=403)
        item = {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'fixture-ok'}]}
        if mode == 'tool' and len(received) == 1:
            item = {'type': 'function_call', 'name': 'get_fixture', 'call_id': 'call_1', 'arguments': '{}'}
        response = {'id': 'resp_test', 'status': 'completed', 'output': [item]}
        if mode == 'json':
            return web.json_response(response)
        events = [{'type': 'response.created', 'response': {'id': 'resp_test', 'status': 'in_progress'}}]
        if item['type'] == 'message':
            events.append({'type': 'response.output_text.delta', 'delta': 'fixture-ok'})
        if mode != 'truncated':
            events.append({'type': 'response.completed', 'response': response})
        return web.Response(content_type='text/event-stream', text=''.join(
            'data: ' + json.dumps(e) + '\n\n' for e in events))

    async def unexpected(request):
        received.append('redirect followed')
        return web.Response(status=400)

    app = web.Application()
    app.router.add_get('/ready', ready)
    app.router.add_post('/v1/responses', respond)
    app.router.add_post('/unexpected', unexpected)
    monkeypatch.setattr(server, '_get_deepseek_api_key', lambda: 'admin-fixture')
    monkeypatch.setattr(server, '_deepseek_available', lambda: False)
    spawn = AsyncMock()
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    async with TestServer(app) as origin:
        adapter = LocalResponses(str(origin.make_url('/')), lambda: 'local-fixture')
        shim = server.ShimServer(tmp_path / 'settings', responses_transport=adapter)
        shim._firefox = FirefoxHeartbeat(tmp_path)
        async with TestClient(TestServer(shim.app())) as client:
            headers = {'session_id': 'fixture', 'Authorization': 'Bearer admin-fixture'}
            assert (await client.get('/api/deepseek/ready', headers=headers)).status == 200
            async def send(value):
                return await client.post('/v1/responses', headers=headers, json={
                    'input': value, 'stream': mode != 'json', 'model': 'test',
                    'tools': [{'type': 'function', 'name': 'get_fixture', 'parameters': {'type': 'object'}}]})
            r = await send('[deepseek-flash] hello')
            data = await r.text()
            assert len(received) == 1 and received[0]['model'] == 'deepseek-flash'
            assert 'local-fixture' not in data
            if mode == 'redirect':
                assert r.status == 502
            elif mode == 'restricted':
                assert r.status == 403 and (await send('followup')).status == 403
                assert len(received) == 1
                assert (await client.get('/api/deepseek/ready', headers=headers)).status == 503
            elif mode == 'json':
                assert r.status == 200 and 'fixture-ok' in data
            elif mode == 'truncated':
                assert 'response.failed' in data and 'response.completed' not in data
            else:
                if mode == 'tool':
                    assert 'call_1' in data and 'get_fixture' in data and 'response.completed' in data
                    r = await send([{'type': 'function_call_output', 'call_id': 'call_1', 'output': 'done'}])
                    data = await r.text()
                    assert len(received) == 2 and 'call_1' in str(received[1]['input'])
                assert 'fixture-ok' in data and 'response.completed' in data and 'response.failed' not in data
            assert shim._deepseek_users == 0
            spawn.assert_not_called()


def test_separate_key_rotation(tmp_path):
    assert LocalResponses.configured(None, tmp_path) is None
    for port in ('', '0', '65536', 'http://example.org'):
        with pytest.raises(ValueError):
            LocalResponses.configured(port, tmp_path)
    adapter = LocalResponses.configured('18766', tmp_path)
    key = tmp_path / '.responses-key'
    key.write_text('fixture')
    key.chmod(0o644)
    with pytest.raises(web.HTTPServiceUnavailable):
        adapter.headers()
    key.chmod(0o600)
    assert adapter.headers()['Authorization'] == 'Bearer fixture'
    key.write_text('rotated')
    assert adapter.headers()['Authorization'] == 'Bearer rotated'


@pytest.mark.asyncio
async def test_unready_adapter_does_not_receive_prompt(tmp_path):
    async def unready(request):
        return web.json_response({'ready': False})
    app = web.Application()
    app.router.add_get('/ready', unready)
    async with TestServer(app) as origin:
        adapter = LocalResponses(str(origin.make_url('/')), lambda: 'fixture')
        shim = server.ShimServer(tmp_path / 'settings', responses_transport=adapter)
        async with TestClient(TestServer(shim.app())) as client:
            r = await client.post('/v1/responses', headers={'session_id': 'fixture'},
                                  json={'input': '[deepseek-flash] test'})
            assert r.status == 503 and shim._session_platforms == {}

@pytest.mark.asyncio
async def test_official_key_and_endpoint(tmp_path):
    key = tmp_path / 'secret'
    api = OfficialResponses(key)
    assert not await api.ready()
    key.write_text('fixture-secret\n')
    key.chmod(0o644)
    with pytest.raises(web.HTTPServiceUnavailable):
        api.headers()
    key.chmod(0o600)
    session = AsyncMock()
    session.post.return_value.status = 200
    await api.send(session, {'input': 'fixture'})
    args, kwargs = session.post.await_args
    assert str(args[0]) == 'https://api.deepseek.com/responses'
    assert kwargs['headers'] == {'Authorization': 'Bearer fixture-secret'}
    assert not kwargs['allow_redirects'] and 'fixture-secret' not in repr(api)
    key.write_text('rotated')
    assert api.headers()['Authorization'] == 'Bearer rotated'


@pytest.mark.asyncio
@pytest.mark.parametrize('prefix,model', [('deepseek', 'deepseek-flash'),
                                        ('deepseek-v4.1-flash', 'deepseek-flash'),
                                        ('deepseek-flash', 'deepseek-flash'),
                                        ('deepseek-pro', 'deepseek-v4-pro')])
async def test_official_native_response(tmp_path, monkeypatch, prefix, model):
    api = OfficialResponses(tmp_path / 'unused')
    ready = AsyncMock(return_value=True)
    monkeypatch.setattr(OfficialResponses, 'ready', ready)
    upstream = Mock(status=200, headers={'Content-Type': 'application/json'})
    upstream.json = AsyncMock(return_value={'output': [{'type': 'reasoning', 'id': 'original'}]})
    send = AsyncMock(return_value=upstream)
    monkeypatch.setattr(OfficialResponses, 'send', send)
    shim = server.ShimServer(tmp_path / 'settings', responses_transport=api)
    async with TestClient(TestServer(shim.app())) as client:
        body = {'input': f'[{prefix}] hello', 'stream': False, 'instructions': 'fixture'}
        r = await client.post('/v1/responses', json=body)
        assert r.status == 200 and await r.json() == upstream.json.return_value
        ready.assert_awaited_once_with(model)
        forwarded = send.await_args.args[1]
        assert forwarded['model'] == model and forwarded['instructions'] == 'fixture'
        assert forwarded['input'] == 'hello'
        upstream.status = 402
        r = await client.post('/v1/responses', json=body)
        assert r.status == 402 and 'DeepSeek API' in await r.text()
        assert not shim._ds.block

@pytest.mark.asyncio
async def test_paid_proxy_checks_peer_before_catalog(tmp_path, monkeypatch):
    api = OfficialResponses(tmp_path / 'unused')
    ready = AsyncMock(return_value=True)
    monkeypatch.setattr(OfficialResponses, 'ready', ready)
    shim = server.ShimServer(tmp_path / 'settings', responses_transport=api)
    shim._ds_proxy_ip = '172.17.0.1'
    req = Mock(remote='172.17.0.9', headers={'X-Forwarded-For': shim._ds_proxy_ip})
    with pytest.raises(web.HTTPForbidden):
        await shim._select_ready_platform(req, 'deepseek-flash', {})
    ready.assert_not_called()
    req.remote = shim._ds_proxy_ip
    assert await shim._select_ready_platform(req, 'deepseek-flash', {}) == 'deepseek-flash'
    ready.assert_awaited_once_with('deepseek-flash')
