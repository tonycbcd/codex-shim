import pytest
from aiohttp.test_utils import TestClient, TestServer
from codex_shim import server


async def test_paired_firefox(monkeypatch, tmp_path):
    key = tmp_path / 'key'
    key.write_text('x' * 32)
    monkeypatch.setenv('SHIM_GEMINI_FIREFOX_KEY_FILE', str(key))
    monkeypatch.setenv('SHIM_GEMINI_WEB_MANUAL', 'proxy')
    monkeypatch.setenv('SHIM_GEMINI_WEB_AUTO', '1')
    settings = tmp_path / 'settings.json'
    settings.write_text('{"customModels": []}')
    shim = server.ShimServer(settings, host='127.0.0.1')
    assert shim._firefox is None
    async with TestClient(TestServer(shim.app())) as client:
        async def ask(mode):
            return await client.post('/v1/responses', json={'stream': True, 'input': [
                {'role':'user', 'content':'[gemini] private history'},
                {'role':'user', 'content':f'[{mode}] hello'}]})
        assert (await ask('gemini-web-pro')).status == 503
        assert (await ask('gemini-web-bad')).status == 400
        path = '/local/gemini-firefox'
        assert (await client.get(path)).status == 403
        ws = await client.ws_connect(path, origin='moz-extension://test')
        await ws.send_str('wrong')
        await ws.receive(timeout=2)
        assert ws.closed
        ws = await client.ws_connect(path, origin='moz-extension://test')
        await ws.send_str(key.read_text())
        for suffix, models in [('', ['pro','thinking','auto']), ('-pro',['pro']), ('-auto',['auto']), ('-flash',['flash'])]:
            r = await ask('gemini-web'+suffix)
            assert r.status == 200
            job = await ws.receive_json(timeout=2)
            assert job['models'] == models and job['prompt'].endswith('hello')
            assert 'private history' not in job['prompt']
            assert (await ask('gemini-web')).status == 429
            await ws.send_json({'id':job['id'], 'model':models[0], 'text':'synthetic answer'})
            assert 'response.completed' in await r.text()
        for failure in [{'model':'flash','text':'wrong'}, {'error':'quota'}, {'error':'draft'}, {'error':'no_picker'}, {'error':'model_unavailable'},
                        {'error':'input'}, {'error':'send'}, {'error':'reply'}, {'error':'timeout'}]:
            r = await ask('gemini-web-pro')
            job = await ws.receive_json(timeout=2)
            await ws.send_json(dict(failure, id=job['id']))
            text = await r.text()
            assert 'response.failed' in text and 'wrong' not in text
        async def guest(prompt):
            return 'anonymous'
        monkeypatch.setattr(shim, '_guest_answer', guest)
        assert 'anonymous' in await (await ask('gemini-web-guest')).text()
        await ws.close()


def test_fenced_web_model():
    body, route = server._check_and_strip_platform_prefix({'input': '```\n[Gemini-Web-Pro] hi\n```'})
    assert route == 'gemini-web-pro' and body['input'] == 'hi'


async def test_unpaired_proxy_never_uses_api(monkeypatch, tmp_path):
    monkeypatch.delenv('SHIM_GEMINI_FIREFOX_KEY_FILE', raising=False)
    monkeypatch.setenv('SHIM_GEMINI_WEB_MANUAL', 'proxy')
    monkeypatch.setenv('SHIM_GEMINI_WEB_AUTO', '1')
    monkeypatch.setenv('GEMINI_API_KEY', 'fake')
    settings = tmp_path / 'settings.json'
    settings.write_text('{"customModels": []}')
    shim = server.ShimServer(settings, host='0.0.0.0')
    shim._ds_proxy_ip = '172.17.0.1'
    monkeypatch.setattr(server.web.Request, 'remote', shim._ds_proxy_ip)
    async with TestClient(TestServer(shim.app())) as client:
        for suffix in ('pro', 'flash', 'auto'):
            mode = 'gemini-web-' + suffix
            with pytest.raises(server.web.HTTPBadRequest):
                shim._gemini_route(mode)
            for path in ('/v1/responses', '/v1/responses/compact'):
                response = await client.post(path, json={'stream': True, 'input': [
                    {'role':'user','content':'[gemini] old'},
                    {'role':'user','content':f'[{mode}] hello'}]})
                assert response.status == 503 and 'Firefox' in await response.text()


async def test_separate_pairing_port(unused_tcp_port):
    from aiohttp import ClientSession, web
    from codex_shim.gemini_firefox import Bridge

    app = web.Application()
    bridge = Bridge('x' * 32)
    bridge.mount(app, unused_tcp_port)
    base = f'http://127.0.0.1:{unused_tcp_port}'
    path = '/local/gemini-firefox'
    async with TestClient(TestServer(app)) as main, ClientSession() as client:
        assert (await main.get(path)).status == 404
        assert (await client.post(base + '/v1/responses')).status == 404
        assert (await client.get(base + path)).status == 403
        async with client.ws_connect(base + path, origin='moz-extension://test') as ws:
            await ws.send_str(bridge.key)
            await ws.send_json({})
            await ws.ping()
            other = web.Application()
            Bridge('y' * 32).mount(other, unused_tcp_port)
            async with TestClient(TestServer(other)) as second:
                assert (await second.get(path)).status == 404
                assert bridge.socket is not None
    assert bridge.socket is None
