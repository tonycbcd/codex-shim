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
        for suffix, models in [('', ['pro','thinking']), ('-pro',['pro']), ('-auto',['auto']), ('-flash',['flash'])]:
            r = await ask('gemini-web'+suffix)
            assert r.status == 200
            job = await ws.receive_json(timeout=2)
            assert job['models'] == models and job['prompt'].endswith('hello')
            assert 'private history' not in job['prompt']
            assert (await ask('gemini-web')).status == 429
            await ws.send_json({'id':job['id'], 'model':models[0], 'text':'synthetic answer'})
            assert 'response.completed' in await r.text()
        for failure in [{'model':'flash','text':'wrong'}, {'error':'quota'}]:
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
