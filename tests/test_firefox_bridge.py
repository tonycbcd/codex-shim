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


async def test_web_context(monkeypatch, tmp_path):
    key = tmp_path / 'key'
    key.write_text('x' * 32)
    monkeypatch.setenv('SHIM_GEMINI_FIREFOX_KEY_FILE', str(key))
    monkeypatch.setenv('SHIM_GEMINI_WEB_MANUAL', 'proxy')
    monkeypatch.setenv('SHIM_GEMINI_WEB_AUTO', '1')
    monkeypatch.setenv('SHIM_GEMINI_WEB_CONTEXT', '1')
    settings = tmp_path / 'settings.json'
    settings.write_text('{"customModels": []}')
    shim = server.ShimServer(settings, host='127.0.0.1')
    seen = []
    async def answer(platform, prompt):
        seen.append(prompt)
        return 'ok'
    shim._gemini_firefox.answer = answer
    shim._gemini_firefox.socket = True
    async with TestClient(TestServer(shim.app())) as client:
        past = [{'role':r, 'content':'hidden'} for r in ('system','developer')] + [
            {'type':'function_call_output', 'output':'hidden'},
            {'role':'user', 'content':'/agent hidden'},
            {'role':'user', 'content':'password=hidden'},
            {'role':'user', 'content':'[deepseek] 使用 Rust'},
            {'role':'assistant', 'content':[{'type':'output_text','text':'已写入 main.rs'}]}]
        for history in [past, []]:
            r = await client.post('/v1/responses', json={'stream':True, 'input': history + [
                {'role':'user','content':'[gemini-web] 继续解释'}]})
            assert 'response.completed' in await r.text()
        assert '使用 Rust' in seen[0] and 'main.rs' in seen[0] and 'hidden' not in seen[0]
        assert seen[0].count('继续解释') == 1 and 'no session history' not in seen[0]
        assert 'Rust' not in seen[1] and 'no session history' in seen[1]


def test_context_budget():
    from codex_shim.gemini_context import excerpts
    messages = [{'role':'user', 'content':f'turn {i}: ' + '测'*720} for i in range(10)]
    result = excerpts(messages)
    assert 'turn 3:' not in result and result.index('turn 4:') < result.index('turn 9:')
    assert '测'*651 not in result
    assert not excerpts(messages + [{'type':'reasoning'}]*80)


async def test_native_chat_and_project(monkeypatch, tmp_path):
    import json
    key = tmp_path / 'key'
    key.write_text('x' * 32)
    monkeypatch.setenv('SHIM_GEMINI_FIREFOX_KEY_FILE', str(key))
    monkeypatch.setenv('SHIM_GEMINI_WEB_AGENT_ROOT', str(tmp_path))
    for flag in ('AUTO', 'CONTEXT', 'PROJECT', 'AUTONOMOUS', 'CODING', 'AGENT', 'MANUAL'):
        monkeypatch.setenv('SHIM_GEMINI_WEB_' + flag, '1')
    settings = tmp_path / 'settings.json'
    settings.write_text('{"customModels": []}')
    shim = server.ShimServer(settings, host='127.0.0.1')
    async def answer(platform, prompt):
        if 'start_project' in prompt:
            return '{"name":"start_project","arguments":{}}'
        return '只回答'
    shim._gemini_firefox.answer = answer
    shim._gemini_firefox.socket = True
    async with TestClient(TestServer(shim.app())) as client:
        async def ask(task):
            r = await client.post('/v1/responses', json={'stream':True, 'input': [
                {'role':'user','content':'[gemini-web] ' + task}], 'tools': [
                {'type':'custom','name':'apply_patch'}, {'type':'function','name':'exec_command'}]})
            events = [json.loads(l[6:]) for l in (await r.text()).splitlines() if l.startswith('data: {')]
            assert events[-1]['type'] == 'response.completed'
            return events[-1]['response']['output'][0]
        assert (await ask('/chat 检查当前项目的问题，修改代码并运行测试。'))['type'] == 'message'
        assert (await ask('把加法改对，然后验证'))['name'] == 'exec_command'


async def test_go_port_followup_without_global_context(monkeypatch, tmp_path):
    import json
    from codex_shim import gemini_coding as gc
    key = tmp_path / 'key'
    key.write_text('x' * 32)
    monkeypatch.setenv('SHIM_GEMINI_FIREFOX_KEY_FILE', str(key))
    for flag in ('AUTO', 'CODING', 'GO_PORT', 'MANUAL'):
        monkeypatch.setenv('SHIM_GEMINI_WEB_' + flag, '1')
    for flag in ('CONTEXT', 'PROJECT', 'AUTONOMOUS', 'AGENT'):
        monkeypatch.delenv('SHIM_GEMINI_WEB_' + flag, raising=False)
    shim = server.ShimServer(tmp_path / 'settings', host='127.0.0.1')
    shim._gemini_firefox.socket = True
    prompt = '你重新用golang编写个一样的程序'
    assert '未提供' in gc.coding_turn(prompt, {}, []).local
    assert gc.coding_turn('分析当前项目', {}, []) is None
    history = [dict(type='additional_tools', role='developer', tools=[
        dict(type='function', name='exec_command'), dict(type='custom', name='apply_patch')]),
        dict(role='user', content='[gemini-web] 用 Rust 写一个程序'),
        dict(role='assistant', content='已经完成'), dict(role='user', content=prompt)]
    async with TestClient(TestServer(shim.app())) as client:
        r = await client.post('/v1/responses', json=dict(input=history, stream=True, tools=[]))
        events = [json.loads(l[6:]) for l in (await r.text()).splitlines() if l.startswith('data: {')]
        assert events[-1]['type'] == 'response.completed'
        call = events[-1]['response']['output'][0]
        assert call['name'] == 'exec_command' and json.loads(call['arguments'])['cmd'] == gc._PORT_READ
