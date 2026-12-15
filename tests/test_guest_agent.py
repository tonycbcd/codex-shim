import json
import shlex

import pytest
from aiohttp.test_utils import TestClient, TestServer

from codex_shim import guest_agent as ga, server


TOOLS = [{'type': 'function', 'name': 'exec_command'}, {'type': 'custom', 'name': 'apply_patch'}]
PATCH = '*** Begin Patch\n*** Update File: calc.py\n@@\n-old\n+new\n*** End Patch'


def turn(scope, steps=()):
    return ga.Turn('/agent ' + json.dumps(scope) + ' check', {'tools': TOOLS}, steps)


@pytest.mark.parametrize('scope', [dict(read=['job.log']), dict(share=True, hosts=['-oProxyCommand=x']),
    dict(share=True, edit=['../test']), dict(share=True, read=['.env']), dict(share=True, edit=['/etc/example']),
    dict(share=True, hosts=['app'], commands=['echo token=abc'])])
def test_reject_scope(scope):
    with pytest.raises(ga.InvalidTurn):
        turn(scope)


def test_ssh_selection_and_constraints():
    cmd = "cd 'project dir' && tail -20 job.log | grep done"
    t = turn(dict(share=True, hosts=['app1', 'app2'], commands=[cmd]))
    name, ns, args = t.decode('{"action":1}')
    assert name == 'exec_command' and ns is None
    assert shlex.split(args['cmd'])[-3:] == ['--', 'app2', cmd]
    assert 'sandbox_permissions' not in args
    for bad in ['{"cmd":"anything"}', '{"action":-1}', '{"action":true}', '{"action":2}', '{"action":0,"args":{}}']:
        with pytest.raises(ga.InvalidTurn):
            t.decode(bad)


def test_patch_scope_and_replay():
    scope = dict(share=True, edit=['calc.py'])
    t = turn(scope)
    with pytest.raises(ga.InvalidTurn):
        t.validate_patch(PATCH)
    name, _, args = t.decode('{"action":0}')
    call = dict(name=name, arguments=json.dumps(args))
    t = turn(scope, [(call, 'old\nAuthorization: private')])
    assert 'private' not in t.prompt
    assert t.decode(json.dumps({'patch': PATCH}))[0] == 'apply_patch'
    with pytest.raises(ga.InvalidTurn):
        t.decode('{"action":0}')
    with pytest.raises(ga.InvalidTurn):
        turn(scope, [(call, 'Permission denied')]).validate_patch(PATCH)
    with pytest.raises(ga.InvalidTurn):
        t.validate_patch(PATCH.replace('calc.py', 'else.py'))
    with pytest.raises(ga.InvalidTurn):
        t.validate_patch(PATCH.replace('@@', '*** Move to: other\n@@'))


async def test_agent_lite_feedback(tmp_path, monkeypatch):
    monkeypatch.setenv('SHIM_GEMINI_WEB_MANUAL', '1')
    monkeypatch.setenv('SHIM_GEMINI_WEB_AUTO', '1')
    config = tmp_path / 'settings.json'
    config.write_text('{"customModels": []}')
    shim = server.ShimServer(config, host='127.0.0.1')
    seen = []

    async def reply(prompt, *, agent):
        assert agent
        seen.append(prompt)
        return '{"action":0}' if len(seen) == 1 else '{"answer":"done"}'

    monkeypatch.setattr(shim, '_guest_answer', reply)
    history = [{'type': 'additional_tools', 'role': 'developer', 'tools': [
        {'type': 'namespace', 'name': 'functions', 'tools': TOOLS + [{'type': 'custom', 'name': 'exec'}]}]},
        {'role': 'user', 'content': 'private history'},
        {'role': 'user', 'content': '[gemini-web] /agent {"share":true,"read":["job.log"]} check'}]
    async with TestClient(TestServer(shim.app())) as client:
        async def post():
            r = await client.post('/v1/responses', json={'input': history, 'stream': True})
            assert r.status == 200
            events = [json.loads(line[6:]) for line in (await r.text()).splitlines() if line.startswith('data: {')]
            return next(e for e in events if e['type'] == 'response.completed')['response']['output'][-1]
        call = await post()
        assert call['namespace'] == 'functions' and call['name'] == 'exec'
        history.extend([call, {'type': 'custom_tool_call_output', 'call_id': call['call_id'],
                               'output': '12 completed\npassword: private'}])
        assert (await post())['content'][0]['text'] == 'done'
        assert '12 completed' in seen[1] and 'private' not in ''.join(seen)
