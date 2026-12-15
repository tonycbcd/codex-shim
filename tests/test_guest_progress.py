import json
import shlex
import subprocess

import pytest
from aiohttp.test_utils import TestClient, TestServer

from codex_shim import guest_progress as progress, server


def test_readonly_probe(tmp_path):
    def run():
        return subprocess.check_output(shlex.split(progress._COMMAND), cwd=tmp_path, text=True).strip()
    assert run() == 'NO_PROGRESS_DATA'
    (tmp_path / 'private').write_text('{"completed":10,"total":10}')
    (tmp_path / 'progress.json').symlink_to(tmp_path / 'private')
    (tmp_path / 'status.json').write_text('{"completed":true,"total":40}')
    assert run() == 'NO_PROGRESS_DATA'
    (tmp_path / 'bulk.json').write_text('{"done":12,"total":40,"secret":"never emit"}')
    assert run() == 'CODEX_PROGRESS bulk.json 12 40 -1'


def test_check_requires_explicit_intent_and_tool():
    assert progress.requested('再看下当前任务进度如何')
    assert not progress.requested('解释任务进度如何计算')
    assert not progress.requested('进度 12/40')
    assert not progress.command({'tools': [{'type': 'function', 'name': 'exec_command'}], 'tool_choice': 'none'})
    assert not progress.command({})
    assert progress.receipt([{}, {'type': 'function_call', 'name': 'exec_command', 'call_id': 'other'},
                             {'type': 'function_call_output', 'call_id': 'other'}]) is None


@pytest.mark.parametrize('lite', [True, False])
@pytest.mark.parametrize('output', ['CODEX_PROGRESS progress.json 12 40 2', 'NO_PROGRESS_DATA',
                                    'bwrap: No permissions to create new namespace'])
async def test_progress_roundtrip(monkeypatch, tmp_path, lite, output):
    monkeypatch.setenv('SHIM_GEMINI_WEB_MANUAL', '1')
    monkeypatch.setenv('SHIM_GEMINI_WEB_AUTO', '1')
    settings = tmp_path / 'settings.json'
    settings.write_text('{"customModels": []}')
    shim = server.ShimServer(settings, host='127.0.0.1')
    seen = []

    async def guest(prompt):
        seen.append(prompt)
        return '30%'

    monkeypatch.setattr(shim, '_guest_answer', guest)
    tool = {'type': 'function', 'name': 'exec_command'}
    history = [{'role': 'user', 'content': 'private history'},
               {'role': 'user', 'content': '[gemini-web] 再看下当前任务进度如何'}]
    body = {'stream': True, 'input': history}
    if lite:
        history.insert(0, {'type': 'additional_tools', 'role': 'developer', 'tools': [
            {'type': 'namespace', 'name': 'functions', 'tools': [{'type': 'custom', 'name': 'exec'}, tool]}]})
    else:
        body['tools'] = [tool]
    async with TestClient(TestServer(shim.app())) as client:
        async def post():
            response = await client.post('/v1/responses', json=body)
            events = [json.loads(line[6:]) for line in (await response.text()).splitlines() if line.startswith('data: {')]
            completed = [e for e in events if e['type'] == 'response.completed']
            assert len(completed) == 1
            return completed[0]['response']['output'][-1]
        call = await post()
        assert not seen
        if lite:
            assert call['namespace'] == 'functions' and 'tools.exec_command' in call['input']
        else:
            assert json.loads(call['arguments'])['cmd'] == progress._COMMAND
        history.extend([call, {'type': call['type'] + '_output', 'call_id': call['call_id'],
                               'output': 'private data\n' + output}])
        answer = (await post())['content'][0]['text']
        if output.startswith('CODEX_PROGRESS'):
            assert answer == '30%' and len(seen) == 1
            assert 'private' not in seen[0] and 'failed=2' in seen[0]
        else:
            assert not seen and ('沙箱' in answer or '未取得' in answer)
