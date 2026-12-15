import json
import pytest
from codex_shim import gemini_coding as gc
from codex_shim.guest_agent import InvalidTurn

TASK = '用rust编写一个能并发快速循环检查价值高，有意义的域名可以捡漏的程序'
TOOLS = [{'type':'custom','name':'apply_patch'}, {'type':'function','name':'exec_command'}]
BODY = {'tools': TOOLS}


def step(action, output):
    name, ns, args = action
    return ({'name': name, 'namespace': ns, **(args if 'input' in args else {'arguments':json.dumps(args)})}, output)


def test_routing():
    assert gc.requested(TASK, BODY)
    for prompt in ['Rust怎么样', '用 Rust 编写一个程序？', TASK+'，不要创建文件', '/agent '+TASK, 'write a Rust example']:
        assert not gc.requested(prompt, BODY)
    assert not gc.requested(TASK, {'tools':TOOLS[:1]})
    assert not gc.requested(TASK, dict(BODY, tool_choice='none'))


def test_correction():
    steps = []
    for n in range(3):
        turn = gc.RustTurn(TASK, BODY, steps)
        if n:
            assert 'E0308' in turn.prompt and 'secret' not in turn.prompt
        patch = turn.decode('```rust\nfn main() { let a: i32 = false; }\n```')
        assert ('*** Add File:' if not n else '*** Update File:') in patch[2]['input']
        steps.append(step(patch, 'ok'))
        verify = gc.RustTurn(TASK, BODY, steps).local
        assert 'rustc' in verify[2]['cmd']
        steps.append(step(verify,'GW_RUST_ERROR E0308 secret'))
    assert '停止' in gc.RustTurn(TASK, BODY, steps).local
    steps[-1] = step(verify, 'GW_RUST_CHECKED')
    assert '通过类型检查' in gc.RustTurn(TASK, BODY, steps).local
    steps[-1][0]['arguments'] = '{"cmd":"other"}'
    with pytest.raises(InvalidTurn):
        gc.RustTurn(TASK, BODY, steps)


def test_rejection():
    turn = gc.RustTurn(TASK, BODY, [])
    for text in ['fn main() {}\n*** Delete File: secret', 'fn main(){include!("a");}', 'no code']:
        with pytest.raises(InvalidTurn):
            turn.decode(text)
    action = turn.decode('Rust\nfn main() {}')
    steps = [step(action, 'user rejected')]
    assert '停止' in gc.RustTurn(TASK, BODY, steps).local
    steps[0][0]['input'] = steps[0][0]['input'].replace('src/main.rs','../other')
    with pytest.raises(InvalidTurn):
        gc.RustTurn(TASK, BODY, steps)


async def test_sse_roundtrip(tmp_path, monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer
    from codex_shim import server
    config = tmp_path / 'settings.json'
    config.write_text('{"customModels":[]}')
    key = tmp_path / 'key'
    key.write_text('a' * 64)
    for k, v in {'WEB_CODING':'1','WEB_MANUAL':'1','WEB_AUTO':'1','FIREFOX_KEY_FILE':str(key)}.items():
        monkeypatch.setenv('SHIM_GEMINI_' + k, v)
    shim = server.ShimServer(config, host='127.0.0.1')
    body = dict(BODY, stream=True, input=[{'role':'user','content':'[gemini-web] '+TASK}])
    async with TestClient(TestServer(shim.app())) as client:
        ws = await client.ws_connect('/local/gemini-firefox', origin='moz-extension://test')
        await ws.send_str(key.read_text())
        for i in range(5):
            r = await client.post('/v1/responses',json=body)
            assert r.status == 200
            if i in [0, 2]:
                job = await ws.receive_json(timeout=2)
                assert TASK in job['prompt'] and 'private' not in job['prompt']
                if i == 2:
                    assert 'E0308' in job['prompt']
                await ws.send_json({'id':job['id'],'model':'auto','text':'fn main() {}' if i else 'fn main() {let n:i32=false;}'})
            events = [json.loads(l[6:]) for l in (await r.text()).splitlines() if l.startswith('data: {')]
            assert events[-1]['type']=='response.completed'
            call = events[-1]['response']['output'][0]
            if i == 4:
                assert '通过类型检查' in call['content'][0]['text']
                break
            assert call['name'] == ('exec_command' if i % 2 else 'apply_patch')
            output = ['ok','GW_RUST_ERROR E0308 private','ok','GW_RUST_CHECKED'][i]
            body['input'] += [call,dict(type=call['type']+'_output',call_id=call['call_id'],output=output)]
        await ws.close()
