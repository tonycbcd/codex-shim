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
        body['input'] = [{'role':'user','content':'[gemini-web] '+CODE}]
        for reply, name, output in [
            (tool('read', path='calc.py'), 'exec_command', 'old'),
            (tool('patch', patch=UPDATE), 'apply_patch', 'ok'),
            (tool('verify'), 'exec_command', 'exit code 0'),
            (tool('finish', answer='verified'), None, None),
        ]:
            r = await client.post('/v1/responses', json=body)
            assert r.status == 200
            job = await ws.receive_json(timeout=2)
            assert 'Tool-calling protocol' in job['prompt'] and TASK not in job['prompt']
            await ws.send_json({'id': job['id'], 'model': 'auto', 'text': reply})
            events = [json.loads(l[6:]) for l in (await r.text()).splitlines() if l.startswith('data: {')]
            assert events[-1]['type'] == 'response.completed'
            call = events[-1]['response']['output'][0]
            assert call.get('name') == name
            if name:
                body['input'] += [call, dict(type=call['type']+'_output', call_id=call['call_id'], output=output)]
            else:
                assert call['content'][0]['text'] == 'verified'
        await ws.close()


def tool(name, **args):
    return json.dumps({'name': name, 'arguments': args})


CODE = '/code {"share":true,"edit":["calc.py"],"verify":"python3 -m py_compile calc.py"} repair'
UPDATE = '*** Begin Patch\n*** Update File: calc.py\n@@\n-old\n+new\n*** End Patch'


def test_code_repair_and_recheck():
    steps = []
    for i in range(2):
        current = gc.CodeTurn(CODE, BODY, steps)
        with pytest.raises(InvalidTurn):
            current.decode(tool('patch', patch=UPDATE))
        read = current.decode('tool_call\n' + tool('read', path='calc.py'))
        steps.append(step(read, 'old\npassword: private'))
        current = gc.CodeTurn(CODE, BODY, steps)
        assert 'private' not in current.prompt
        change = current.decode('Code snippet\n' + tool('patch', patch=UPDATE))
        steps.append(step(change, 'ok'))
        verify = gc.CodeTurn(CODE, BODY, steps).decode(tool('verify'))
        assert verify[2]['cmd'] == 'python3 -m py_compile calc.py'
        steps.append(step(verify, 'exit code 0' if i else 'SyntaxError'))
    assert gc.CodeTurn(CODE, BODY, steps).decode(tool('finish', answer='ok')) == 'ok'
    steps[-1][0]['arguments'] = '{"cmd":"other"}'
    with pytest.raises(InvalidTurn):
        gc.CodeTurn(CODE, BODY, steps)


@pytest.mark.parametrize('path', ['../out', '/tmp/out', '.env', 'a/.secret', 'private.key'])
def test_code_paths(path):
    with pytest.raises(InvalidTurn):
        gc.CodeTurn(CODE.replace('calc.py', path), BODY, [])


def test_code_new_javascript():
    cmd = '/code {"share":true,"create":["add.js"]} write add function'
    probe = gc.CodeTurn(cmd, BODY, []).local
    assert '未写入' in gc.CodeTurn(cmd, BODY, [step(probe, 'exit code 1')]).local
    preflight = [step(probe, 'GW_NEW_OK')]
    current = gc.CodeTurn(cmd, BODY, preflight)
    patch = '*** Begin Patch\n*** Add File: add.js\n+const add = (a,b) => a+b;\n*** End Patch'
    action = current.decode(tool('patch', patch=patch))
    assert action[2]['input'] == patch
    for bad in [tool('verify'), tool('patch', patch=patch.replace('add.js', 'out.js')),
                tool('patch', patch=patch.replace('+const', '*** Delete File: other\n+const')),
                tool('patch', patch=patch) + tool('finish', answer='ok'), tool('exec_command', cmd='other')]:
        with pytest.raises(ValueError):
            current.decode(bad)
    with pytest.raises(InvalidTurn):
        gc.CodeTurn(cmd, BODY, preflight + [step(action, 'ok')]).decode(tool('patch', patch=patch))
    with pytest.raises(InvalidTurn):
        gc.CodeTurn(cmd.replace('true', 'false'), BODY, [])


NATURAL = '允许共享并修改 `calc.py`、`test_calc.py`，运行 `pytest -q`。修复加法并补测试。'


def test_natural_scope_is_explicit():
    notice = gc.coding_turn('帮我检查当前项目的问题，修改代码并运行测试', BODY, [])
    assert '允许共享并修改' in notice.local and not hasattr(notice, 'prompt')
    for prompt in ['不要修改代码', '如何修改代码？', '/agent {} 修改代码', '你好']:
        assert gc.coding_turn(prompt, BODY, []) is None
    for prompt in ['允许共享并修改所有文件', NATURAL.replace('calc.py', '../out')]:
        with pytest.raises(InvalidTurn):
            gc.coding_turn(prompt, BODY, [])
    assert not gc.coding_turn('允许共享并修改 `a.py`。修复错误', BODY, []).verify


def test_natural_two_files_and_recovery():
    steps = []
    def turn():
        return gc.coding_turn(NATURAL, BODY, steps)
    for path in ['calc.py', 'test_calc.py', 'calc.py']:
        read = turn().decode(tool('read', path=path))
        steps.append(step(read, 'old' + '"' * 3400))
        patch = UPDATE.replace('calc.py', path).replace('new', 'n' * 3400)
        steps.append(step(turn().decode(tool('patch', patch=patch)), 'ok'))
        if path == 'test_calc.py' or len(steps) == 7:
            verify = turn().decode(tool('verify'))
            assert verify[2]['cmd'] == 'pytest -q'
            steps.append(step(verify, 'exit code 1' if len(steps) == 4 else 'exit code 0'))
    assert len(steps) == 8 and len(turn().prompt) <= 32000
    assert '[omitted]' in turn().prompt and 'exit code 0' in turn().prompt
    assert set(turn().allowed) == {'finish'}
    steps[-1] = step(verify, 'user rejected command')
    assert '已停止' in turn().local


PROJECT = '检查当前项目的问题，修改代码并运行测试。'


def test_project_discovery_and_retest(monkeypatch, tmp_path):
    import shlex
    import subprocess

    steps = []
    def turn():
        return gc.coding_turn(PROJECT, BODY, steps)

    monkeypatch.delenv('SHIM_GEMINI_WEB_PROJECT', raising=False)
    assert '尚未读取' in turn().local
    monkeypatch.setenv('SHIM_GEMINI_WEB_PROJECT', '1')
    assert gc.coding_turn('不要' + PROJECT, BODY, []) is None
    for path in ['calc.py', 'test_calc.py', 'secret.py', '.hidden.py', 'credentials.py',
                 'node_modules/a.js', '.git/module.py', 'config/auth.py']:
        file = tmp_path / path
        file.parent.mkdir(exist_ok=True)
        file.touch()
    (tmp_path / 'link.py').symlink_to(tmp_path / 'secret.py')
    probe = turn().local
    output = subprocess.check_output(shlex.split(probe[2]['cmd']), cwd=tmp_path, text=True)
    assert output.strip() == 'GW_PROJECT=["calc.py", "test_calc.py"]'
    steps.append(step(probe, output))
    verify = turn().local
    assert verify[2]['cmd'] == 'python3 -m pytest -q'
    steps.append(step(verify, 'exit code 1'))
    assert turn().edit == ['calc.py'] and 'patch' not in turn().allowed
    for path in ['test_calc.py', 'calc.py']:
        steps.append(step(turn().decode(tool('read', path=path)), 'old'))
    for path in ['test_calc.py', 'outside.py']:
        with pytest.raises(InvalidTurn):
            turn().decode(tool('patch', patch=UPDATE.replace('calc.py', path)))
    steps.append(step(turn().decode(tool('patch', patch=UPDATE)), 'ok'))
    assert turn().local == verify
    steps.append(step(verify, '1 passed\nexit code 0'))
    assert set(turn().allowed) == {'finish'}
    steps[-1] = step(verify, 'user rejected command')
    assert '已停止' in turn().local
    steps[:] = [step(probe, 'user rejected command')]
    assert '未获得' in turn().local
    steps[:] = [step(probe, 'GW_PROJECT=["go.mod", "package.json"]')]
    assert '不明确' in turn().local
    steps[:] = [step(verify, output)]
    with pytest.raises(InvalidTurn):
        turn()


@pytest.mark.parametrize('marker,src,cmd', [('go.mod', 'main.go', 'go test ./...'),
    ('Cargo.toml', 'src/main.rs', 'cargo test --offline --locked'),
    ('package.json', 'src/index.ts', 'npm test')])
def test_project_runner(monkeypatch, marker, src, cmd):
    monkeypatch.setenv('SHIM_GEMINI_WEB_PROJECT', '1')
    probe = gc.coding_turn(PROJECT, BODY, []).local
    steps = [step(probe, 'GW_PROJECT=' + json.dumps([marker, src]))]
    assert gc.coding_turn(PROJECT, BODY, steps).local[2]['cmd'] == cmd

PORT = '你重新用golang编写个一样的程序'
GO = 'package main\nfunc main() {}\n'


def test_go_port(monkeypatch, tmp_path):
    import subprocess, shlex
    monkeypatch.setenv('SHIM_GEMINI_WEB_PROJECT', '1')
    monkeypatch.delenv('SHIM_GEMINI_WEB_CONTEXT', raising=False)
    assert gc.coding_turn(PORT, BODY, []) is None
    monkeypatch.setenv('SHIM_GEMINI_WEB_CONTEXT', '1')
    for text in ['不要'+PORT, PORT+'？', '用Go编写一个程序', '用 Go 重写并删除原程序']:
        assert gc.coding_turn(text, BODY, []) is None
    assert gc.coding_turn(PORT, dict(BODY, tool_choice='none'), []) is None
    def turn(*steps):
        return gc.coding_turn(PORT, BODY, steps)
    probe = turn().local
    def read():
        return subprocess.run(shlex.split(probe[2]['cmd']), cwd=tmp_path, text=True,
                              capture_output=True).stdout
    src = tmp_path / 'main.rs'
    src.write_text('fn main() {}\n')
    output = read()
    first = step(probe, output)
    assert 'fn main()' in turn(first).prompt
    assert turn(step(probe, output.split('GW_END')[0])).local
    with pytest.raises(InvalidTurn):
        turn(step(probe, output.replace('main', 'fake')))
    with pytest.raises(InvalidTurn):
        turn(first).decode(GO+'*** Delete File: main.rs')
    edit = turn(first).decode(GO)
    assert turn(first).decode('Go\n' + GO) == edit
    assert '*** Add File: go-port/main.go' in edit[2]['input']
    assert '停止' in turn(first, step(edit, 'denied')).local
    second = step(edit, 'ok')
    build = turn(first, second).local
    assert '编译通过' in turn(first, second, step(build, 'GW_GO_BUILT')).local
    retry = turn(first, second, step(build, 'GW_GO_ERROR missing import'))
    assert 'missing import' in retry.prompt
    assert '*** Update File: go-port/main.go' in retry.decode(GO)[2]['input']
    with pytest.raises(InvalidTurn):
        turn(first, step(('apply_patch', None, {'input':edit[2]['input'].replace('main.go','other.go')}), 'ok'))
    src.write_text('fn main() {} // password=abc')
    assert '未发送' in turn(step(probe, read())).local
    src.write_text('x' * 22001)
    assert not read()
    src.write_text('fn main() {}')
    (tmp_path/'lib.rs').touch()
    assert not read()
    (tmp_path/'lib.rs').unlink()
    (tmp_path/'go-port').symlink_to(tmp_path/'absent')
    assert not read()


def test_graph_scope(monkeypatch):
    query = '分析当前项目中 sum 的调用关系'
    monkeypatch.setenv('SHIM_GEMINI_WEB_PROJECT','1')
    monkeypatch.delenv('SHIM_GEMINI_WEB_CONTEXT', raising=False)
    assert gc.coding_turn(query, BODY, []) is None
    monkeypatch.setenv('SHIM_GEMINI_WEB_CONTEXT','1')
    assert gc.coding_turn('查看当前项目进度', BODY, []) is None
    assert gc.coding_turn(query, dict(BODY, tool_choice='none'), []) is None
    probe = gc.coding_turn(query, BODY, []).local
    def answer(output):
        return gc.coding_turn(query, BODY, [step(probe,output)])
    assert '未取得' in answer('GW_INDEX').local
    assert '未命中' in answer('GW_HITS={}').local
    assert '未发送' in answer('GW_HITS={"a.py":"password=123"}').local
    with pytest.raises(InvalidTurn):
        answer('GW_HITS={"../outside.py":"1 foo"}')
    with pytest.raises(InvalidTurn):
        gc.coding_turn(query+' changed', BODY, [step(probe, 'GW_HITS={}')])
    reply = answer('GW_HITS={"a.py":"1 def sum"}')
    assert '1 def sum' in reply.prompt and reply.decode('ok') == 'ok'


def test_graph_cli(monkeypatch, tmp_path):
    import shutil, shlex, subprocess
    if not shutil.which('codegraph'):
        pytest.skip('requires CodeGraph CLI')
    for key in ['SHIM_GEMINI_WEB_PROJECT','SHIM_GEMINI_WEB_CONTEXT']:
        monkeypatch.setenv(key,'1')
    monkeypatch.setenv('CODEGRAPH_TELEMETRY','0')
    (tmp_path/'main.rs').write_text('mod calc;\nfn main() { println!("{}",calc::sum(2,3)); }\n')
    (tmp_path/'calc.rs').write_text('pub fn sum(a:i32,b:i32)->i32 { a+b }\n')
    def run(prompt):
        probe = gc.coding_turn(prompt, BODY, []).local
        proc = subprocess.run(shlex.split(probe[2]['cmd']), cwd=tmp_path, capture_output=True, text=True)
        return gc.coding_turn(prompt,BODY,[step(probe,proc.stdout+proc.stderr)])
    assert '未取得' in run('/graph main sum').local
    assert not (tmp_path/'.codegraph').exists()
    subprocess.run(['codegraph','init','.'], cwd=tmp_path, check=True, capture_output=True)
    for prompt in ['/graph main sum', PORT]:
        reply = run(prompt)
        assert 'fn main()' in reply.prompt and 'pub fn sum' in reply.prompt
    (tmp_path/'extra.rs').write_text('fn unrelated() {}')
    assert '未取得' in run(PORT).local


@pytest.fixture
def autonomous(monkeypatch):
    for switch in ('CONTEXT', 'PROJECT', 'AUTONOMOUS'):
        monkeypatch.setenv('SHIM_GEMINI_WEB_' + switch, '1')


@pytest.mark.parametrize('body', [BODY, {'tools': [{'type': 'namespace', 'name': 'functions', 'tools': [
    {'type': 'custom', 'name': 'exec'}, {'type': 'function', 'name': 'exec_command'}]}]}])
def test_autonomous_search(autonomous, body):
    steps = []
    def turn():
        return gc.coding_turn('main 为什么会走到加法？', body, steps)

    assert turn().decode(tool('finish', answer='直接回答')) == '直接回答'
    for query in ['password=123', 'a' * 401, 'a\nb']:
        with pytest.raises(InvalidTurn):
            turn().decode(tool('explore', query=query))
    probe = turn().decode(tool('explore', query='main'))
    call, _ = step(probe, '')
    key = 'input' if 'input' in call else 'arguments'
    call[key] = call[key].replace('python3', 'python4')
    with pytest.raises(InvalidTurn):
        gc.coding_turn('main?', body, [(call, 'GW_HITS={}')])
    steps.append(step(probe, 'GW_HITS={}'))
    with pytest.raises(InvalidTurn):
        turn().decode(tool('explore', query='MAIN'))
    second = turn().decode(tool('explore', query='calc sum'))
    steps.append(step(second, 'GW_HITS={"src/calc.rs":"1 sum"}'))
    assert '1 sum' in turn().prompt and set(turn().allowed) == {'finish'}
    with pytest.raises(InvalidTurn):
        turn().decode(tool('explore', query='more'))
    with pytest.raises(InvalidTurn):
        turn().decode(tool('patch', patch=UPDATE))
    steps.append(step(second, 'GW_HITS={}'))
    with pytest.raises(InvalidTurn):
        turn()


def test_search_boundaries(autonomous):
    assert gc.coding_turn('你好', {}, []) is None
    assert gc.coding_turn('/agent hello', BODY, []) is None
    assert gc.coding_turn('你好', dict(BODY, tool_choice='none'), []) is None
    assert 'explore' not in gc.coding_turn(CODE, BODY, []).allowed
    assert gc.coding_turn('/graph main', BODY, []).local[0] == 'exec_command'
    probe = gc.coding_turn('main?', BODY, []).decode(tool('explore', query='main'))
    for output in ['GW_INDEX', 'GW_HITS={"a.py":"password=123"}']:
        assert gc.coding_turn('main?', BODY, [step(probe, output)]).local


def test_project_search_then_repair(autonomous):
    steps = []
    def turn():
        return gc.coding_turn(PROJECT, BODY, steps)

    steps.append(step(turn().local, 'GW_PROJECT=["calc.py","test_calc.py"]'))
    verify = turn().local
    steps.append(step(verify, 'exit code 1'))
    for query in ['add', 'sum']:
        steps.append(step(turn().decode(tool('explore', query=query)), 'GW_HITS={"calc.py":"1 old"}'))
    assert '1 old' in turn().prompt and set(turn().allowed) == {'finish', 'read'}
    steps.append(step(turn().decode(tool('read', path='calc.py')), 'old'))
    steps.append(step(turn().decode(tool('patch', patch=UPDATE)), 'Done'))
    assert turn().local == verify
    steps.append(step(verify, 'exit code 0'))
    assert set(turn().allowed) == {'finish'}


AUTO = '/auto 改进加法，保留原有接口'


@pytest.mark.parametrize('native', [False, True])
def test_auto_repair_loop(autonomous, monkeypatch, native):
    if native:
        monkeypatch.setenv('SHIM_GEMINI_WEB_AGENT', '1')
        monkeypatch.setenv('SHIM_GEMINI_WEB_AGENT_ROOT', '/work/demo')
    steps = []
    def turn():
        return gc.coding_turn(AUTO.removeprefix('/auto ') if native else AUTO, BODY, steps)

    if native:
        probe = turn().decode(tool('start_project'))
    else:
        probe = turn().local
        assert gc.coding_turn('允许共享并修改当前项目并运行测试，改进加法', BODY, []).local == probe
    steps.append(step(probe, 'GW_PROJECT=["calc.py","test_calc.py"]'))
    verify = turn().local
    steps.append(step(verify, 'Process exited with code 0\n' + 'x' * 5000))
    assert 'read' in turn().allowed and 'patch' not in turn().allowed
    for query in ('main', 'add'):
        steps.append(step(turn().decode(tool('explore', query=query)), 'GW_HITS={"calc.py":"1 old"}'))
    for attempt in range(4):
        assert 'patch' not in turn().allowed
        steps.append(step(turn().decode(tool('read', path='calc.py')), 'old'))
        with pytest.raises(InvalidTurn):
            turn().decode(tool('read', path='calc.py'))
        patch = turn().decode(tool('patch', patch=UPDATE))
        steps.append(step(patch, 'Done'))
        assert turn().local == verify
        steps.append(step(verify, 'exit code 1'))
    assert len(steps) == gc.AUTO_STEPS and '仍失败' in turn().local
    steps[-1] = step(verify, 'exit code 0')
    assert set(turn().allowed) == {'finish'}
    assert '4 个补丁' in turn().decode(tool('finish', answer='完成'))
    steps.append(step(verify, 'exit code 0'))
    with pytest.raises(InvalidTurn):
        turn()


def test_auto_guardrails(autonomous, monkeypatch):
    from codex_shim import guest_agent, gemini_context
    assert not gemini_context.excerpts([{'role':'user', 'content':AUTO}])
    assert isinstance(gc.coding_turn('如何改进加法？', BODY, []), gc.ResearchTurn)
    steps = [step(gc.coding_turn(AUTO, BODY, []).local, 'GW_PROJECT=["calc.py","test_calc.py"]')]
    verify = gc.coding_turn(AUTO, BODY, steps).local
    for result in ('denied', 'still running', 'exit code 0\nexit code 1'):
        assert isinstance(gc.coding_turn(AUTO, BODY, steps + [step(verify, result)]).local, str)
    monkeypatch.delenv('SHIM_GEMINI_WEB_AUTONOMOUS')
    assert '未启用' in gc.coding_turn(AUTO, BODY, []).local
    items = [{'type':kind, 'call_id':'call_gwa_' + 'a'*32}
             for _ in range(9) for kind in ('function_call','function_call_output')]
    with pytest.raises(InvalidTurn):
        guest_agent.split(items)
    assert len(guest_agent.split(items, limit=gc.AUTO_STEPS)[1]) == 9


def test_native_scope(autonomous, monkeypatch, tmp_path):
    import subprocess
    task = '把加法改对，然后验证'
    monkeypatch.setenv('SHIM_GEMINI_WEB_AGENT', '1')
    for bad in ['', '/', 'relative', '/work/../other']:
        monkeypatch.setenv('SHIM_GEMINI_WEB_AGENT_ROOT', bad)
        assert 'start_project' not in gc.coding_turn('你好', BODY, []).allowed
    root = tmp_path / "a ' project"
    root.mkdir()
    (root / 'calc.py').touch()
    monkeypatch.setenv('SHIM_GEMINI_WEB_AGENT_ROOT', str(root))
    turn = gc.coding_turn(task, BODY, [])
    assert turn.decode(tool('finish', answer='你好')) == '你好'
    cmd = ['sh', '-c', turn.decode(tool('start_project'))[2]['cmd']]
    assert 'calc.py' in subprocess.check_output(cmd, cwd=root, text=True)
    denied = subprocess.run(cmd, cwd=tmp_path, capture_output=True)
    assert denied.returncode and not denied.stdout
    with pytest.raises(InvalidTurn):
        turn.decode(tool('start_project', cmd='npm test'))
    with pytest.raises(InvalidTurn):
        gc.coding_turn(task, BODY, [step(gc.coding_turn(AUTO, BODY, []).local, 'GW_PROJECT=[]')])
    steps = [step(turn.decode(tool('explore', query='calc')), 'GW_HITS={}')]
    assert 'start_project' not in gc.coding_turn(task, BODY, steps).allowed
    assert 'start_project' not in gc.coding_turn('你好', {'tools':TOOLS[1:]}, []).allowed
    assert gc.coding_turn('你好', dict(BODY, tool_choice='none'), []) is None
    assert gc.coding_turn('再看下当前任务进度如何', BODY, []) is None


def test_lite_go_port_capabilities(monkeypatch):
    import hashlib
    monkeypatch.setenv('SHIM_GEMINI_WEB_GO_PORT', '1')
    def block(*members):
        return dict(type='additional_tools', role='developer', tools=[
            dict(type='namespace', name='functions', tools=list(members))])
    shell = block(dict(type='custom', name='exec'), TOOLS[1])
    patch = block(TOOLS[0])
    past = [{'role':'user', 'content':'old'}, block(), {'role':'user', 'content':PORT}]
    body = dict(input=[shell, patch] + past, tool_choice='auto')
    read = gc.coding_turn(PORT, body, []).local
    assert read[:2] == ('exec', 'functions')
    src = 'fn main() {}'
    result = 'GW_SOURCE=' + json.dumps(src) + '\nGW_END=' + hashlib.sha256(src.encode()).hexdigest()
    first = step(read, result)
    assert gc.coding_turn(PORT, body, [first]).decode(GO)[:2] == ('apply_patch', 'functions')
    assert 'bwrap' in gc.coding_turn(PORT, body, [step(read, 'bwrap: No permissions')]).local
    body['input'] = [shell, *past, patch]
    answer = gc.coding_turn(PORT, body, [first]).decode(GO)
    assert '未写入' in answer and 'package main' in answer
    body['input'] = [block(), *past, shell, patch]
    assert 'exec_command' in gc.coding_turn(PORT, body, []).local
    assert 'tool_choice' in gc.coding_turn(PORT, dict(BODY, tool_choice='none'), []).local
    assert not gc.can_run(gc.tools({'tools':[dict(TOOLS[1], defer_loading=True)]}))
