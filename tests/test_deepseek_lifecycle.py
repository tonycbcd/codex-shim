import asyncio
from pathlib import Path

import pytest

from codex_shim import server
from codex_shim.server import ShimServer


@pytest.mark.asyncio
async def test_deepseek_service_is_shared_and_stops_after_last_request(
    monkeypatch,
    tmp_path: Path,
):
    shim = ShimServer(tmp_path / "settings.json")
    events: list[str] = []

    async def start() -> None:
        events.append("start")

    async def stop() -> None:
        events.append("stop")

    monkeypatch.setattr(shim, "_start_deepseek_service", start)
    monkeypatch.setattr(shim, "_stop_deepseek_service", stop)

    await shim._acquire_deepseek_service()
    await shim._acquire_deepseek_service()
    assert events == ["start"]

    await shim._release_deepseek_service()
    assert events == ["start"]

    # Set idle timeout to 0 so the timer fires on the next event-loop tick
    shim._deepseek_idle_seconds = 0
    await shim._release_deepseek_service()
    # Stop is deferred via call_later; give the event loop a tick to execute it
    await asyncio.sleep(0.01)
    assert events == ["start", "stop"]
    assert shim._deepseek_users == 0


@pytest.mark.asyncio
async def test_deepseek_service_is_not_counted_when_startup_fails(
    monkeypatch,
    tmp_path: Path,
):
    shim = ShimServer(tmp_path / "settings.json")

    async def fail_start() -> None:
        raise RuntimeError("startup failed")

    monkeypatch.setattr(shim, "_start_deepseek_service", fail_start)

    with pytest.raises(RuntimeError, match="startup failed"):
        await shim._acquire_deepseek_service()

    assert shim._deepseek_users == 0


@pytest.mark.asyncio
async def test_deepseek_start_recycles_orphaned_managed_chrome(
    monkeypatch,
    tmp_path: Path,
):
    shim = ShimServer(tmp_path / "settings.json")
    events: list[str] = []
    health = iter((False, True))

    async def healthcheck() -> bool:
        return next(health)

    async def stop_chrome() -> None:
        events.append("stop_chrome")

    class Process:
        pid = 123
        returncode = None

    async def spawn(*args, **kwargs):
        events.append("spawn")
        return Process()

    run_script = tmp_path / "run.sh"
    run_script.write_text("#!/bin/sh\n")
    monkeypatch.setattr(shim, "_deepseek_healthcheck", healthcheck)
    monkeypatch.setattr(shim, "_stop_deepseek_chrome", stop_chrome)
    monkeypatch.setattr(server.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(server, "DEEPSEEK_RUN_SCRIPT", run_script)
    monkeypatch.setattr(server, "DEEPSEEK_LOG_FILE", tmp_path / "server.log")

    await shim._start_deepseek_service()

    assert events == ["stop_chrome", "spawn"]
    assert shim._deepseek_process is not None
    if shim._deepseek_log_handle is not None:
        shim._deepseek_log_handle.close()


def test_deepseek_resets_oversized_session_index(monkeypatch, tmp_path: Path):
    sessions_file = tmp_path / "sessions.json"
    sessions_file.write_text("x" * 101)
    sessions_file.chmod(0o644)
    monkeypatch.setattr(server, "DEEPSEEK_SESSIONS_FILE", sessions_file)
    monkeypatch.setattr(server, "DEEPSEEK_MAX_SESSIONS_BYTES", 100)

    ShimServer._reset_oversized_deepseek_sessions()

    assert sessions_file.read_text() == '{"sessions":{},"convs":{}}\n'
    assert sessions_file.stat().st_mode & 0o777 == 0o600


def test_deepseek_keeps_session_index_within_limit(monkeypatch, tmp_path: Path):
    sessions_file = tmp_path / "sessions.json"
    original = '{"sessions":{"keep":{}},"convs":{}}\n'
    sessions_file.write_text(original)
    monkeypatch.setattr(server, "DEEPSEEK_SESSIONS_FILE", sessions_file)
    monkeypatch.setattr(server, "DEEPSEEK_MAX_SESSIONS_BYTES", len(original))

    ShimServer._reset_oversized_deepseek_sessions()

    assert sessions_file.read_text() == original


@pytest.mark.parametrize('ending', ['eof', 'done', 'error', 'broken', 'empty', 'response.failed', 'response.completed'])
async def test_deepseek_sse_has_one_terminal_event(monkeypatch, tmp_path, ending):
    import json
    from aiohttp import ClientSession, web
    from aiohttp.test_utils import TestClient, TestServer

    async def upstream(request):
        wire = 'data: {"type":"response.created","response":{"id":"resp_test"}}\n\n'
        if ending == 'done':
            wire += 'data: [DONE]\n\n'
        elif ending == 'broken':
            wire += 'data: {bad\n\n'
        elif ending != 'eof':
            payload = {'type': ending, 'response': {'id': 'resp_test', 'output': []}}
            if ending == 'empty':
                payload['type'] = 'response.completed'
            elif ending == 'response.completed':
                payload['response']['output'] = [{'type': 'message', 'role': 'assistant',
                                                  'content': [{'type': 'output_text', 'text': 'ok'}]}]
            if ending == 'response.failed':
                payload['response']['error'] = {'code': 'deepseek_web_auth', 'message': 'login'}
            wire += 'data: ' + json.dumps(payload) + '\n\ndata: [DONE]\n\n'
        return web.Response(text=wire, content_type='text/event-stream')

    shim = ShimServer(tmp_path / 'settings.json')
    async def proxy(request):
        async with ClientSession() as session:
            return await shim._deepseek_codeproxy_responses(
                request, {'model': 'deepseek-flash', 'input': 'test', 'stream': True},
                session, api_key='fixture')

    app, local = web.Application(), web.Application()
    app.router.add_post('/v1/responses', upstream)
    local.router.add_post('/', proxy)
    async with TestServer(app) as origin, TestClient(TestServer(local)) as client:
        monkeypatch.setattr(server, 'DEEPSEEK_API_BASE', str(origin.make_url('')).rstrip('/'))
        r = await client.post('/')
        text = await r.text()
        events = [json.loads(l[6:]) for l in text.splitlines() if l.startswith('data: {')]
        terminal = 'response.completed' if ending == 'response.completed' else 'response.failed'
        assert [e['type'] for e in events] == ['response.created', terminal]
        assert events[-1]['response']['id'] == 'resp_test'
        if terminal == 'response.failed':
            assert events[-1]['response']['error']['message']
        assert text.count('[DONE]') == 1
        if ending == 'response.failed':
            assert shim._ds.block == server.ds.AUTH


def test_deepseek_status_transitions(tmp_path, caplog):
    ds = server.ds
    marker = tmp_path / 'account-restricted'
    state = ds.DeepSeekStatus(marker)
    for status in ('unknown', 'unknown', 'present'):
        state.observe(status)
    assert len(caplog.records) == 2
    assert state.snapshot('idle')['account'] == 'unknown'
    state.trip(ds.AUTH)
    state.observe('present')  # a stale token is not a new login
    assert state.block == ds.AUTH
    state.observe('absent')
    state.observe('present')
    assert not state.block
    state.observe('restricted')
    assert marker.read_bytes() == b''
    state = ds.DeepSeekStatus(marker)
    state.observe('present')
    state.trip(ds.AUTH)
    assert state.block == ds.RESTRICTED


@pytest.mark.asyncio
async def test_deepseek_monitor_and_private_status(monkeypatch, tmp_path):
    from aiohttp.test_utils import TestClient, TestServer
    shim = ShimServer(tmp_path / 'settings.json')
    checked = asyncio.Event()

    async def probe():
        checked.set()
        return 'missing'

    monkeypatch.setattr(server.ds, 'probe_firefox', probe)
    monkeypatch.setattr(server, '_get_deepseek_api_key', lambda: 'fixture')
    app = shim.app()
    app.cleanup_ctx.append(shim._monitor_deepseek)
    async with TestClient(TestServer(app)) as client:
        await asyncio.wait_for(checked.wait(), 1)
        path = '/api/deepseek/status'
        assert (await client.get(path)).status == 403
        r = await client.get(path, headers={'Authorization': 'Bearer fixture'})
        assert r.status == 200 and 'fixture' not in await r.text()
        status = await r.json()
        assert status['browser'] == 'tab_missing' and status['last_checked']
        assert status['service'] == 'idle'
        with pytest.raises(server.web.HTTPForbidden):
            await shim._acquire_deepseek_service()
        assert shim._deepseek_users == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('code', ['deepseek_web_auth', 'deepseek_web_account_restricted', 'other'])
async def test_deepseek_http_errors_are_sanitized(monkeypatch, tmp_path, code):
    from aiohttp import ClientSession, web
    from aiohttp.test_utils import TestServer
    shim = ShimServer(tmp_path / 'settings.json')

    async def fail(request):
        return web.json_response({'error': {'code': code, 'message': 'secret-detail'}}, status=403)

    app = web.Application()
    app.router.add_post('/v1/responses', fail)
    async with TestServer(app) as origin, ClientSession() as session:
        monkeypatch.setattr(server, 'DEEPSEEK_API_BASE', str(origin.make_url('')).rstrip('/'))
        with pytest.raises(web.HTTPBadGateway if code == 'other' else web.HTTPForbidden) as e:
            await shim._deepseek_codeproxy_responses(None, {'input': 'test'}, session, api_key='fixture')
        assert 'secret-detail' not in e.value.text
        assert shim._ds.block == (None if code == 'other' else code)


@pytest.mark.asyncio
@pytest.mark.parametrize('exit_code', [77, 78, 79, 80, 81])
async def test_deepseek_startup_block_prevents_respawn(tmp_path, monkeypatch, exit_code):
    from unittest.mock import AsyncMock
    shim = ShimServer(tmp_path / 'settings.json')
    launcher = tmp_path / 'run.sh'
    launcher.touch()
    monkeypatch.setattr(server, 'DEEPSEEK_RUN_SCRIPT', launcher)
    monkeypatch.setattr(server, 'DEEPSEEK_LOG_FILE', tmp_path / 'log')
    monkeypatch.setattr(shim, '_reset_oversized_deepseek_sessions', lambda: None)
    monkeypatch.setattr(shim, '_stop_deepseek_chrome', AsyncMock())
    spawn = AsyncMock(return_value=type('Exited', (), {'returncode': exit_code})())
    monkeypatch.setattr(server.asyncio, 'create_subprocess_exec', spawn)
    for _ in range(2):
        with pytest.raises(server.web.HTTPServiceUnavailable if exit_code >= 80 else server.web.HTTPForbidden):
            await shim._acquire_deepseek_service()
    spawn.assert_awaited_once()
    assert shim._deepseek_users == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('state', ['busy', 'offline'])
async def test_browser_circuit_recovers_only_after_probe(tmp_path, monkeypatch, state):
    from unittest.mock import AsyncMock
    shim = ShimServer(tmp_path / 'settings.json')
    start = AsyncMock()
    monkeypatch.setattr(shim, '_start_deepseek_service', start)
    shim._ds.observe(state)
    for _ in range(3):
        with pytest.raises(server.web.HTTPServiceUnavailable) as err:
            await shim._acquire_deepseek_service()
        assert err.value.headers['Retry-After'] == '300'
    start.assert_not_awaited()
    assert shim._ds.browser == state and shim._ds.login == 'unknown'
    shim._ds.observe('present')
    await shim._acquire_deepseek_service()
    start.assert_awaited_once()
    await shim._release_deepseek_service()
    await shim._cleanup(None)


def test_deepseek_readonly_turns_and_loop_protection():
    import json
    def turn(i):
        return {'type': 'function_call', 'name': 'exec_command', 'call_id': str(i),
                'arguments': json.dumps({'cmd': f'cat file{i}'})}
    items = [{'role': 'user', 'content': '只读巡检，不要修改'}]
    body = {'input': items, 'tools': [{'type': 'function', 'name': 'exec_command'}],
            'tool_choice': 'auto'}
    for i in range(45):
        items += [turn(i), {'type': 'function_call_output', 'call_id': str(i), 'output': 'ok'}]
    clean = server._sanitize_deepseek_body(body)
    assert clean['tools'] and 'execution lock' not in clean['instructions']
    assert server.DEEPSEEK_FINISHING_RULES not in clean['instructions']
    items += [turn(44)] * 4
    clean = server._sanitize_deepseek_body(body)
    assert 'tools' not in clean and 'tool_choice' not in clean
    items.append({'role': 'user', 'content': '修复问题'})
    assert server._sanitize_deepseek_body(body)['tools']


@pytest.mark.parametrize('output', [[], [{'type': 'reasoning'}],
    [{'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': '[deepseek-flash] '}]}],
    [{'type': 'function_call', 'name': 'test', 'arguments': '{broken'}]])
@pytest.mark.asyncio
async def test_deepseek_empty_non_stream_rejected(tmp_path, monkeypatch, output):
    from aiohttp import ClientSession, web
    from aiohttp.test_utils import TestServer
    shim = ShimServer(tmp_path / 'settings.json')
    async def empty(request):
        return web.json_response({'status': 'completed', 'output': output})
    app = web.Application()
    app.router.add_post('/v1/responses', empty)
    async with TestServer(app) as origin, ClientSession() as session:
        monkeypatch.setattr(server, 'DEEPSEEK_API_BASE', str(origin.make_url('')).rstrip('/'))
        with pytest.raises(web.HTTPBadGateway) as error:
            await shim._deepseek_codeproxy_responses(None, {'input': 'test', 'stream': False}, session, api_key='fixture')
        assert error.value.text == server.ds.EMPTY_MESSAGE


@pytest.mark.asyncio
async def test_deepseek_manual_recheck_is_guarded(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock
    from aiohttp.test_utils import TestServer, TestClient
    shim = ShimServer(tmp_path / 'settings.json')
    probe = AsyncMock(return_value='present')
    monkeypatch.setattr(server.ds, 'probe_firefox', probe)
    monkeypatch.setattr(server, '_get_deepseek_api_key', lambda: 'fixture')
    shim._ds.trip(server.ds.AUTH)
    shim._ds.observe('present')
    assert shim._ds.block == server.ds.AUTH
    async with TestClient(TestServer(shim.app())) as client:
        path = '/api/deepseek/recheck'
        headers = {'Authorization': 'Bearer fixture'}
        assert (await client.post(path)).status == 403
        shim._deepseek_users = 1
        assert (await client.post(path, headers=headers)).status == 409
        shim._deepseek_users = 0
        result = await client.post(path, headers=headers)
        assert result.status == 200 and (await result.json())['blocked'] is None
        shim._ds.trip(server.ds.RESTRICTED)
        assert (await client.post(path, headers=headers)).status == 403
        probe.assert_awaited_once()


def test_deepseek_stream_preserves_spaces_and_code_indent():
    parts = ['hello', ' ', 'world', '\n    ', 'example']
    events = [server._sanitize_deepseek_codeproxy_event({'type': 'response.output_text.delta', 'delta': x})
              for x in parts]
    assert ''.join(event['delta'] for event in events) == ''.join(parts)


@pytest.mark.asyncio
async def test_deepseek_cancel_releases_session_without_retry(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    shim = ShimServer(tmp_path / 'settings.json')
    started = asyncio.Event()
    sessions = []
    async def running(request, body, session, path):
        sessions.append(session)
        started.set()
        await asyncio.Future()
    monkeypatch.setattr(server, '_get_deepseek_api_key', lambda: 'fixture')
    monkeypatch.setattr(shim, '_start_deepseek_service', AsyncMock())
    monkeypatch.setattr(shim, '_deepseek_passthrough_running', running)
    task = asyncio.create_task(shim._deepseek_passthrough(None, {}))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(sessions) == 1 and sessions[0].closed and shim._deepseek_users == 0
    await shim._cleanup(None)


@pytest.mark.asyncio
async def test_deepseek_stalled_stream_gets_one_timeout(tmp_path, monkeypatch):
    from aiohttp import ClientSession, ClientTimeout, web
    from aiohttp.test_utils import TestClient, TestServer
    shim = ShimServer(tmp_path / 'settings.json')
    async def stall(request):
        response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
        await response.prepare(request)
        await response.write(b'data: {"type":"response.created","response":{"id":"resp_x"}}\n\n')
        await asyncio.sleep(.2)
        return response
    async def proxy(request):
        async with ClientSession(timeout=ClientTimeout(sock_read=.05)) as session:
            return await shim._deepseek_codeproxy_responses(request, {'input': 'test'}, session, api_key='fixture')
    upstream, local = web.Application(), web.Application()
    upstream.router.add_post('/v1/responses', stall)
    local.router.add_post('/', proxy)
    async with TestServer(upstream) as origin, TestClient(TestServer(local)) as client:
        monkeypatch.setattr(server, 'DEEPSEEK_API_BASE', str(origin.make_url('')).rstrip('/'))
        text = await (await client.post('/')).text()
        assert 'deepseek_web_timeout' in text and 'response.completed' not in text
        assert text.count('[DONE]') == 1 and 'resp_x' in text
