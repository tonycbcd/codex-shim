import asyncio
from pathlib import Path
import socket
import subprocess
from unittest.mock import AsyncMock

import pytest
from aiohttp import web

from codex_shim import server
from codex_shim.firefox_runtime import DedicatedFirefox


@pytest.mark.parametrize('home, port', [('relative', 19222), ('/', 19222), ('/tmp/v2', 9222),
                                        ('/tmp/v2', 65536), (str(Path.home()), 19222)])
def test_unsafe_browser_config(home, port):
    with pytest.raises(ValueError):
        DedicatedFirefox(Path(home), port)


@pytest.mark.asyncio
async def test_port_collision_does_not_attach(tmp_path):
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        browser = DedicatedFirefox(tmp_path, listener.getsockname()[1])
        assert not await browser.ensure()
        assert not browser.running
        with pytest.raises(RuntimeError):
            browser.connection()
    assert not await browser.ensure()  # backoff


@pytest.mark.asyncio
async def test_dedicated_probe_restore_and_restriction(tmp_path, monkeypatch):
    shim = server.ShimServer(tmp_path / 'settings.json')
    browser = shim._firefox = DedicatedFirefox(tmp_path, 19222)
    browser.process = type('Running', (), {'pid': 123, 'returncode': None})()
    probe = AsyncMock(side_effect=['missing', 'missing', 'present', 'missing'])
    monkeypatch.setattr(server.ds, 'probe_firefox', probe)
    assert await shim._probe_deepseek(restore=False) == 'missing'
    assert await shim._probe_deepseek() == 'present'
    assert await shim._probe_deepseek() == 'missing'
    assert [c.kwargs for c in probe.await_args_list] == [{}, {}, {'restore': True}, {}]
    assert all(c.args == (browser.connection(),) for c in probe.await_args_list)
    shim._ds.trip(server.ds.RESTRICTED)
    ctx = shim._monitor_deepseek(None)
    await anext(ctx)
    await asyncio.sleep(.01)
    await ctx.aclose()
    with pytest.raises(web.HTTPForbidden):
        await shim._acquire_deepseek_service()
    assert probe.await_count == 4


@pytest.mark.asyncio
async def test_adapter_dedicated_connection(tmp_path, monkeypatch):
    shim = server.ShimServer(tmp_path / 'settings.json')
    browser = shim._firefox = DedicatedFirefox(tmp_path, 19222)
    browser.process = type('Running', (), {'pid': 123, 'returncode': None})()
    monkeypatch.setattr(server, 'DEEPSEEK_LOG_FILE', tmp_path / 'log')
    monkeypatch.setattr(server, 'DEEPSEEK_PORT', 18766)
    monkeypatch.setattr(server, 'port_free', lambda port: port == 18766)
    monkeypatch.setenv('SECRET_TEST', 'private')
    spawn = AsyncMock(return_value=type('Stopped', (), {'returncode': 77})())
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    shim._stop_deepseek_chrome = AsyncMock()
    with pytest.raises(web.HTTPForbidden):
        await shim._acquire_deepseek_service()
    env = spawn.await_args.kwargs['env']
    assert env['PORT'] == '18766' and env['HOST'] == '127.0.0.1'
    assert 'SECRET_TEST' not in env and browser.connection().items() <= env.items()
    assert shim._ds.block == server.ds.AUTH and shim._ds.login == 'unverified'
    assert browser.running and shim._deepseek_users == 0
    shim._stop_deepseek_chrome.assert_not_called()


def test_tab_recovery_never_navigates_shared_or_existing_tab():
    subprocess.run(['node', '--input-type=module', '-e', '''
        import assert from 'node:assert/strict';
        import {FirefoxWeb} from './scripts/deepseek-firefox.mjs';
        const b = new FirefoxWeb(), calls = [], contexts = [];
        b.rpc = async (method, args) => {calls.push([method,args]); return {contexts, context:'new'}};
        await assert.rejects(b.restoreTab(), /identity mismatch/);
        assert.equal(calls.length, 0);
        b.dedicated = true;
        contexts.push({userContext:'default',url:'https://chat.deepseek.com/sign_in'});
        await b.restoreTab();
        assert.equal(calls.length, 1);
        contexts[0].url = 'https://example.org/';
        await b.restoreTab();
        assert.deepEqual(calls.at(-1), ['browsingContext.navigate',
            {context:'new',url:'https://chat.deepseek.com/',wait:'none'}]);
    '''], check=True, cwd=Path(__file__).resolve().parents[1], timeout=10)
