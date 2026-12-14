import asyncio
import logging
from pathlib import Path
import subprocess
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from codex_shim import server, firefox_runtime as runtime


@pytest.fixture
def browser(tmp_path):
    profile = tmp_path / 'profile'
    profile.mkdir()
    (profile / 'lock').symlink_to('localhost:+321')
    process = tmp_path / '321'
    process.mkdir()
    (tmp_path / 'uptime').write_text('123 0')
    (process / 'stat').write_text('321 (firefox) ' + '0 ' * 20)
    (process / 'comm').write_text('firefox\n')
    (process / 'cmdline').write_bytes(f'firefox\0--profile\0{profile}\0'.encode())
    (process / 'status').write_text('VmRSS:\t1024 kB\n')
    return runtime.FirefoxHeartbeat(tmp_path, proc=tmp_path)


def test_heartbeat_intervals(browser, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=runtime.__name__)
    clock = 0
    monkeypatch.setattr(runtime.time, 'monotonic', lambda: clock)
    browser.check()
    assert browser.state == 'running' and browser.rss_kib == 1024 and browser.uptime == 123
    (browser.proc / '321/status').write_text('VmRSS:\t2048 kB\n')
    for clock in (30, 60, 299, 300):
        browser.check()
        assert browser.rss_kib == (1024 if clock == 30 else 2048)
        assert caplog.text.count('Firefox heartbeat') == (2 if clock == 300 else 1)
    (browser.profile / 'lock').unlink()
    browser.check()
    assert browser.state == 'offline' and browser.rss_kib is None
    assert 'offline' in caplog.text


@pytest.mark.parametrize('flag', ['--remote-debugging-port=9222', '--marionette'])
def test_control_flags(browser, flag):
    with (browser.proc / '321/cmdline').open('ab') as f:
        f.write(flag.encode())
    browser.check()
    assert browser.state == 'unexpected_control_flags' and browser.rss_kib is None


@pytest.mark.parametrize('name', ['comm', 'cmdline'])
def test_stale_pid(browser, name):
    (browser.proc / '321' / name).write_text('other')
    browser.check()
    assert browser.state == 'offline'


def test_no_debug_launcher():
    script = Path(__file__).resolve().parents[1] / 'scripts/dedicated-firefox.sh'
    assert subprocess.run(['sh', str(script), '9222']).returncode == 2
    assert '--remote-debugging' not in script.read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['/v1/responses', '/v1/responses/compact'])
async def test_manual_mode(browser, tmp_path, monkeypatch, path):
    (tmp_path / "settings.json").write_text("{}")
    shim = server.ShimServer(tmp_path / 'settings.json')
    shim._firefox = browser
    probe = AsyncMock()
    spawn = AsyncMock()
    monkeypatch.setattr(server.ds, 'probe_firefox', probe)
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    monkeypatch.setattr(server, '_get_deepseek_api_key', lambda: 'fixture')
    app = shim.app()
    app.cleanup_ctx.append(shim._monitor_deepseek)
    async with TestClient(TestServer(app)) as client:
        headers = {'Authorization': 'Bearer fixture'}
        assert (await client.get('/api/deepseek/status')).status == 403
        for method, endpoint in ((client.get, 'status'), (client.post, 'recheck')):
            response = await method('/api/deepseek/' + endpoint, headers=headers)
            data = await response.json()
            assert data['browser'] == 'running' and data['login'] == 'unknown'
            assert data['transport'] == 'unavailable' and data['service'] == 'monitor_only'
        body = {'input': '[deepseek-flash] hello', 'model': 'test'}
        r = await client.post(path, json=body)
        assert r.status == 503 and '未接入' in await r.text()
        shim._ds.trip(server.ds.RESTRICTED)
        assert (await client.post(path, json=body)).status == 403
        assert (await client.post('/api/deepseek/recheck', headers=headers)).status == 403
        assert (await client.get('/health')).status == 200
    spawn.assert_not_called()
    probe.assert_not_called()
    assert (browser.profile / 'lock').is_symlink()


@pytest.mark.asyncio
@pytest.mark.parametrize('endpoint', ['responses', 'responses/compact'])
async def test_failed_choice_does_not_replace_session(browser, tmp_path, monkeypatch, endpoint):
    shim = server.ShimServer(tmp_path / 'settings.json')
    shim._firefox = browser
    shim._session_platforms['existing'] = 'kimi'
    monkeypatch.setattr(server, '_get_deepseek_api_key', lambda: 'fixture')
    async with TestClient(TestServer(shim.app())) as client:
        for sid in ['existing', 'new']:
            r = await client.post('/v1/' + endpoint, headers={'session_id': sid},
                                  json={'input': '[deepseek-flash] test', 'stream': True})
            assert r.status == 503
            assert shim._session_platforms == {'existing': 'kimi'}


@pytest.mark.asyncio
async def test_readiness_never_inferred_from_browser(browser, tmp_path, monkeypatch):
    shim = server.ShimServer(tmp_path / 'settings.json')
    shim._firefox = browser
    monkeypatch.setattr(server, '_get_deepseek_api_key', lambda: 'fixture')
    path = '/api/deepseek/ready'
    headers = {'Authorization': 'Bearer fixture'}
    async with TestClient(TestServer(shim.app())) as client:
        assert (await client.get(path)).status == 403
        for restricted in [False, True]:
            if restricted:
                shim._ds.trip(server.ds.RESTRICTED)
            browser.check()
            r = await client.get(path, headers=headers)
            assert r.status == 503 and r.headers['Cache-Control'] == 'no-store'
            assert await r.json() == {'ready': False, 'reason': server.ds.RESTRICTED if restricted
                                      else 'deepseek_transport_unavailable'}
            assert (await (await client.get('/api/deepseek/status', headers=headers)).json())['ready'] is False
