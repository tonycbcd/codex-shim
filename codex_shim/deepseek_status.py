"""Local observations only. A browser token is not proof of account access."""
import asyncio
import logging
from pathlib import Path
import time

from aiohttp import web

AUTH = 'deepseek_web_auth'
MISSING = 'deepseek_web_tab_missing'
RESTRICTED = 'deepseek_web_account_restricted'
MESSAGES = {
    AUTH: 'DeepSeek Web 登录已失效，请重新登录并等待本地检查。',
    MISSING: '请在 Firefox 普通窗口打开 chat.deepseek.com 并保持标签页开启。',
    RESTRICTED: 'DeepSeek Web 账号受限，已停止请求，请查看官网通知或联系官方支持。',
}
PROBE = Path(__file__).resolve().parents[1] / 'scripts' / 'deepseek-status.mjs'
log = logging.getLogger(__name__)


async def probe_firefox():
    proc = await asyncio.create_subprocess_exec(
        'node', str(PROBE), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        data, _ = await asyncio.wait_for(proc.communicate(), 10)
        return data.strip().decode('ascii') if proc.returncode == 0 else 'unknown'
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


class DeepSeekStatus:
    def __init__(self, marker: Path | None = None):
        self.marker = marker
        self.block = None
        self.browser = self.login = 'unknown'
        self.last_checked = self.issue = None
        self.seen_absent = False
        if marker and marker.exists():
            self.trip(RESTRICTED)

    def notice(self, issue):
        if issue != self.issue:
            log.warning('deepseek_status %s -> %s', self.issue or 'clear', issue or 'recovered')
            self.issue = issue

    def trip(self, code):
        if self.block == RESTRICTED:
            return
        self.last_checked = int(time.time())
        if code == RESTRICTED and self.marker:
            try:
                self.marker.touch(mode=0o600, exist_ok=False)
            except FileExistsError:
                pass
            except OSError:
                log.error('DeepSeek restriction could not be persisted')
        if code == AUTH:
            self.login = 'expired'
        if code == MISSING:
            self.browser = 'tab_missing'
            self.login = 'unknown'
        if self.block != AUTH or code == RESTRICTED:
            self.block = code
        self.notice(self.block)

    def observe(self, state):
        if self.block == RESTRICTED:
            return
        self.last_checked = int(time.time())
        if state == 'restricted':
            self.trip(RESTRICTED)
        elif state == 'missing':
            self.trip(MISSING)
        elif state in ('absent', 'present'):
            self.browser = 'connected'
            if state == 'absent':
                self.trip(AUTH)
                self.seen_absent = True
                self.login = 'absent'
            elif self.block != AUTH or self.seen_absent:
                self.login = 'present'
                self.seen_absent = False
                self.block = None
                if self.issue != 'adapter_failed':
                    self.notice(None)
        else:
            self.browser = 'unavailable_or_busy'
            self.login = 'unknown'
            self.notice(self.block or 'browser_unavailable')

    def check(self):
        if self.block:
            raise web.HTTPForbidden(text=MESSAGES[self.block])

    def snapshot(self, service):
        return dict(service=service, browser=self.browser, login=self.login,
                    account='restricted' if self.block == RESTRICTED else 'unknown',
                    last_checked=self.last_checked, blocked=self.block, issue=self.issue)
