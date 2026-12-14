"""Linux process observations only. No browser control or access to page data."""
import logging
import os
from pathlib import Path
import re
import time

log = logging.getLogger(__name__)


def configure_heartbeat_log():
    if not log.hasHandlers():
        log.addHandler(logging.StreamHandler())
    log.setLevel(logging.INFO)


class FirefoxHeartbeat:
    def __init__(self, home: Path, *, proc=Path('/proc')):
        if not home.is_absolute() or home == Path('/') or home.resolve() != home:
            raise ValueError('Use a canonical absolute Firefox home')
        self.profile = home / 'profile'
        self.proc = proc
        self.uptime = None
        self.state = 'unknown'
        self.checked = self.rss_kib = self.resource_checked = self.pid = None
        self.next_log = self.next_resource = 0

    def _inspect(self):
        # Firefox's Linux lock points to host:+PID. Never follow its target.
        match = re.search(r':\+?(\d+)$', os.readlink(self.profile / 'lock'))
        if not match or self.profile.is_symlink():
            return 'unknown', None
        pid = int(match[1])
        process = self.proc / str(pid)
        if (process.stat().st_uid != self.profile.stat().st_uid or
                (process / 'comm').read_text().strip() not in ('firefox', 'firefox-bin')):
            return 'offline', None
        args = (process / 'cmdline').read_bytes().split(b'\0')
        if not any(a in (b'-profile', b'--profile') and b == os.fsencode(self.profile)
                   for a, b in zip(args, args[1:])):
            return 'offline', None
        if any(a.lstrip(b'-').split(b'=')[0] in (b'remote-debugging-port', b'marionette') for a in args):
            return 'unexpected_control_flags', None
        return 'running', pid

    def check(self):
        now = time.monotonic()
        try:
            state, pid = self._inspect()
        except FileNotFoundError:
            state, pid = 'offline', None
        except (OSError, ValueError):
            state, pid = 'unknown', None
        if pid != self.pid:
            self.rss_kib = self.resource_checked = None
            self.next_resource = 0
        self.checked = int(time.time())
        self.uptime = None
        if pid:
            try:
                fields = (self.proc / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
                started = int(fields[19]) / os.sysconf('SC_CLK_TCK')
                self.uptime = max(0, int(float((self.proc / 'uptime').read_text().split()[0]) - started))
            except (OSError, ValueError, IndexError, OverflowError):
                pass
        if pid and now >= self.next_resource:
            try:
                status = (self.proc / str(pid) / 'status').read_text()
                rss = re.search(r'^VmRSS:\s+(\d+) kB$', status, re.M)
                self.rss_kib = int(rss[1]) if rss else None
            except (OSError, ValueError):
                self.rss_kib = None
            self.resource_checked = self.checked
            self.next_resource = now + 60
        if state != self.state or now >= self.next_log:
            level = logging.INFO if state == 'running' else logging.WARNING
            log.log(level, 'Firefox heartbeat: state=%s uptime_s=%s main_rss_kib=%s',
                    state, self.uptime, self.rss_kib)
            self.next_log = now + 300
        self.state, self.pid = state, pid

    def snapshot(self):
        return dict(browser_mode='manual', browser=self.state, login='unknown',
                    last_checked=self.checked, uptime_s=self.uptime, main_rss_kib=self.rss_kib,
                    resource_checked=self.resource_checked, transport='unavailable')
