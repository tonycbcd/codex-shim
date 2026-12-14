"""Optional dedicated Firefox. All operations are serialized by the provider lock."""
import asyncio
import os
from pathlib import Path
import socket
import time


def port_free(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(('127.0.0.1', port))
        except OSError:
            return False
        return True


class DedicatedFirefox:
    def __init__(self, home: Path, port: int):
        if not home.is_absolute() or home == Path('/') or not 1024 <= port <= 65535 or port == 9222:
            raise ValueError('Dedicated Firefox requires a private absolute home and non-default port')
        if home.resolve() != home or home in (Path.home(), Path('/config')):
            raise ValueError('Use a separate, canonical Firefox home')
        self.home = home
        self.port = port
        self.process = None
        self.next_start = self.next_restore = 0.0
        self.backoff = 5

    @property
    def running(self):
        return self.process is not None and self.process.returncode is None

    def connection(self):
        if not self.running:
            raise RuntimeError('Dedicated Firefox unavailable')
        return {'DS_FIREFOX_PORT': str(self.port), 'DS_EXPECTED_PROFILE': str(self.home / 'profile'),
                'DS_EXPECTED_PID': str(self.process.pid)}

    async def ensure(self):
        if self.running:
            return True
        now = time.monotonic()
        if now < self.next_start:
            return False
        self.next_start = now + self.backoff
        self.backoff = min(300, self.backoff * 2)
        if not port_free(self.port):
            return False
        # Never pass provider keys or the shim's home to the desktop process.
        env = {k: os.environ[k] for k in ('DISPLAY', 'XAUTHORITY', 'WAYLAND_DISPLAY',
               'XDG_RUNTIME_DIR', 'LANG') if k in os.environ}
        env.update(HOME=str(self.home), PATH='/usr/bin:/bin')
        identity = {}
        if os.geteuid() == 0:
            import pwd
            try:
                user = pwd.getpwnam(os.environ.get('DS_FIREFOX_USER', 'abc'))
            except KeyError:
                return False
            if not user.pw_uid:
                return False
            identity = dict(user=user.pw_uid, group=user.pw_gid, extra_groups=[])
        launcher = Path(__file__).resolve().parents[1] / 'scripts' / 'dedicated-firefox.sh'
        self.next_restore = 0.0
        self.process = await asyncio.create_subprocess_exec(
            '/bin/sh', str(launcher), str(self.port), env=env, cwd='/', **identity,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL, start_new_session=True)
        for _ in range(80):
            if not self.running:
                return False
            if not port_free(self.port):
                return True  # BiDi verifies profile AND PID before accessing any tab.
            await asyncio.sleep(.1)
        await self.close()
        return False

    async def wait_for_check(self, blocked):
        if not self.running:
            await asyncio.sleep(15)
            return
        try:
            await asyncio.wait_for(self.process.wait(), 15 if blocked else 300)
        except asyncio.TimeoutError:
            pass

    def can_restore(self):
        now = time.monotonic()
        if now < self.next_restore:
            return False
        self.next_restore = now + 300
        return True

    async def close(self):
        proc = self.process
        if self.running:
            try:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), 10)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
            except ProcessLookupError:
                await proc.wait()
        self.process = None
