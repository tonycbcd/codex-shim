"""Responses transport boundary. Never derive an endpoint or credentials from a request."""
import asyncio
from dataclasses import dataclass, field
from typing import Callable
from pathlib import Path
import os
import stat

from aiohttp import ClientError, ClientSession, ClientTimeout, web
from yarl import URL


def read_key(path: Path):
    try:
        with open(path, opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as f:
            meta = os.fstat(f.fileno())
            if (not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.geteuid()
                    or meta.st_mode & 0o077 or meta.st_size > 4096):
                return None
            key = f.read().strip()
            return key if key.isascii() and key.isprintable() else None
    except (OSError, UnicodeError):
        return None


@dataclass(frozen=True)
class LocalResponses:
    origin: str
    credential: Callable[[], str | None] = field(repr=False)

    endpoint = "v1/responses"

    def __post_init__(self):
        url = URL(self.origin)
        if (url.scheme != 'http' or url.host != '127.0.0.1' or url.user is not None
                or url.path != '/' or url.query_string or url.fragment):
            raise ValueError('Expected a loopback adapter origin')

    @classmethod
    def configured(cls, port, data_dir: Path):
        if port is None:
            return None
        if not port.isdecimal() or not 1024 <= int(port) <= 65535:
            raise ValueError('Invalid local Responses port')
        path = data_dir / '.responses-key'

        return cls(f'http://127.0.0.1:{int(port)}', lambda: read_key(path))

    def headers(self):
        key = self.credential()
        if not key:
            raise web.HTTPServiceUnavailable(text='DeepSeek Responses credential unavailable')
        return {'Authorization': f'Bearer {key}'}

    async def ready(self):
        try:
            async with ClientSession(timeout=ClientTimeout(total=2)) as session:
                async with session.get(URL(self.origin) / 'ready', headers=self.headers(),
                                       allow_redirects=False) as response:
                    if response.status != 200:
                        return False
                    result = await response.json()
                    return isinstance(result, dict) and result.get('ready') is True
        except (ClientError, OSError, asyncio.TimeoutError, ValueError, web.HTTPException):
            return False

    async def send(self, session, body):
        headers = self.headers()
        try:
            response = await asyncio.wait_for(session.post(
                URL(self.origin) / self.endpoint, json=body, headers=headers,
                allow_redirects=False), timeout=155)
        except asyncio.TimeoutError:
            raise web.HTTPGatewayTimeout(text='DeepSeek response header timeout') from None
        except Exception:
            raise web.HTTPBadGateway(text='DeepSeek Responses connection failed') from None
        if 300 <= response.status < 400:
            response.close()
            raise web.HTTPBadGateway(text='DeepSeek Responses redirect rejected')
        return response


class OfficialResponses(LocalResponses):
    endpoint = 'responses'

    def __init__(self, path: Path):
        super().__init__('https://api.deepseek.com', lambda: read_key(path))

    def __post_init__(self):
        if self.origin != 'https://api.deepseek.com':
            raise ValueError('Invalid DeepSeek API origin')

    async def ready(self, model='deepseek-flash'):
        try:
            async with ClientSession(timeout=ClientTimeout(total=6)) as session:
                async with session.get(self.origin + '/models', headers=self.headers(),
                                       allow_redirects=False) as response:
                    if response.status != 200:
                        return False
                    result = await response.json()
                    return any(item.get('id') == model for item in result['data'])
        except (ClientError, OSError, asyncio.TimeoutError, ValueError, web.HTTPException,
                KeyError, TypeError, AttributeError):
            return False
