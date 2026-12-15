"""One paired local Firefox extension, one isolated chat per turn."""
import asyncio
import secrets
import logging

from .hostguard import DEFAULT_ALLOWED_HOSTS, host_guard_middleware
from aiohttp import web, WSMsgType


ROUTES = {'gemini-web': ['pro', 'thinking', 'auto'], 'gemini-web-pro': ['pro'],
          'gemini-web-flash': ['flash'], 'gemini-web-auto': ['auto']}


def is_web(platform):
    return platform == 'gemini-web' or (platform or '').startswith('gemini-web-')


class BridgeError(RuntimeError):
    pass


class Bridge:
    def __init__(self, key):
        if not key.isascii() or len(key) < 32:
            raise ValueError('Invalid Firefox pairing key')
        self.key = key
        self.socket = self.pending = None
        self.slots = asyncio.Semaphore(1)

    def mount(self, app, port=None):
        path = '/local/gemini-firefox'
        if not port:
            app.router.add_get(path, self.connect)
            return

        async def listener(_):
            local = web.Application(middlewares=[host_guard_middleware(DEFAULT_ALLOWED_HOSTS)])
            local.router.add_get(path, self.connect)
            runner = web.AppRunner(local, shutdown_timeout=2)
            await runner.setup()
            try:
                try:
                    await web.TCPSite(runner, '127.0.0.1', int(port)).start()
                except (OSError, ValueError, OverflowError):
                    # A failed Firefox pairing must not take down other providers.
                    logging.exception('Gemini Firefox listener unavailable')
                yield
            finally:
                if self.socket is not None:
                    await self.socket.close()
                await runner.cleanup()

        app.cleanup_ctx.append(listener)

    async def connect(self, request):
        if request.remote != '127.0.0.1' or not request.headers.get('Origin', '').startswith('moz-extension://'):
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=512000)
        await ws.prepare(request)
        try:
            key = await ws.receive_str(timeout=5)
            if self.socket or not key.isascii() or not secrets.compare_digest(key, self.key):
                return ws
            self.socket = ws
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    break
                data = msg.json()
                if self.pending and data.get('id') == self.pending[0] and not self.pending[1].done():
                    self.pending[1].set_result(data)
        except (TimeoutError, ValueError, TypeError, AttributeError):
            pass
        finally:
            if self.socket is ws:
                self.socket = None
                if self.pending and not self.pending[1].done():
                    self.pending[1].set_result({})
            await ws.close()
        return ws

    async def answer(self, platform, prompt):
        if self.socket is None:
            raise BridgeError('Firefox Gemini 扩展未连接')
        job = secrets.token_hex(16)
        future = asyncio.get_running_loop().create_future()
        self.pending = job, future
        try:
            await self.socket.send_json(dict(id=job, models=ROUTES[platform], prompt=prompt))
            result = await future
        finally:
            self.pending = None
        if result.get('error') == 'input':
            raise BridgeError('Gemini 输入内容或临时聊天状态发生变化，未发送')
        if result.get('error') == 'send':
            raise BridgeError('Gemini 网页发送按钮未就绪，未发送')
        if result.get('error') in ('timeout', 'reply'):
            raise BridgeError('Gemini 网页未确认完整回复，请勿重复提交')
        if result.get('error') == 'draft':
            raise BridgeError('Gemini 输入框已有草稿，未发送。请先保存并移走草稿')
        if result.get('error') in ('no_picker', 'model_unavailable'):
            raise BridgeError('当前 Gemini 网页没有可选的指定模型，未发送，也未切换账号或模型')
        if result.get('error') == 'quota':
            raise BridgeError('Gemini 网页额度已用尽，请在网页查看恢复时间')
        if result.get('model') not in ROUTES[platform]:
            raise BridgeError('Firefox 未能确认所需 Gemini 模型，请检查登录、模型菜单及连接')
        text = result.get('text')
        if not isinstance(text, str) or not text.strip():
            raise BridgeError('Gemini 网页未返回完整文本')
        logging.getLogger(__name__).info('Gemini Firefox turn=%s route=%s selected=%s',
                                         job[:12], platform, result['model'])
        return text
