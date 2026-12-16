"""One paired local Firefox extension, one isolated ChatGPT web chat per turn."""
import asyncio
import logging
import secrets

from aiohttp import WSMsgType, web

from .hostguard import DEFAULT_ALLOWED_HOSTS, host_guard_middleware


ROUTES = {'chatgpt-web': []}


def is_web(platform):
    return platform == 'chatgpt-web' or (platform or '').startswith('chatgpt-web-')


class BridgeError(RuntimeError):
    pass


class Bridge:
    def __init__(self, key):
        if not key.isascii() or len(key) < 32:
            raise ValueError('Invalid ChatGPT Firefox pairing key')
        self.key = key
        self.socket = self.pending = None
        self.slots = asyncio.Semaphore(1)

    def mount(self, app, port=None):
        path = '/local/chatgpt-firefox'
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
                    logging.exception('ChatGPT Firefox listener unavailable')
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
            raise BridgeError('Firefox ChatGPT 扩展未连接')
        job = secrets.token_hex(16)
        future = asyncio.get_running_loop().create_future()
        self.pending = job, future
        try:
            await self.socket.send_json(dict(id=job, prompt=prompt))
            result = await future
        finally:
            self.pending = None
        if not isinstance(result, dict):
            result = {}
        errors = {
            'busy': 'ChatGPT Web 请求繁忙，请稍后重试',
            'draft': 'ChatGPT Web 输入框已有草稿或会话未清空，未发送。请先处理窗口中的内容',
            'input': 'ChatGPT Web 输入内容或临时聊天状态发生变化，未发送',
            'send': 'ChatGPT Web 发送按钮未就绪，未发送',
            'temp': 'ChatGPT Web 未能确认临时聊天模式，未发送',
            'challenge': 'ChatGPT Web 出现人机验证，请在 Firefox 中完成验证后重试',
            'login': 'ChatGPT Web 登录已失效，请在 Firefox 中重新登录 chatgpt.com',
            'quota': 'ChatGPT Web 额度已用尽或触发限流，请在网页查看恢复时间',
            'timeout': 'ChatGPT Web 请求超时，请勿重复提交',
            'reply': 'ChatGPT Web 未确认完整回复，请勿重复提交',
            'page': 'ChatGPT Web 页面不可用，未发送或未完成',
        }
        error = result.get('error')
        if error:
            raise BridgeError(errors.get(error, 'ChatGPT Web 页面返回未知错误，未回退到其他模型'))
        text = result.get('text')
        if not isinstance(text, str) or not text.strip():
            raise BridgeError('ChatGPT Web 未返回完整文本')
        logging.getLogger(__name__).info('ChatGPT Firefox turn=%s route=%s', job[:12], platform)
        return text
