"""One anonymous Gemini Web text turn. Run only in the isolated guest interpreter."""
import asyncio
import importlib.util
import os
import sys
import tempfile


async def main():
    if os.geteuid() == 0 or importlib.util.find_spec('browser_cookie3'):
        raise RuntimeError('Unsafe guest environment')
    with tempfile.TemporaryDirectory() as home:
        os.environ.update(HOME=home, GEMINI_COOKIE_PATH=home)
        from gemini_webapi import GeminiClient

        client = GeminiClient()
        try:
            await client.init(timeout=40, auto_close=False, auto_refresh=False)
            result = await client.generate_content(sys.stdin.buffer.read().decode(), temporary=True)
            sys.stdout.buffer.write(result.text.encode())
        finally:
            await client.close()


if __name__ == '__main__':
    asyncio.run(main())
