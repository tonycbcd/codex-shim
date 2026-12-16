"""One anonymous Gemini Web text turn. Run only in the isolated guest interpreter."""
import asyncio
import importlib.util
import os
import sys
import tempfile


def guest_prompt(question: str, context: str = "") -> str:
    return (
        "You are answering a single text question from a Codex programming session. "
        "Reply in the user's language. Unless explicitly named, tasks and progress refer "
        "to the user's Codex project, not Google Tasks, Gmail or other personal apps. "
        + ("You have only the provided excerpts and question, no direct file or terminal access. " if context else
           "You have only the text below, no session history, terminal, files or connected apps. ")
        + "Do not invoke extensions, suggest account settings, or claim to have checked live state. "
        "If asked for progress, use evidence in the question. If insufficient, say you cannot "
        "check it here and request a short redacted status excerpt or suggest using the "
        "[deepseek] API route in Codex for a tool-based check.\n\n"
        + context + "User question:\n" + question
    )


async def main():
    if os.geteuid() == 0 or importlib.util.find_spec('browser_cookie3'):
        raise RuntimeError('Unsafe guest environment')
    with tempfile.TemporaryDirectory() as home:
        os.environ.update(HOME=home, GEMINI_COOKIE_PATH=home)
        from gemini_webapi import GeminiClient

        client = GeminiClient()
        try:
            await client.init(timeout=40, auto_close=False, auto_refresh=False)
            question = sys.stdin.buffer.read().decode()
            prompt = question if sys.argv[1:] == ['--agent'] else guest_prompt(question)
            result = await client.generate_content(prompt, temporary=True)
            sys.stdout.buffer.write(result.text.encode())
        finally:
            await client.close()


if __name__ == '__main__':
    asyncio.run(main())
