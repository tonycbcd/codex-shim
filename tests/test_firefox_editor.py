"""Offline Firefox regression for Gemini's paragraph-based editor."""
from pathlib import Path

import pytest


def test_multiline_prompt():
    playwright = pytest.importorskip('playwright.sync_api')
    script = (Path(__file__).parents[1] / 'firefox-gemini/turn.js').read_text()
    with playwright.sync_playwright() as pw:
        if not Path(pw.firefox.executable_path).exists():
            pytest.skip('Playwright Firefox not installed')
        browser = pw.firefox.launch()
        page = browser.new_page()
        page.set_content('''
            <a aria-label="Google Account">Account</a>
            <button aria-label="Turn off temporary chat">temporary</button>
            <rich-textarea><div style="white-space: pre-wrap" contenteditable="true"><p><br></p></div></rich-textarea>
            <button aria-label="Send message" onclick="document.body.append(document.querySelector('template').content)">Send</button>
            <template><model-response><message-content><div class="markdown">ok</div></message-content>
            <button data-test-id="copy"></button></model-response></template>''')
        prompt = 'first\n\n例子:\n    return a + b'
        result = page.evaluate('async prompt => {const browser={runtime:{onMessage:{addListener(){}}}};'
                               + script + 'return turn({models:["auto"],prompt})}', prompt)
        assert result == {'model': 'auto', 'text': 'ok'}
        assert page.locator('rich-textarea p').all_text_contents() == prompt.splitlines()
        browser.close()
