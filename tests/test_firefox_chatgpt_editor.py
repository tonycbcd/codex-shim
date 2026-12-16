"""Offline Firefox regression for the ChatGPT web turn script."""
from pathlib import Path

import pytest


SCRIPT = (Path(__file__).parents[1] / 'firefox-chatgpt/turn.js').read_text()
BROWSER_STUB = 'const browser={runtime:{onMessage:{addListener(){}}}};'


def _firefox_page():
    playwright = pytest.importorskip('playwright.sync_api')
    with playwright.sync_playwright() as pw:
        if not Path(pw.firefox.executable_path).exists():
            pytest.skip('Playwright Firefox not installed')
        browser = pw.firefox.launch()
        try:
            yield browser.new_page()
        finally:
            browser.close()


def _run_turn(page, prompt):
    return page.evaluate(
        'async prompt => {' + BROWSER_STUB + SCRIPT
        + 'return turn({prompt, deadline: Date.now() + 30000})}',
        prompt,
    )


def test_multiline_prompt_and_reply():
    for page in _firefox_page():
        page.set_content(
            '<button id="temp" aria-label="Temporary chat">Temporary chat</button>'
            '<div id="editor" contenteditable="true" role="textbox" aria-label="Ask ChatGPT" '
            'style="white-space: pre-wrap"><p data-empty-paragraph="true" data-placeholder="Ask ChatGPT"><br></p></div>'
            '<button id="send" aria-label="Send" disabled aria-disabled="true">Send</button>'
        )
        page.evaluate(
            """() => {
              const temp = document.getElementById('temp');
              const editor = document.getElementById('editor');
              const send = document.getElementById('send');
              temp.addEventListener('click', () => {
                temp.setAttribute('aria-label', 'Turn off temporary chat');
                temp.setAttribute('aria-pressed', 'true');
                editor.setAttribute('aria-label', 'Ask ChatGPT, Temporary chat');
              });
              const sync = () => {
                const text = editor.children.length
                  ? [...editor.children].map(child => child.textContent).join('\\n')
                  : editor.textContent;
                send.disabled = !text.trim();
                send.setAttribute('aria-disabled', text ? 'false' : 'true');
              };
              editor.addEventListener('input', sync);
              new MutationObserver(sync).observe(editor, {
                childList: true, subtree: true, characterData: true,
              });
              send.addEventListener('click', () => {
                window.sent = true;
                const turn = document.createElement('div');
                turn.setAttribute('data-talvt-turn-state', 'complete');
                turn.innerHTML =
                  '<div data-chatgpt-assistant-response><div data-final-response>' +
                  '<h4 data-conversation-role="assistant">ChatGPT said:</h4>' +
                  '<div data-response-body><p>Answer <span>text</span></p><button>Copy</button>' +
                  '<p>second line</p><svg><text>svg noise</text></svg></div></div></div>';
                document.body.appendChild(turn);
              });
            }"""
        )
        prompt = 'first\n\n例子:\n    return a + b'
        result = _run_turn(page, prompt)
        assert result == {'text': 'Answer text\nsecond line'}
        assert page.evaluate('window.sent') is True
        assert page.locator('[aria-label="Turn off temporary chat"]').count() == 1
        assert page.locator('#editor').get_attribute('aria-label') == 'Ask ChatGPT, Temporary chat'
        actual = page.evaluate(
            '() => [...document.querySelector("#editor").children].map(c => c.textContent).join("\\n")'
        )
        assert actual == prompt


def test_existing_draft_returns_draft_without_temporary_click():
    for page in _firefox_page():
        page.set_content(
            '<button id="temp" aria-label="Temporary chat">Temporary chat</button>'
            '<div id="editor" contenteditable="true" role="textbox" aria-label="Ask ChatGPT">'
            '<p>existing draft</p></div>'
            '<button id="send" aria-label="Send">Send</button>'
        )
        page.evaluate(
            """() => {
              document.getElementById('temp').addEventListener('click', () => {
                window.tempClicked = true;
              });
            }"""
        )
        assert _run_turn(page, 'new prompt') == {'error': 'draft'}
        assert page.evaluate('Boolean(window.tempClicked)') is False


def test_existing_conversation_is_cleared_with_new_chat():
    for page in _firefox_page():
        page.set_content(
            '<button aria-label="New chat">New chat</button>'
            '<button id="temp" aria-label="Temporary chat">Temporary chat</button>'
            '<div id="editor" contenteditable="true" role="textbox" aria-label="Ask ChatGPT"><p><br></p></div>'
            '<button id="send" aria-label="Send" disabled aria-disabled="true">Send</button>'
            '<div id="old" data-final-response><div data-response-body><p>old answer</p></div></div>'
        )
        page.evaluate(
            """() => {
              const temp = document.getElementById('temp');
              const editor = document.getElementById('editor');
              const send = document.getElementById('send');
              document.querySelector('[aria-label="New chat"]').addEventListener('click', () => {
                document.getElementById('old').remove();
              });
              temp.addEventListener('click', () => {
                temp.setAttribute('aria-label', 'Turn off temporary chat');
                editor.setAttribute('aria-label', 'Ask ChatGPT, Temporary chat');
              });
              const sync = () => {
                const text = editor.children.length
                  ? [...editor.children].map(child => child.textContent).join('\\n')
                  : editor.textContent;
                send.disabled = !text.trim();
                send.setAttribute('aria-disabled', text ? 'false' : 'true');
              };
              editor.addEventListener('input', sync);
              new MutationObserver(sync).observe(editor, {
                childList: true, subtree: true, characterData: true,
              });
              send.addEventListener('click', () => {
                const turn = document.createElement('div');
                turn.setAttribute('data-talvt-turn-state', 'complete');
                turn.innerHTML =
                  '<div data-final-response><div data-response-body><p>fresh answer</p></div></div>';
                document.body.appendChild(turn);
              });
            }"""
        )
        assert _run_turn(page, 'hello') == {'text': 'fresh answer'}
        assert page.locator('#old').count() == 0
