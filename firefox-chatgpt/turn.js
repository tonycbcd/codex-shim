const visible = selector => [...document.querySelectorAll(selector)].filter(el => el.getClientRects().length);

function wait(read, ms = 10000) {
  return new Promise((resolve, reject) => {
    const observer = new MutationObserver(check);
    const interval = setInterval(check, 100);
    const timer = setTimeout(() => finish(reject, Error('ChatGPT UI unavailable')), ms);
    let settled = false;
    function finish(done, value) {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      clearInterval(interval);
      observer.disconnect();
      done(value);
    }
    function check() {
      if (settled) return;
      try {
        const value = read();
        if (value) finish(resolve, value);
      } catch (err) {
        finish(reject, err);
      }
    }
    observer.observe(document.documentElement, {childList: true, subtree: true, attributes: true, characterData: true});
    check();
  });
}

const editor = () => visible('div[contenteditable="true"][role="textbox"][aria-label^="Ask ChatGPT"]')[0];
const editorText = el => el.children.length
  ? Array.from(el.children, child => child.textContent || '').join('\n')
  : el.textContent || '';
const hasDraft = el => editorText(el).replace(/\u200b/g, '').length > 0;
const responseRoots = () => visible('[data-final-response],[data-chatgpt-assistant-response]');
const bodyText = () => (document.body && document.body.innerText) || '';

function blocked() {
  if (/Just a moment|Attention Required|Cloudflare/i.test(document.title || '')) return {error: 'challenge'};
  if (/Verify you are human|Confirm you are human|checking your browser/i.test(bodyText())) return {error: 'challenge'};
  if (location.hostname === 'auth.openai.com' || location.hostname === 'auth0.openai.com'
      || /\/auth\/(login|log-in)/i.test(location.pathname)) return {error: 'login'};
  if (!editor() && visible('a[href*="/auth/login"],button[data-testid="login-button"]').length) return {error: 'login'};
  return null;
}

function temporaryActive() {
  if (new URLSearchParams(location.search).get('temporary-chat') === 'true') return true;
  if (visible('button[aria-label="Turn off temporary chat"]').length) return true;
  const current = editor();
  return !!(current && /Temporary chat/i.test(current.getAttribute('aria-label') || ''));
}

function extractText(root) {
  let out = '';
  const block = /^(P|DIV|LI|BLOCKQUOTE|PRE|H[1-6]|TR|SECTION|ARTICLE)$/;
  const skip = el => {
    if (el.matches('button,svg,style,script,h4[data-conversation-role],[hidden],.sr-only,[aria-hidden="true"]')) return true;
    const style = window.getComputedStyle ? window.getComputedStyle(el) : null;
    return !!(style && (style.display === 'none' || style.visibility === 'hidden'));
  };
  const newline = () => { if (out && !out.endsWith('\n')) out += '\n'; };
  function walk(node) {
    if (node.nodeType === 3) {
      out += node.nodeValue || '';
      return;
    }
    if (node.nodeType !== 1) return;
    if (node.tagName === 'BR') {
      out += '\n';
      return;
    }
    if (skip(node)) return;
    const isBlock = block.test(node.tagName);
    if (isBlock) newline();
    for (const child of node.childNodes) walk(child);
    if (isBlock) newline();
  }
  walk(root);
  return out.replace(/\n{3,}/g, '\n\n').trim();
}

async function turn({prompt, deadline}) {
  const limit = Number(deadline) || (Date.now() + 165000);
  let ready;
  try {
    ready = await wait(() => blocked() || editor(), 30000);
  } catch {
    return {error: 'page'};
  }
  if (ready && ready.error) return ready;

  if (responseRoots().length) {
    const fresh = visible('button[aria-label="New chat"],a[aria-label="New chat"]')[0];
    if (!fresh) return {error: 'draft'};
    fresh.click();
    try {
      await wait(() => !responseRoots().length && editor() && !hasDraft(editor()), 10000);
    } catch {
      return {error: 'draft'};
    }
  }

  let input = editor();
  if (!input || hasDraft(input)) return {error: 'draft'};

  if (!temporaryActive()) {
    const toggle = visible('button[aria-label="Temporary chat"]')[0];
    if (!toggle) return {error: 'temp'};
    toggle.click();
    try {
      await wait(() => temporaryActive() && editor(), 10000);
    } catch {
      return {error: 'temp'};
    }
  }
  if (!temporaryActive()) return {error: 'temp'};

  input = editor();
  if (!input || hasDraft(input)) return {error: 'draft'};
  const expected = String(prompt).replace(/\r\n?/g, '\n');
  input.focus();
  const selection = window.getSelection();
  const range = document.createRange();
  range.selectNodeContents(input);
  selection.removeAllRanges();
  selection.addRange(range);
  document.execCommand('delete');
  for (const [i, line] of expected.split('\n').entries()) {
    if (i && !document.execCommand('insertParagraph')) return {error: 'input'};
    if (line && !document.execCommand('insertText', false, line)) return {error: 'input'};
  }
  const actual = input.children.length
    ? Array.from(input.children, child => child.textContent || '').join('\n')
    : input.textContent || '';
  if (editor() !== input || actual !== expected) return {error: 'input'};
  if (!temporaryActive()) return {error: 'temp'};

  const send = await wait(
    () => visible('button[aria-label="Send"]').find(el => !el.disabled && el.getAttribute('aria-disabled') !== 'true'),
    10000,
  ).catch(() => null);
  if (!send) return {error: 'send'};
  if (Date.now() >= limit) return {error: 'timeout'};
  const current = editor();
  const currentText = current && current.children.length
    ? Array.from(current.children, child => child.textContent || '').join('\n')
    : (current ? current.textContent || '' : '');
  if (current !== input || currentText !== expected) return {error: 'input'};
  if (!temporaryActive()) return {error: 'temp'};
  send.click();

  let sawStop = false;
  let lastText = '';
  let changedAt = Date.now();
  const waitMs = Math.min(105000, limit - Date.now());
  if (waitMs <= 0) return {error: 'reply'};
  const result = await wait(() => {
    const alerts = visible('[role="alert"]').map(el => el.innerText || '').join(' ');
    if (/usage limit|you've reached|reached.{0,20}limit|too many requests|rate limit|quota|额度|上限|限流|配额/i.test(alerts)) {
      return {error: 'quota'};
    }
    if (alerts.trim() && /something went wrong|error|failed|unable|try again|无法|失败|错误/i.test(alerts)) {
      return {error: 'reply'};
    }
    const stopping = visible('button[aria-label="Stop"],button[data-testid="stop-button"]').length > 0;
    if (stopping) sawStop = true;
    const bodies = visible('[data-response-body]');
    const root = bodies[bodies.length - 1] || responseRoots().pop();
    const text = root ? extractText(root) : '';
    if (!text) return null;
    if (text !== lastText) {
      lastText = text;
      changedAt = Date.now();
    }
    const complete = visible('[data-talvt-turn-state="complete"]').length > 0;
    const stable = Date.now() - changedAt >= 1500;
    if (complete || (sawStop && !stopping) || (stable && !stopping)) return {text};
    return null;
  }, waitMs).catch(() => null);
  if (!result) return {error: 'reply'};
  if (result.error) return result;
  return result.text ? {text: result.text} : {error: 'reply'};
}
browser.runtime.onMessage.addListener(turn);
