const visible = selector => [...document.querySelectorAll(selector)].filter(el => el.getClientRects().length);
const label = el => `${el.innerText} ${el.getAttribute('aria-label') || ''}`.trim();
const matches = {
  pro: /\bpro\b|专业版/i, thinking: /\bthinking\b|思考/i,
  flash: /\bflash\b|\bfast\b|快速/i, auto: /\bauto\b|自动/i
};
function wait(read, ms = 10000) {
  return new Promise((resolve, reject) => {
    const observer = new MutationObserver(check);
    const timer = setTimeout(() => finish(reject, Error('Gemini UI unavailable')), ms);
    function finish(done, value) {
      clearTimeout(timer);
      observer.disconnect();
      done(value);
    }
    function check() {
      try {
        const value = read();
        if (value) finish(resolve, value);
      } catch (err) { finish(reject, err); }
    }
    observer.observe(document.body, {childList:true, subtree:true, attributes:true, characterData:true});
    check();
  });
}
async function turn({models, prompt, deadline}) {
  const editor = () => visible('rich-textarea [contenteditable=true]:not(.ql-clipboard)')[0];
  const picker = () => visible('button[data-test-id*="model-switch"],button.input-area-switch,model-switcher button,button[aria-haspopup="menu"]').find(el => /model|模型/i.test(label(el)) || Object.values(matches).some(re => re.test(label(el))));
  await wait(() => editor() && visible('a[href*="accounts.google.com/SignOutOptions"],a[aria-label*="Google Account"],a[aria-label*="Google 帐号"],a[aria-label*="Google 账号"]').length);
  if (visible('model-response,user-query').length) throw Error();
  if (editor().innerText.trim()) return {error:'draft'};
  const temporary = visible('button[aria-label*="Temporary chat" i],button[aria-label*="临时聊天"],button[aria-label*="临时对话"]')[0];
  if (!temporary) throw Error();
  const active = () => visible('button[aria-label="Turn off temporary chat" i]')[0];
  if (!active() && temporary.getAttribute('aria-pressed') !== 'true') temporary.click();
  const temporaryOn = () => active() || visible('[aria-pressed="true"],h1,h2,[role="status"],.temporary-chat-banner').some(el => /temporary chat|临时聊天|临时对话/i.test(label(el)));
  await wait(() => temporaryOn() && editor());
  const useDefault = !picker();
  let model = 'auto';
  if (useDefault) {
    if (!models.includes('auto')) return {error:'no_picker'};
  } else {
    picker().click();
    const menu = () => visible('[role=menuitem],[role=menuitemradio],[role=option],button[data-test-id*="mode-option"]');
    const options = await wait(() => menu().length && menu());
    const choices = options.filter(el => !el.disabled && el.getAttribute('aria-disabled') !== 'true' && !/upgrade|升级/i.test(label(el)));
    const choice = mode => choices.find(el => matches[mode].test(el.innerText.trim().split('\n')[0]));
    model = models.find(choice);
    if (!model) return {error: 'model_unavailable'};
    choice(model).click();
    await wait(() => picker() && matches[model].test(label(picker())));
  }
  if (!editor() || editor().innerText.trim() || visible('model-response,user-query').length) return {error:'draft'};
  const input = editor();
  input.focus();
  // Firefox drops newlines on bulk insert into Quill. Keep one paragraph per line.
  const expected = prompt.replace(/\r\n?/g, '\n');
  for (const [i, line] of expected.split('\n').entries()) {
    if (i && !document.execCommand('insertParagraph')) return {error:'input'};
    if (line && !document.execCommand('insertText', false, line)) return {error:'input'};
  }
  const send = await wait(() => visible('button.send-button,button[aria-label="Send message" i],button[aria-label="发送消息"],button[aria-label="Send" i],button[aria-label="发送"]').find(el => !el.disabled && el.getAttribute('aria-disabled') !== 'true')).catch(() => null);
  if (!send) return {error:'send'};
  if (Date.now() >= deadline) return {error:'timeout'};
  const actual = input.children.length ? Array.from(input.children, el => el.textContent).join('\n') : input.textContent;
  if (input !== editor() || actual !== expected || !temporaryOn() || visible('model-response,user-query').length) return {error:'input'};
  if (!useDefault && (!picker() || !matches[model].test(label(picker())))) return {error:'model_unavailable'};
  send.click();
  return wait(() => {
    const alerts = visible('[role=alert],mat-snack-bar-container,.limit-banner').map(label).join(' ');
    if (/usage limit|reached.{0,20}limit|额度用尽|达到.{0,8}上限/i.test(alerts)) return {error:'quota'};
    const reply = visible('model-response')[0];
    if (!reply || !reply.querySelector('button[data-test-id*="copy"],copy-button,button[aria-label="Copy response"],button[aria-label="复制回答"]') || visible('button.stop,button[aria-label*="Stop response"],button[aria-label*="停止回答"]').length) return;
    if (!useDefault && (!picker() || !matches[model].test(label(picker())))) throw Error();
    const text = [...reply.querySelectorAll('message-content .markdown')].map(el => el.innerText).join('\n');
    if (text.trim()) return {model, text};
  }, 105000).catch(() => ({error:'reply'}));
}
browser.runtime.onMessage.addListener(turn);
