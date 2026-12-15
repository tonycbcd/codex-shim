const visible = selector => [...document.querySelectorAll(selector)].filter(el => el.getClientRects().length);
const label = el => `${el.innerText} ${el.getAttribute('aria-label') || ''}`.trim();
const matches = {
  pro: /\bpro\b|专业版/i, thinking: /\bthinking\b|思考/i,
  flash: /\bflash\b|\bfast\b|快速/i, auto: /\bauto\b|自动/i
};
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
async function wait(read, ms = 10000) {
  const end = Date.now() + ms;
  do {
    const value = read();
    if (value) return value;
    await delay(300);
  } while (Date.now() < end);
  throw Error('Gemini UI unavailable');
}
async function turn({models, prompt}) {
  const editor = () => visible('rich-textarea [contenteditable=true]:not(.ql-clipboard)')[0];
  const picker = () => visible('button[data-test-id*="model-switch"],button.input-area-switch,model-switcher button,button[aria-haspopup="menu"]').find(el => /model|模型/i.test(label(el)) || Object.values(matches).some(re => re.test(label(el))));
  await wait(() => editor() && visible('a[href*="accounts.google.com/SignOutOptions"],a[aria-label*="Google Account"],a[aria-label*="Google 帐号"],a[aria-label*="Google 账号"]').length);
  if (visible('model-response,user-query').length) throw Error();
  const temporary = visible('button[aria-label*="Temporary chat" i],button[aria-label*="临时聊天"],button[aria-label*="临时对话"]')[0];
  if (!temporary) throw Error();
  const active = () => visible('button[aria-label="Turn off temporary chat" i]')[0];
  if (!active() && temporary.getAttribute('aria-pressed') !== 'true') temporary.click();
  await wait(() => active() || visible('[aria-pressed="true"],h1,h2,[role="status"],.temporary-chat-banner').some(el => /temporary chat|临时聊天|临时对话/i.test(label(el))));
  if (!await wait(picker).catch(() => null)) return {error: 'no_picker'};
  picker().click();
  const menu = () => visible('[role=menuitem],[role=menuitemradio],[role=option],button[data-test-id*="mode-option"]');
  const options = await wait(() => menu().length && menu());
  const choices = options.filter(el => !el.disabled && el.getAttribute('aria-disabled') !== 'true' && !/upgrade|升级/i.test(label(el)));
  const choice = mode => choices.find(el => matches[mode].test(el.innerText.trim().split('\n')[0]));
  const model = models.find(choice);
  if (!model) return {error: 'model_unavailable'};
  choice(model).click();
  await wait(() => picker() && matches[model].test(label(picker())));
  if (!editor() || editor().innerText.trim() || visible('model-response,user-query').length) return {error:'draft'};
  editor().focus();
  document.execCommand('insertText', false, prompt);
  if (editor().innerText.trim() !== prompt.trim()) throw Error();
  (await wait(() => visible('button.send-button,button[aria-label="Send message"],button[aria-label="发送消息"]').find(el => !el.disabled && el.getAttribute('aria-disabled') !== 'true'))).click();
  return wait(() => {
    const alerts = visible('[role=alert],mat-snack-bar-container,.limit-banner').map(label).join(' ');
    if (/usage limit|reached.{0,20}limit|额度用尽|达到.{0,8}上限/i.test(alerts)) return {error:'quota'};
    const reply = visible('model-response')[0];
    if (!reply || !reply.querySelector('button[data-test-id*="copy"],copy-button,button[aria-label="Copy response"],button[aria-label="复制回答"]') || visible('button.stop,button[aria-label*="Stop response"],button[aria-label*="停止回答"]').length) return;
    if (!picker() || !matches[model].test(label(picker()))) throw Error();
    const text = [...reply.querySelectorAll('message-content .markdown')].map(el => el.innerText).join('\n');
    if (text.trim()) return {model, text};
  }, 105000);
}
browser.runtime.onMessage.addListener(turn);
