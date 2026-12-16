/* pair.js is provisioned locally, outside the repository. */
async function ask(job, deadline) {
  const win = await browser.windows.create({url: 'https://chatgpt.com/', type: 'popup', width: 1000, height: 800});
  const tab = win.tabs && win.tabs[0];
  if (!tab) throw Error('ChatGPT popup tab unavailable');
  const close = () => browser.windows.remove(win.id)
    .catch(() => browser.tabs.remove(tab.id).catch(() => {}));
  const timer = setTimeout(close, Math.max(0, deadline - Date.now()));
  const timeout = () => {
    const error = Error('ChatGPT page timed out');
    error.timeout = true;
    return error;
  };
  try {
    while (Date.now() < deadline) {
      await new Promise(resolve => setTimeout(resolve, 500));
      const current = await browser.tabs.get(tab.id);
      if (current.status !== 'complete') continue;
      if (new URL(current.url).origin !== 'https://chatgpt.com') throw Error();
      await browser.tabs.executeScript(tab.id, {file: 'turn.js'});
      return await browser.tabs.sendMessage(tab.id, {...job, deadline});
    }
    throw timeout();
  } finally {
    clearTimeout(timer);
    await close();
  }
}
let busy = false;
function connect() {
  const ws = new WebSocket(`ws://127.0.0.1:${pairPort}/local/chatgpt-firefox`);
  ws.onopen = () => ws.send(pairKey);
  ws.onclose = () => setTimeout(connect, 5000);
  ws.onmessage = async event => {
    const job = JSON.parse(event.data);
    if (busy) return ws.send(JSON.stringify({id: job.id, error: 'busy'}));
    busy = true;
    const deadline = Date.now() + 165000;
    let result;
    try { result = await ask(job, deadline); }
    catch (err) { result = {error: (err && err.timeout) || Date.now() >= deadline ? 'timeout' : 'page'}; }
    finally { busy = false; }
    if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({...result, id: job.id}));
  };
}
connect();
