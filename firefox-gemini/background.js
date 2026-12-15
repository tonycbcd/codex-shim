/* pair.js is provisioned locally, outside the repository. */
async function ask(job) {
  // Keep the chat visible without navigating or editing a personal tab.
  const deadline = Date.now() + 165000;
  const win = await browser.windows.create({url: 'https://gemini.google.com/app', type: 'popup', width: 1000, height: 800});
  const tab = win.tabs[0];
  const close = () => browser.tabs.remove(tab.id).catch(() => {});
  const timer = setTimeout(close, Math.max(0, deadline - Date.now()));
  try {
    for (let i = 0; i < 60; i++) {
      await new Promise(resolve => setTimeout(resolve, 500));
      const current = await browser.tabs.get(tab.id);
      if (current.status !== 'complete') continue;
      if (new URL(current.url).origin !== 'https://gemini.google.com') throw Error();
      await browser.tabs.executeScript(tab.id, {file: 'turn.js'});
      return await browser.tabs.sendMessage(tab.id, {...job, deadline});
    }
    throw Error();
  } finally {
    clearTimeout(timer);
    await close();
  }
}
let busy = false;
function connect() {
  const ws = new WebSocket(`ws://127.0.0.1:${pairPort}/local/gemini-firefox`);
  ws.onopen = () => ws.send(pairKey);
  ws.onclose = () => setTimeout(connect, 5000);
  ws.onmessage = async event => {
    const job = JSON.parse(event.data);
    if (busy) return ws.send(JSON.stringify({id: job.id, error: 'busy'}));
    busy = true;
    let result;
    try { result = await ask(job); }
    catch { result = {error: 'page'}; }
    finally { busy = false; }
    if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({...result, id: job.id}));
  };
}
connect();
