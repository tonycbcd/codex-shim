/* pair.js is provisioned locally, outside the repository. */
async function ask(job) {
  const tab = await browser.tabs.create({url: 'https://gemini.google.com/app', active: false});
  try {
    for (let i = 0; i < 60; i++) {
      await new Promise(resolve => setTimeout(resolve, 500));
      const current = await browser.tabs.get(tab.id);
      if (current.status !== 'complete') continue;
      if (new URL(current.url).origin !== 'https://gemini.google.com') throw Error();
      await browser.tabs.executeScript(tab.id, {file: 'turn.js'});
      return await browser.tabs.sendMessage(tab.id, job);
    }
    throw Error();
  } finally {
    await browser.tabs.remove(tab.id).catch(() => {});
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
