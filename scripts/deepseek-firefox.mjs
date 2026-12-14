import { SseParser } from '../vendor/deepseek-web-api/dist/deepseek/sse.js';
import { PREPARE_SCRIPT } from '../vendor/deepseek-web-api/dist/deepseek/pow.js';
import { CLIENT_HEADERS, COMPLETION_PATH } from '../vendor/deepseek-web-api/dist/config/constants.js';

const origin = 'https://chat.deepseek.com';
const restricted = 'DEEPSEEK_WEB_ACCOUNT_RESTRICTED';
// Only inspect upstream error fields, never model output or user messages.
function restriction(data) {
    const text = [data?.msg, data?.message, data?.data?.biz_msg, data?.error?.message,
        typeof data?.error === 'string' ? data.error : ''].filter(v => typeof v === 'string').join(' ');
    return /(?:your )?account (?:has been|is) suspended|账号(?:已被|已|被)?(?:暂停使用|封禁|停用)/i.test(text);
}
const expired = 'DEEPSEEK_WEB_AUTH_EXPIRED';

// Observe the site's own activity even while the adapter is stopped. Only
// allowlisted event labels and HTTP statuses survive, in this document's timeline.
export function observeLogin(readOnly = false) {
    const prefix = 'codex-shim:auth:';
    const marks = () => performance.getEntriesByType('mark').filter(e => e.name.startsWith(prefix));
    const signedIn = () => {
        const raw = localStorage.getItem('userToken');
        if (!raw) return false;
        try { const v = JSON.parse(raw); return !!(typeof v === 'string' ? v : v?.value); }
        catch { return !!raw; }
    };
    const current = signedIn();
    // Only system notices, never the conversation text.
    const notices = document.querySelectorAll('[role="alert"], [role="alertdialog"]');
    if (Array.from(notices).some(n => restrictedError({message:n.textContent}))) {
        throw Error('DEEPSEEK_WEB_ACCOUNT_RESTRICTED');
    }
    if (readOnly) return {current};
    if (!performance.getEntriesByName(prefix + 'active').length) {
        let last = current;
        const mark = name => performance.mark(prefix + name);
        mark(last ? 'present' : 'absent');
        let recent = [];
        const observer = new PerformanceObserver(list => {
            for (const e of list.getEntries()) {
                const u = new URL(e.name);
                if (u.origin !== location.origin || !u.pathname.startsWith('/api/')) continue;
                const endpoint = u.pathname.split('/').pop();
                const category = ['logout','sign_out','status','settings','current','completion',
                    'create_pow_challenge','refresh','login'].includes(endpoint) ? endpoint : 'other';
                recent.push([performance.now(), category, Number(e.responseStatus) || 0]);
                recent = recent.slice(-5);
            }
        });
        observer.observe({entryTypes:['resource']});
        const check = () => {
            const now = signedIn();
            if (now === last) return;
            last = now;
            if (!now) {
                for (const [time,category,status] of recent) {
                    const age = Math.round((performance.now() - time) / 1000);
                    if (age <= 30) mark(`nearby:${category}:${status}:${age}`);
                }
            }
            recent = [];
            mark(now ? 'present' : 'absent');
        };
        const timer = setInterval(check, 3000);
        addEventListener('storage', check);
        addEventListener('pagehide', () => {
            clearInterval(timer);
            observer.disconnect();
            removeEventListener('storage', check);
            performance.clearMarks(prefix + 'active');
        }, {once:true});
        mark('active');
    }
    return {current, changes: marks().slice(-12).map(e => [Math.round(performance.timeOrigin + e.startTime),e.name.slice(prefix.length)])};
}

// Borrow an existing page without navigating it. Never take over another controller's session.
export class FirefoxWeb {
    blocked = false;
    pending = new Map();
    tabs = new Map();
    realms = new Map();
    cancellations = new Map();
    seq = 0;
    connect() {
        return this.opening ??= this.open();
    }
    async open() {
        const port = Number(process.env.DS_FIREFOX_PORT || 9222);
        const ws = this.ws = new WebSocket(`ws://127.0.0.1:${port}/session`);
        ws.onmessage = ({data}) => {
            const {id, result, type, error} = JSON.parse(data);
            const call = this.pending.get(id);
            if (!call) return;
            if (type === 'success') call.resolve(result);
            else call.reject(new Error(`Firefox BiDi: ${error}`));
        };
        ws.onclose = () => {
            if (ws !== this.ws) return;
            this.connected = false;
            for (const call of this.pending.values()) call.reject(new Error('Firefox disconnected'));
        };
        await new Promise((resolve, reject) => {
            const timer = setTimeout(() => reject(new Error('Firefox connection timeout')), 3000);
            ws.onopen = () => { clearTimeout(timer); resolve(); };
            ws.onerror = () => { clearTimeout(timer); reject(new Error('Firefox unavailable')); };
        });
        const session = await this.rpc('session.new', {capabilities: {}}, 3000);
        this.connected = true;
        const {DS_EXPECTED_PROFILE: profile, DS_EXPECTED_PID: pid} = process.env;
        if ((profile || pid) && (!profile || !pid || session?.capabilities?.['moz:profile'] !== profile ||
                session?.capabilities?.['moz:processID'] !== Number(pid))) {
            throw Error('Firefox identity mismatch');
        }
        this.dedicated = Boolean(profile && pid);
    }
    async restoreTab() {
        if (!this.dedicated) throw Error('Firefox identity mismatch');
        const {contexts} = await this.rpc('browsingContext.getTree', {maxDepth: 0});
        const tabs = contexts.filter(c => c.userContext === 'default');
        if (tabs.some(c => c.url.startsWith(origin + '/'))) return;
        const {context} = await this.rpc('browsingContext.create', {type: 'tab'});
        await this.rpc('browsingContext.navigate', {context, url: origin + '/', wait: 'none'});
    }
    async rpc(method, params, ms = 10000) {
        if (this.ws?.readyState !== WebSocket.OPEN) throw Error('Firefox disconnected');
        const id = ++this.seq;
        let timer;
        try {
            return await new Promise((resolve, reject) => {
                timer = setTimeout(() => reject(new Error(`Firefox timeout: ${method}`)), ms);
                this.pending.set(id, {resolve, reject});
                this.ws.send(JSON.stringify({id, method, params}));
            });
        } finally { clearTimeout(timer); this.pending.delete(id); }
    }
    async tab(inspectLogin = false) {
        if (this.closing) throw Error('Firefox disconnected');
        const {contexts} = await this.rpc('browsingContext.getTree', {maxDepth: 0});
        const pages = contexts.filter(c => c.userContext === 'default' && c.url.startsWith(origin + '/'));
        const page = pages.find(c => !/^\/(sign_in|login)(?:[/?#]|$)/.test(new URL(c.url).pathname));
        if (!page && !(inspectLogin && pages.length)) throw new Error(pages.length ? expired : 'DEEPSEEK_FIREFOX_TAB_MISSING');
        // Reuse idle sandbox slots, not the user's page globals. Keep concurrent readers separate.
        let slot = 0;
        while (this.tabs.has(slot)) slot++;
        this.tabs.set(slot, (page ?? pages[0]).context);
        return slot;
    }
    async release(slot) {
        this.cancellations.get(slot)?.();
        this.cancellations.delete(slot);
        const realm = this.realms.get(slot);
        if (realm) {
            await this.rpc('script.callFunction', {
                target: {realm}, awaitPromise: false,
                functionDeclaration: `() => {
                    globalThis.requestAbort?.abort();
                    delete globalThis.requestAbort;
                    delete globalThis.prepared;
                    globalThis.reader?.cancel().catch(() => {});
                    delete globalThis.reader;
                }`,
            }, 2000).catch(() => {});
        }
        this.realms.delete(slot);
        this.tabs.delete(slot);
    }
    close() {
        return this.closing ??= this.finish();
    }
    async finish() {
        // A signal may arrive before session.new returns. Only end a session we created.
        try { await this.opening; } catch { /* no ownership */ }
        try {
            await Promise.allSettled([...this.tabs.keys()].map(t => this.release(t)));
            if (this.connected) await this.rpc('session.end', {}, 2000);
        } catch {
            console.warn('[deepseek-web] session_end_failed');
        } finally {
            this.connected = false;
            this.ws?.close();
        }
    }
    async run(context, code, arg = null) {
        if (!this.tabs.has(context)) throw new Error('Firefox tab released');
        const target = this.realms.get(context);
        const result = await this.rpc('script.callFunction', {
            target: target ? {realm: target} : {context: this.tabs.get(context), sandbox: `codex-shim-${context}`}, awaitPromise: true,
            arguments: [{type: 'string', value: JSON.stringify(arg)}],
            functionDeclaration: `async raw => {
                if (location.origin !== '${origin}') return 'wrong-origin';
                const restrictedError = ${restriction};
                try { return JSON.stringify(await (${code})(JSON.parse(raw))); }
                catch (e) { if (e.message === '${restricted}' || restrictedError({message:e.message})) return 'restricted'; return /40003|no DeepSeek userToken|Authorization Failed/.test(e.message) ? 'auth' : 'failed'; }
            }`,
        }, 150000);
        if (result.type !== 'success') throw new Error('Firefox script failed');
        this.realms.set(context, result.realm);
        const value = result.result.value;
        if (value === 'restricted') { this.blocked = true; throw new Error(restricted); }
        if (value === 'auth') {
            console.warn('[deepseek-web] auth rejected at ' + (arg?.targetPath ? 'prepare' : 'completion'));
            throw new Error(expired);
        }
        if (value === 'failed' || value === 'wrong-origin') throw new Error(`Firefox Web request ${value}`);
        return JSON.parse(value);
    }
    async ensureLoggedIn() {
        try {
            await this.connect();
            const tab = await this.tab(true);
            try {
                const {current, changes} = await this.run(tab, observeLogin);
                if (!current) {
                    const safe = changes.filter(([ts, label]) => Number.isSafeInteger(ts) &&
                        /^(present|absent|nearby:(logout|sign_out|status|settings|current|completion|create_pow_challenge|refresh|login|other):[0-9]{1,3}:[0-9]{1,2})$/.test(label));
                    console.warn(new Date().toISOString(), '[deepseek-web] Firefox signed out before request', JSON.stringify(safe));
                    throw new Error(expired);
                }
            } finally { await this.release(tab); }
        } catch (e) { await this.close(); throw e; }
    }
    async prepare(options, signal) {
        if (this.blocked) throw new Error(restricted);
        const tab = await this.tab();
        try {
            if (signal) {
                signal.throwIfAborted();
                const abort = () => {
                    // Cancel this sandbox only. Do not release/reuse its slot before the RPC settles.
                    void this.rpc('script.callFunction', {
                        target: {context: this.tabs.get(tab), sandbox: `codex-shim-${tab}`},
                        functionDeclaration: '() => { globalThis.requestAbort?.abort(); }',
                        awaitPromise: false,
                    }, 2000).catch(() => {});
                };
                signal.addEventListener('abort', abort, {once: true});
                this.cancellations.set(tab, () => signal.removeEventListener('abort', abort));
            }
            const sessionId = await this.run(tab, `async options => {
                const notices = document.querySelectorAll('[role="alert"], [role="alertdialog"]');
                if (Array.from(notices).some(n => restrictedError({message:n.textContent}))) {
                    throw Error('DEEPSEEK_WEB_ACCOUNT_RESTRICTED');
                }
                globalThis.requestAbort = new AbortController();
                const prepared = await (${PREPARE_SCRIPT})(options);
                globalThis.prepared = prepared;
                return prepared.sessionId;
            }`, {...options, headers: CLIENT_HEADERS, targetPath: COMPLETION_PATH});
            signal?.throwIfAborted();
            return {tab, sessionId};
        } catch (e) { await this.release(tab); throw e; }
    }
    async openFirefoxStream({tab}, request) {
        try {
            await this.run(tab, async ({path, headers, body}) => {
                const {token, powHeader} = globalThis.prepared;
                delete globalThis.prepared;
                const response = await fetch(path, {method: 'POST', redirect: 'error', signal: globalThis.requestAbort?.signal,
                    headers: {...headers, authorization: `Bearer ${token}`, 'content-type': 'application/json',
                        accept: 'text/event-stream', 'x-ds-pow-response': powHeader}, body: JSON.stringify(body)});
                if (!response.ok || !response.headers.get('content-type')?.includes('text/event-stream')) {
                    const data = await response.json().catch(() => null);
                    if (restrictedError(data)) throw Error('DEEPSEEK_WEB_ACCOUNT_RESTRICTED');
                    throw Error(response.status === 401 || data?.code === 40003 ? 'Authorization Failed' : 'not SSE');
                }
                globalThis.reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
                return true;
            }, {path: COMPLETION_PATH, headers: CLIENT_HEADERS, body: {
                chat_session_id: request.sessionId, parent_message_id: request.parentMessageId,
                model_type: request.modelType, prompt: request.prompt, ref_file_ids: [],
                thinking_enabled: request.thinking, search_enabled: request.search, action: null, preempt: false,
            }});
        } catch (e) { await this.release(tab); throw e; }
        const release = () => this.release(tab);
        const parser = new SseParser();
        return new Response(new ReadableStream({
            pull: async controller => {
                try {
                    const {done, value} = await this.run(tab, () => globalThis.reader.read());
                    const events = done ? parser.finish() : parser.push(value);
                    if (events.some(e => (e.event === 'error' || e.data.error || Number(e.data.code) > 0) && restriction(e.data))) {
                        this.blocked = true;
                        throw Error(restricted);
                    }
                    if (events.some(e => e.data.code === 40003)) throw Error(expired);
                    if (!done) controller.enqueue(new TextEncoder().encode(value));
                    if (events.some(e => e.event === 'close')) {
                        controller.close(); await release();
                    } else if (done) throw Error('DeepSeek Web stream ended before close');
                } catch (e) { controller.error(e); await release(); }
            }, cancel: release,
        }), {headers: {'content-type': 'text/event-stream'}});
    }
}
