import { errorMessage, errorStatus } from "../utils/errors.js";
import { writeJson, writeSse, writeSseHeaders } from "../utils/http.js";
import { completeCodeproxyResponses, streamCodeproxyResponses } from "./codeproxyResponses.js";
export function responsesErrorEvent(error, id, model) {
    // Do not forward browser exception details, cookies or raw upstream bodies.
    const reason = errorMessage(error);
    const restricted = reason.includes("DEEPSEEK_WEB_ACCOUNT_RESTRICTED");
    const auth = /DEEPSEEK_WEB_AUTH_EXPIRED|40003|Authorization Failed|no DeepSeek userToken/i.test(reason);
    const missing = reason.includes("DEEPSEEK_FIREFOX_TAB_MISSING");
    const empty = /no usable tool call|empty response|empty stream/i.test(reason);
    const busy = reason.includes('Firefox BiDi: session not created');
    const offline = /^Firefox (disconnected|unavailable|connection timeout)/.test(reason);
    const timeout = /TimeoutError|Firefox timeout:|DeepSeek Web timeout/.test(reason);
    const interrupted = /stream ended|Firefox timeout:|Firefox Web request failed|Firefox script failed|Firefox BiDi:|terminated|network error/i.test(reason);
    const code = restricted ? "deepseek_web_account_restricted" : missing ? "deepseek_web_tab_missing" : auth ? "deepseek_web_auth" : empty ? "deepseek_web_empty"
        : busy ? 'deepseek_browser_busy' : offline ? 'deepseek_browser_offline'
        : timeout ? 'deepseek_web_timeout' : interrupted ? 'deepseek_web_interrupted' : 'deepseek_web_error';
    const message = restricted ? "DeepSeek Web 账号受限，已停止请求。请查看官网通知或联系官方支持。" : missing ? "请在 Firefox 普通窗口打开 chat.deepseek.com 并保持该标签页开启。" : auth ? "DeepSeek Web 登录已失效，请在 Firefox 重新登录 chat.deepseek.com 后重试。"
        : empty ? "DeepSeek Web 未返回有效回答或工具调用，任务未完成。"
        : busy ? 'Firefox 控制会话不可用，请检查其他控制器或残留会话。'
        : offline ? 'Firefox 调试连接已断开，请检查本地调试端口。'
        : timeout ? 'DeepSeek Web 响应超时，任务未完成。'
        : interrupted ? 'DeepSeek Web 网页请求或响应流中断，任务未完成。'
        : 'DeepSeek Web 未收到完整回复，原因未确认。';
    console.warn(`[deepseek-web] ${code}`);
    return { type: "response.failed", response: {
        id: id || `resp_web_${Date.now()}`, object: "response", created_at: Math.floor(Date.now() / 1000),
        model, status: "failed", output: [], error: { code, message },
    }};
}
/** Stream when requested; otherwise return the fully accumulated response object. */
export async function handleResponses(response, body, client) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(Error('DeepSeek Web timeout')), 150_000);
    const disconnect = () => { if (!response.writableEnded) controller.abort(); };
    response.once?.('close', disconnect);
    try {
        return await serve(response, body, client, controller.signal);
    } finally {
        clearTimeout(timer);
        response.off?.('close', disconnect);
    }
}
async function serve(response, body, client, signal) {
    if (body.stream === true) {
        // codeproxy synthesizes response.created before Firefox accepts the request.
        let created;
        let started = false;
        const start = () => {
            if (started) return;
            started = true;
            writeSseHeaders(response);
            if (created) writeSse(response, created.type, created);
        };
        let id;
        try {
            for await (const event of streamCodeproxyResponses(body, client, signal)) {
                id = event.response?.id ?? id;
                if (event.type === "error" || event.type === "response.failed")
                    throw new Error(event.response?.error?.message ?? event.message ?? "Web stream failed");
                if (!started && event.type === "response.created") {
                    created = event;
                    continue;
                }
                start();
                writeSse(response, event.type, event);
                if (event.type === "response.completed" || event.type === "response.incomplete") {
                    response.end("data: [DONE]\n\n");
                    return;
                }
            }
            throw new Error("empty stream");
        }
        catch (error) {
            if (response.destroyed) return;
            const failure = responsesErrorEvent(signal.reason ?? error, id, body.model);
            const {error: detail} = failure.response;
            if (!started && detail.code.startsWith('deepseek_browser_')) {
                writeJson(response, 503, {error: detail});
                return;
            }
            if (!started && ["deepseek_web_auth", "deepseek_web_tab_missing", "deepseek_web_account_restricted"].includes(detail.code)) {
                writeJson(response, 403, {error: detail});
                return;
            }
            start();
            writeSse(response, failure.type, failure);
            response.end();
        }
        return;
    }
    try {
        const result = await completeCodeproxyResponses(body, client, signal);
        writeJson(response, 200, result);
    }
    catch (error) {
        if (response.destroyed) return;
        const detail = responsesErrorEvent(signal.reason ?? error, undefined, body.model).response.error;
        writeJson(response, detail.code === "deepseek_web_account_restricted" ? 403 : errorStatus(error), {error: detail});
    }
}
//# sourceMappingURL=responses.js.map
