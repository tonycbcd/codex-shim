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
    const code = restricted ? "deepseek_web_account_restricted" : missing ? "deepseek_web_tab_missing" : auth ? "deepseek_web_auth" : empty ? "deepseek_web_empty" : "deepseek_web_error";
    const message = restricted ? "DeepSeek Web 账号受限，已停止请求。请查看官网通知或联系官方支持。" : missing ? "请在 Firefox 普通窗口打开 chat.deepseek.com 并保持该标签页开启。" : auth ? "DeepSeek Web 登录已失效，请在 Firefox 重新登录 chat.deepseek.com 后重试。"
        : empty ? "DeepSeek Web 未返回有效回答或工具调用，任务未完成。"
        : "DeepSeek Web 请求失败，未收到完整回复，请检查网页连接和登录状态。";
    console.warn(`[deepseek-web] ${code}`);
    return { type: "response.failed", response: {
        id: id || `resp_web_${Date.now()}`, object: "response", created_at: Math.floor(Date.now() / 1000),
        model, status: "failed", output: [], error: { code, message },
    }};
}
/** Stream when requested; otherwise return the fully accumulated response object. */
export async function handleResponses(response, body, client) {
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
            for await (const event of streamCodeproxyResponses(body, client)) {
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
            const failure = responsesErrorEvent(error, id, body.model);
            const {error: detail} = failure.response;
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
        const result = await completeCodeproxyResponses(body, client);
        writeJson(response, 200, result);
    }
    catch (error) {
        const detail = responsesErrorEvent(error, undefined, body.model).response.error;
        writeJson(response, detail.code === "deepseek_web_account_restricted" ? 403 : errorStatus(error), {error: detail});
    }
}
//# sourceMappingURL=responses.js.map
