from __future__ import annotations

import argparse
import asyncio
import html
import ipaddress
import json
import math
import os
import re
import secrets
import shlex
import signal
import sys
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from aiohttp import ClientError, ClientSession, ClientTimeout, web

from .cursor_passthrough import (
    CURSOR_MODEL_SLUG,
    build_cursor_prompt,
    cursor_passthrough_available,
    cursor_passthrough_display_names,
    cursor_upstream_model,
    is_cursor_passthrough_slug,
    iter_cursor_agent_events,
)
from . import router as router_module
from . import deepseek_status as ds
from .firefox_runtime import FirefoxHeartbeat, configure_heartbeat_log
from .deepseek_monitor import DeepSeekMonitor
from .deepseek_tools import CodexTools
from . import guest_progress, guest_agent, gemini_firefox, chatgpt_firefox, gemini_coding
from .gemini_guest import guest_prompt
from .gemini_context import excerpts
from .deepseek_transport import LocalResponses, OfficialResponses, read_key
from .gemini import GeminiCalls, quota_message
from yarl import URL
from .hostguard import build_allowed_hosts, host_guard_middleware
from .settings import (
    CHATGPT_MODEL_SLUG,
    bedrock_aws_profile,
    bedrock_aws_region,
    DEFAULT_CODEX_AUTH,
    DEFAULT_SETTINGS,
    DEFAULT_HOST,
    DEFAULT_PORT,
    PROVIDER_NAME,
    ModelSettings,
    ShimModel,
    available_model_slugs,
    chatgpt_passthrough_available,
    chatgpt_passthrough_display_names,
    chatgpt_passthrough_slugs,
    byok_model_has_credentials,
    chatgpt_upstream_model,
    is_chatgpt_passthrough_slug,
    slugify,
    usable_byok_models,
)
from .translate import (
    SHIM_ENCRYPTED_CONTENT_PREFIX,
    anthropic_messages_to_chat,
    anthropic_to_chat_response,
    anthropic_to_response,
    chat_completion_to_anthropic_message,
    chat_completion_to_response,
    chat_to_anthropic,
    normalize_responses_usage,
    responses_to_anthropic,
    responses_to_chat,
    _chat_finish_to_anthropic_stop,
    _responses_usage_to_anthropic_usage,
)

DEBUG_DIR = Path(__file__).resolve().parents[1] / ".codex-shim"
CODEX_CONFIG_PATH = Path.home() / ".codex" / "config.toml"
PICKER_TOKEN_HEADER = "X-Codex-Shim-Picker-Token"
# DeepSeek Web API configuration
DEEPSEEK_API_BASE = "http://127.0.0.1:8766"
DEEPSEEK_API_KEY_FILE = Path(__file__).resolve().parents[1] / ".deepseek-web-data" / ".api-key"
DEEPSEEK_RUN_SCRIPT = Path(__file__).resolve().parents[1] / ".deepseek-web-data" / "run.sh"
DEEPSEEK_LOG_FILE = Path(__file__).resolve().parents[1] / ".deepseek-web-data" / "server.log"
DEEPSEEK_CHROME_PROFILE = Path(__file__).resolve().parents[1] / ".deepseek-web-data" / "chrome-profile"
DEEPSEEK_CDP_FILE = Path(__file__).resolve().parents[1] / ".deepseek-web-data" / "chrome.cdp"
DEEPSEEK_SESSIONS_FILE = Path(__file__).resolve().parents[1] / ".deepseek-web-data" / "sessions.json"
DEEPSEEK_MAX_SESSIONS_BYTES = 32 * 1024 * 1024
DEEPSEEK_MODEL_STANDARD = "deepseek-v4-flash"
DEEPSEEK_MODEL_PRO = "deepseek-v4-pro"
DEEPSEEK_MODEL_FLASH = "deepseek-flash"
DEEPSEEK_ROUTES = {
    "deepseek": DEEPSEEK_MODEL_STANDARD,
    "deepseek-pro": DEEPSEEK_MODEL_PRO,
    "deepseek-flash": DEEPSEEK_MODEL_FLASH,
    "deepseek-v4.1-flash": DEEPSEEK_MODEL_FLASH,
}

# Kimi Web API configuration (direct REST, no Chrome)
KIMI_AUTH_FILE = Path(__file__).resolve().parents[1] / ".kimi-web-data" / "auth.json"
KIMI_BASE_URL  = "https://kimi.moonshot.cn"
KIMI_MODEL_K3  = "kimi-k3"

# Kimi official API (Moonshot AI)
KIMI_API_BASE   = "https://api.kimi.com/coding/v1/chat/completions"
KIMI_API_KEY_FILE = Path(__file__).resolve().parents[1] / ".kimi-web-data" / ".api-key"
KIMI_API_MODEL  = "kimi-for-coding"
KIMI_FINISH_GUIDANCE_TOOL_THRESHOLD = 12
KIMI_HARD_STOP_TOOL_THRESHOLD = 16
KIMI_MAX_ESTIMATED_INPUT_TOKENS = 400_000

def _get_kimi_api_key() -> str:
    """Read Kimi official API key from .kimi-web-data/.api-key."""
    try:
        return KIMI_API_KEY_FILE.read_text().strip()
    except Exception:
        return ""

# Grok Web API configuration (Playwright Node service)
GROK_API_BASE    = "http://127.0.0.1:8767"
GROK_AUTH_FILE   = Path(__file__).resolve().parents[1] / ".grok-web-data" / "auth.json"
GROK_RUN_SCRIPT  = Path(__file__).resolve().parents[1] / ".grok-web-data" / "run.sh"
GROK_LOG_FILE    = Path(__file__).resolve().parents[1] / ".grok-web-data" / "server.log"
GROK_MODEL_BUILD = "grok-build"

# xAI official API configuration
XAI_API_BASE  = "https://api.x.ai/v1/responses"
XAI_API_KEY_FILE = Path(__file__).resolve().parents[1] / ".xai-web-data" / ".api-key"
XAI_MODEL_4_6 = "grok-4.6"

def _get_xai_api_key() -> str:
    """Read xAI API key from .xai-web-data/.api-key."""
    try:
        return XAI_API_KEY_FILE.read_text().strip()
    except Exception:
        return ""
# Gemini official API configuration (OpenAI-compatible endpoint)
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_DEFAULT_MODEL = "gemini-3.6-flash"
_GEMINI_HEARTBEAT = 10.0
_GEMINI_CUSTOM = getattr(web, "RequestKey", web.AppKey)("gemini_custom", dict)

def _get_gemini_api_key() -> str:
    """Read Gemini API key from GEMINI_API_KEY or GOOGLE_API_KEY environment variables."""
    if path := os.environ.get("SHIM_GEMINI_KEY_FILE"):
        return read_key(Path(path)) or ""
    for env_var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    return ""


def _is_gemini(platform):
    return platform == 'gemini' or bool(platform and platform.startswith('gemini-'))


def _gemini_model() -> str:
    """Return configured Gemini model, defaulting to GEMINI_DEFAULT_MODEL."""
    return os.environ.get("GEMINI_MODEL", "").strip() or GEMINI_DEFAULT_MODEL


def _gemini_base_url() -> str:
    """Return Gemini base URL, allowing override via GEMINI_BASE_URL env var."""
    if os.environ.get("SHIM_GEMINI_KEY_FILE"):
        return GEMINI_API_BASE
    return os.environ.get("GEMINI_BASE_URL", "").strip() or GEMINI_API_BASE
BEDROCK_OPUS_5   = "us.anthropic.claude-opus-5"
BEDROCK_OPUS_4_8 = "us.anthropic.claude-opus-4-8"
BEDROCK_OPUS_4_7 = "us.anthropic.claude-opus-4-7"
BEDROCK_OPUS_4_6 = "us.anthropic.claude-opus-4-6-v1"
# Mapping from platform prefix to (model_id, source_tag)
BEDROCK_OPUS_PLATFORMS: dict[str, tuple[str, str]] = {
    "claude-opus-5":   (BEDROCK_OPUS_5,   "[claude-opus-5]"),
    "claude-opus-4.8": (BEDROCK_OPUS_4_8, "[claude-opus-4.8]"),
    "claude-opus-4.7": (BEDROCK_OPUS_4_7, "[claude-opus-4.7]"),
    "claude-opus-4.6": (BEDROCK_OPUS_4_6, "[claude-opus-4.6]"),
}
DEFAULT_CLAUDE_GATEWAY_URL = "http://127.0.0.1:8901/v1/chat/completions"
# Keep the default on a model the current Kiro subscription can actually use.
# claude-opus-4.6 returns 400 "Invalid model ID or insufficient subscription
# level" on this account, which is why default shim->Kiro requests failed.
DEFAULT_CLAUDE_GATEWAY_MODEL = "claude-sonnet-4.6"
CLAUDE_PREFIX_MODELS = {
    "claude-4.5": "claude-sonnet-4.5",
}


def _configured_claude_gateway_model() -> str:
    return os.environ.get(
        "CLAUDE_GATEWAY_MODEL",
        DEFAULT_CLAUDE_GATEWAY_MODEL,
    ).strip() or DEFAULT_CLAUDE_GATEWAY_MODEL

CLAUDE_EXECUTION_RULES = """Claude Codex execution contract:
- For a small, localized code change, perform one focused discovery pass, then edit immediately.
- Prefer apply_patch for source edits. Do not use line-number-based sed/Python deletion or backup-and-restore editing.
- apply_patch accepts only Codex patch grammar: `*** Begin Patch`, then `*** Update File: path` / `*** Add File: path` / `*** Delete File: path`, bare `@@` hunks with `-` and `+` lines, and `*** End Patch`.
- Never put unified-diff line ranges in a hunk header: use `@@`, not `@@ -1721,6 +1721,17 @@`.
- Never emit `*** Hunk`, `*** Find`, `*** Replace`, bare/numbered `*** Update` hunk headers, or a plain `---/+++` unified diff to apply_patch.
- Do not repeatedly read the same file ranges or restate the same plan. Reuse tool results already present in the conversation.
- After editing, inspect the diff once and run the narrowest relevant syntax check or test.
- If an attempted edit is wrong, inspect the current diff and correct it directly instead of restoring and restarting the investigation.
- Do not claim that requested logic is fully removed until references to the removed symbols/text have been searched and the diff has been verified.
- Preserve unrelated pre-existing changes and identify them separately in the final report."""

CLAUDE_LOOP_BREAK_TOOL_THRESHOLD = 8
CLAUDE_SCOPE_LOCK_TOOL_THRESHOLD = 12
CLAUDE_FORCE_FINISH_TOOL_THRESHOLD = 20
CLAUDE_REPEAT_TOOL_CALL_THRESHOLD = 3
CLAUDE_LOOP_BREAK_RULES = """Claude tool-loop breaker:
- This turn has already used {tool_count} tool calls.
- Stop broad exploration and do not reread ranges already inspected.
- If the requested patch is not yet applied, make the smallest safe edit now with apply_patch.
- If the patch is already applied, run at most one focused verification command and then give the final answer.
- Do not announce another plan, restore from a backup, or restart the task from the beginning."""
CLAUDE_SCOPE_LOCK_RULES = """Claude scope lock:
- This turn has already used {tool_count} tool calls, so the task must narrow immediately.
- Do not open new subsystems, new directories, or additional broad searches unless a concrete missing symbol forces it.
- Work only in the most likely root-cause file(s). Prefer changing exactly one file; do not exceed two touched files unless the diff already proves both are necessary.
- If the user named a file or directory, treat that path as the hard scope boundary: {scope_hint}.
- Before any new tool call, decide whether it directly enables the next edit or the final verification. If not, skip it.
- If root cause is already clear, patch now. If not, summarize the blocker instead of widening the investigation."""
CLAUDE_FORCE_FINISH_RULES = """Claude finish-now mode:
- This turn has already used {tool_count} tool calls. No more exploratory tool calls are allowed.
- Choose exactly one of these actions now: (1) make one final minimal edit, or (2) run one final targeted verification, or (3) report the concrete blocker.
- Do not inspect additional files, do not expand the plan, and do not continue iterating after that single action.
- End the turn with a concise final answer that states changed files or the blocker."""
CLAUDE_REPEAT_TOOL_RULES = """Claude repeated-tool hard stop:
- The exact `{tool_name}` call has already been attempted {repeat_count} times in this turn.
- Repeating the same call cannot produce new evidence. Tools are disabled for this response.
- Give the best conclusion from existing results now, or state the exact blocker and the one manual action needed.
- Do not claim success when the repeated command returned no usable result."""

MODEL_TOKEN_PRICING_USD_PER_MILLION: dict[str, dict[str, float | str]] = {
    "us.anthropic.claude-opus-4-6-v1": {
        "input": 5.5,
        "output": 27.5,
        "label": "Claude Opus 4.6 (Amazon Bedrock Edition)",
    },
    "us.anthropic.claude-opus-4-7": {
        "input": 5.5,
        "output": 27.5,
        "label": "Claude Opus 4.7 (Amazon Bedrock Edition)",
    },
    "us.anthropic.claude-opus-4-8": {
        "input": 5.5,
        "output": 27.5,
        "label": "Claude Opus 4.8 (Amazon Bedrock Edition)",
    },
    "us.anthropic.claude-opus-5": {
        "input": 5.5,
        "output": 27.5,
        "label": "Claude Opus 5 (Amazon Bedrock Edition)",
    },
}

CLAUDE_PATCH_FAILURE_RULES = """Claude apply_patch recovery:
- Previous apply_patch calls in this same task failed validation.
- Do not repeat the same patch syntax. Use only the exact Codex patch grammar described above.
- If two apply_patch attempts have already failed, stop using apply_patch for this turn. Use one focused exec_command edit, then inspect git diff and run the relevant syntax check."""

CODEGRAPH_FIRST_RULES = """CodeGraph-first repository exploration:
- This task targets an indexed repository. Your FIRST code-location or architecture action MUST use the codegraph_explore function.
- Do not start with exec_command, grep, rg, find, sed, cat, ls, or broad file reads when locating code that CodeGraph can answer.
- Call codegraph_explore with the exact projectPath supplied below and a focused query containing the relevant file, symbols, and code-flow question.
- Treat source returned by CodeGraph as already read. Do not immediately re-read the same files with shell commands.
- After the CodeGraph result, use only focused follow-up reads, edits, and tests.
- If codegraph_explore is unavailable or fails, use exec_command with `codegraph explore "<focused query>"` in the indexed project. Fall back to grep/find only after that also fails."""

DEEPSEEK_EXECUTION_RULES = """DeepSeek Codex execution contract:
- Treat requests to modify, fix, implement, create, or refactor code as execution tasks, not explanation-only tasks. Keep using tools until the requested change is applied or a concrete blocker is proven.
- Before editing, confirm the current workdir/repository, inspect git status, and verify the target file exists. Current tool output is the source of truth; never reuse a path, branch, file, or diff from an earlier workspace without checking it again.
- Run dependent steps sequentially: locate -> inspect -> edit -> diff -> format -> test/build. Only independent read-only checks may run in parallel.
- Prefer apply_patch or another explicit file-edit tool. Preserve pre-existing user changes and do not reset, checkout, revert, or broadly reformat unrelated files.
- A failed critical tool call invalidates dependent assumptions. Recover from the failure before continuing, and never describe a planned or failed command as if it succeeded.
- You may claim completion only after a successful file write, a real diff showing the intended change, git diff --check (or equivalent), and a relevant test/build/syntax verification. If a verification cannot run, state exactly what remains unverified.
- Never fabricate file contents, diffs, command output, exit codes, test results, or deployment status. If no file was changed, explicitly say that no code was modified.
- Do not end while an update_plan item is still in_progress or while the requested modification is unverified. A progress list, artifact list, source list, diagnosis, or proposed patch is not a completed implementation.
- If a tool call fails because of arguments, immediately retry with only valid required arguments. Keep every integer tool argument as an integer, never as a decimal such as 20000.0.
- Call configured tool names exactly. For CodeGraph use codegraph_explore with query and projectPath; never call an MCP namespace name directly.
- Stay in the request's current project/workdir. Never scan / or unrelated repositories to guess the task.
- Before broad exploration, check whether the environment already provides a matching local skill under /config/.codex/skills, /config/.codex/skills/.system, or ~/.codex/skills. Match by skill name, trigger phrases, repository/path hints, and task keywords.
- If a matching local skill exists, read that skill's SKILL.md first and treat its fixed script paths, secret-file locations, helper scripts, and workflow steps as the source of truth instead of searching for alternate credentials, auth locations, or ad-hoc procedures.
- Final reports for execution tasks must name changed files, summarize the actual diff, list verification commands and their real outcomes, and distinguish pre-existing changes from this task."""

DEEPSEEK_FINISHING_RULES = """DeepSeek convergence rules:
- This turn is already long. Stop broad exploration now.
- Do at most one more focused read-only tool call if a single missing fact blocks the answer; otherwise answer immediately from the evidence already collected.
- Do not continue chaining grep/search/read commands just to gain confidence.
- If the task is analysis-only, give a concrete conclusion with the exact file/function/field path that should change.
- If the task is an implementation request and you already know the target file/function, stop analyzing and edit now with apply_patch or one focused exec_command edit.
- For implementation tasks, at most one final read-only inspection is allowed before editing. If you still cannot identify a concrete patch point after that, stop and report the exact blocker instead of continuing to explore.
- Never end with another progress update such as “I’ll keep checking” or “I need to inspect more”; end with either a final answer, one concrete blocker, or one concrete tool call."""


def _iter_claude_user_text_fragments(value: Any):
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            yield stripped
        return
    if isinstance(value, list):
        for item in value:
            yield from _iter_claude_user_text_fragments(item)
        return
    if not isinstance(value, dict):
        return
    item_type = value.get("type")
    if item_type in {"input_text", "output_text", "text"}:
        text_value = value.get("text") or value.get("content")
        if isinstance(text_value, str) and text_value.strip():
            yield text_value.strip()
    if item_type == "message":
        if value.get("role") == "user":
            content = value.get("content")
            if isinstance(content, str):
                if content.strip():
                    yield content.strip()
            else:
                yield from _iter_claude_user_text_fragments(content)
        return
    for key in ("content", "text", "input", "message"):
        nested = value.get(key)
        if nested is not None:
            yield from _iter_claude_user_text_fragments(nested)


def _claude_scope_hint(body: dict[str, Any]) -> str:
    texts = list(_iter_claude_user_text_fragments(body.get("input")))
    if not texts:
        return "stay inside the smallest obvious local area of the current repository"
    combined = "\n".join(texts[-6:])
    path_pattern = re.compile(r'(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+|(?:^|[\s`\'"])\.?/?[A-Za-z0-9_.-]+\.(?:py|ts|tsx|js|jsx|php|go|rb|java|kt|rs|c|cc|cpp|h|hpp|json|toml|yaml|yml|md|sql|sh)(?=$|[\s`\'"])')
    matches = []
    for raw in path_pattern.findall(combined):
        candidate = raw.strip().strip("`'\"")
        if candidate and candidate not in matches:
            matches.append(candidate)
        if len(matches) >= 3:
            break
    if matches:
        return ", ".join(matches)
    short_tail = combined.strip().splitlines()[-1].strip() if combined.strip() else ""
    if short_tail:
        compact_tail = short_tail[:120]
        return f"stay within the user-requested area: {compact_tail}"
    return "stay inside the smallest obvious local area of the current repository"


def _claude_current_turn_tool_call_count(body: dict[str, Any]) -> int:
    inputs = body.get("input")
    if not isinstance(inputs, list):
        return 0

    latest_user_index = -1
    for index, item in enumerate(inputs):
        if not isinstance(item, dict):
            continue
        if item.get("role") == "user" and item.get("type") in {None, "message"}:
            latest_user_index = index

    return sum(
        1
        for item in inputs[latest_user_index + 1 :]
        if isinstance(item, dict)
        and item.get("type") in {"function_call", "custom_tool_call", "computer_call"}
    )


def _claude_current_turn_repeated_tool_call(
    body: dict[str, Any],
) -> tuple[str, int]:
    inputs = body.get("input")
    if not isinstance(inputs, list):
        return "", 0

    latest_user_index = -1
    for index, item in enumerate(inputs):
        if (
            isinstance(item, dict)
            and item.get("role") == "user"
            and item.get("type") in {None, "message"}
        ):
            latest_user_index = index

    counts: dict[tuple[str, str], int] = {}
    for item in inputs[latest_user_index + 1 :]:
        if not isinstance(item, dict) or item.get("type") not in {
            "function_call",
            "custom_tool_call",
            "computer_call",
        }:
            continue
        name = str(item.get("name") or item.get("action") or "").strip()
        if not name or name == "write_stdin":
            continue
        arguments = item.get("arguments", item.get("input", item.get("action")))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                pass
        try:
            normalized = json.dumps(
                arguments,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except (TypeError, ValueError):
            normalized = str(arguments)
        key = (name, normalized)
        counts[key] = counts.get(key, 0) + 1

    if not counts:
        return "", 0
    (name, _), count = max(counts.items(), key=lambda entry: entry[1])
    return name, count


def _kimi_current_turn_tool_call_count(body: dict[str, Any]) -> int:
    """Count tool calls after the latest real user message in this turn."""
    inputs = body.get("input")
    if not isinstance(inputs, list):
        return 0

    latest_user_index = -1
    for index, item in enumerate(inputs):
        if not isinstance(item, dict):
            continue
        if item.get("role") == "user" and item.get("type") in {None, "message"}:
            latest_user_index = index

    return sum(
        1
        for item in inputs[latest_user_index + 1 :]
        if isinstance(item, dict)
        and item.get("type") in {"function_call", "custom_tool_call", "computer_call"}
    )


def _estimate_kimi_tokens(value: Any) -> int:
    """Conservative local fallback when Kimi omits usage in its response.

    Uses JSON serialization bytes / 4, which overestimates by ~3x for
    code-heavy sessions but is safe and predictable. KIMI_MAX_ESTIMATED_INPUT_TOKENS
    is set 3x above Kimi's actual context window to compensate.
    """
    try:
        serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        serialized = str(value)
    if not serialized:
        return 0
    return max(1, (len(serialized.encode("utf-8")) + 3) // 4)


def _claude_current_turn_failed_patch_count(body: dict[str, Any]) -> int:
    inputs = body.get("input")
    if not isinstance(inputs, list):
        return 0

    latest_user_index = -1
    for index, item in enumerate(inputs):
        if not isinstance(item, dict):
            continue
        if item.get("role") == "user" and item.get("type") in {None, "message"}:
            latest_user_index = index

    failure_pattern = re.compile(
        r"apply_patch verification failed|invalid (?:patch|hunk)|"
        r"failed to find expected lines|patch does not apply|corrupt patch",
        re.IGNORECASE,
    )
    return sum(
        1
        for item in inputs[latest_user_index + 1 :]
        if isinstance(item, dict)
        and item.get("type") in {"function_call_output", "custom_tool_call_output"}
        and failure_pattern.search(json.dumps(item, ensure_ascii=False))
    )


def _claude_execution_guidance_state(
    responses_body: dict[str, Any],
) -> tuple[int, int, str]:
    tool_count = _claude_current_turn_tool_call_count(responses_body)
    failed_patch_count = _claude_current_turn_failed_patch_count(responses_body)
    scope_hint = _claude_scope_hint(responses_body)
    guidance = CLAUDE_EXECUTION_RULES
    if failed_patch_count:
        guidance += "\n\n" + CLAUDE_PATCH_FAILURE_RULES
    if tool_count >= CLAUDE_LOOP_BREAK_TOOL_THRESHOLD:
        guidance += "\n\n" + CLAUDE_LOOP_BREAK_RULES.format(tool_count=tool_count)
    if tool_count >= CLAUDE_SCOPE_LOCK_TOOL_THRESHOLD:
        guidance += "\n\n" + CLAUDE_SCOPE_LOCK_RULES.format(tool_count=tool_count, scope_hint=scope_hint)
    if tool_count >= CLAUDE_FORCE_FINISH_TOOL_THRESHOLD:
        guidance += "\n\n" + CLAUDE_FORCE_FINISH_RULES.format(tool_count=tool_count)
    return tool_count, failed_patch_count, guidance


def _add_claude_execution_guidance(
    chat_body: dict[str, Any],
    responses_body: dict[str, Any],
) -> int:
    tool_count, failed_patch_count, guidance = _claude_execution_guidance_state(responses_body)
    repeated_tool, repeat_count = _claude_current_turn_repeated_tool_call(responses_body)
    if repeat_count >= CLAUDE_REPEAT_TOOL_CALL_THRESHOLD:
        guidance += "\n\n" + CLAUDE_REPEAT_TOOL_RULES.format(
            tool_name=repeated_tool,
            repeat_count=repeat_count,
        )
        chat_body["tools"] = []
    if failed_patch_count >= 2:
        tools = chat_body.get("tools")
        if isinstance(tools, list):
            chat_body["tools"] = [
                tool
                for tool in tools
                if not (
                    isinstance(tool, dict)
                    and isinstance(tool.get("function"), dict)
                    and tool["function"].get("name") == "apply_patch"
                )
            ]
    messages = chat_body.get("messages")
    if not isinstance(messages, list):
        messages = []
        chat_body["messages"] = messages
    messages.insert(0, {"role": "system", "content": guidance})
    return tool_count


def _repair_claude_tool_rounds(
    chat_body: dict[str, Any],
    *,
    strip_all_tool_history: bool = False,
) -> dict[str, int]:
    """Make historical Chat Completions tool rounds valid for Kiro/Bedrock.

    Codex can place a steering/user message between a function call and its
    output, and context compaction can leave either side dangling. Bedrock
    requires every assistant tool call to be followed immediately by its tool
    results. Rebuild the history around matched call IDs before forwarding.
    """
    messages = chat_body.get("messages")
    stats = {
        "paired": 0,
        "dropped_calls": 0,
        "dropped_results": 0,
        "moved_results": 0,
    }
    if not isinstance(messages, list):
        return stats

    results_by_id: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    total_results = 0
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        total_results += 1
        call_id = str(message.get("tool_call_id") or "").strip()
        if call_id:
            results_by_id.setdefault(call_id, []).append((index, message))

    rebuilt: list[dict[str, Any]] = []
    consumed_results = 0
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool":
            continue

        calls = message.get("tool_calls")
        if message.get("role") != "assistant" or not isinstance(calls, list):
            rebuilt.append(message)
            continue

        kept_calls: list[dict[str, Any]] = []
        paired_results: list[tuple[int, dict[str, Any]]] = []
        for call in calls:
            if not isinstance(call, dict):
                stats["dropped_calls"] += 1
                continue
            call_id = str(call.get("id") or "").strip()
            matches = results_by_id.get(call_id) or []
            if strip_all_tool_history or not matches:
                stats["dropped_calls"] += 1
                continue
            result_index, result_message = matches.pop(0)
            kept_calls.append(call)
            paired_results.append((result_index, result_message))
            consumed_results += 1
            stats["paired"] += 1
            if result_index != index + len(paired_results):
                stats["moved_results"] += 1

        cleaned_assistant = dict(message)
        if kept_calls:
            cleaned_assistant["tool_calls"] = kept_calls
            rebuilt.append(cleaned_assistant)
            rebuilt.extend(result for _, result in paired_results)
            continue

        cleaned_assistant.pop("tool_calls", None)
        content = cleaned_assistant.get("content")
        if isinstance(content, str) and content.strip():
            rebuilt.append(cleaned_assistant)
        elif isinstance(content, list) and content:
            rebuilt.append(cleaned_assistant)

    stats["dropped_results"] = total_results - consumed_results
    chat_body["messages"] = rebuilt
    return stats


def _is_claude_tool_pairing_error(error_text: str) -> bool:
    lowered = (error_text or "").lower()
    return (
        "tool_use ids were found without tool_result" in lowered
        or "tool_result" in lowered
        and "immediately after" in lowered
    )


def _add_claude_execution_guidance_anthropic(
    anthropic_body: dict[str, Any],
    responses_body: dict[str, Any],
) -> int:
    tool_count, failed_patch_count, guidance = _claude_execution_guidance_state(responses_body)
    repeated_tool, repeat_count = _claude_current_turn_repeated_tool_call(responses_body)
    if repeat_count >= CLAUDE_REPEAT_TOOL_CALL_THRESHOLD:
        guidance += "\n\n" + CLAUDE_REPEAT_TOOL_RULES.format(
            tool_name=repeated_tool,
            repeat_count=repeat_count,
        )
        anthropic_body["tools"] = []
    if failed_patch_count >= 2:
        tools = anthropic_body.get("tools")
        if isinstance(tools, list):
            anthropic_body["tools"] = [
                tool
                for tool in tools
                if not (
                    isinstance(tool, dict)
                    and tool.get("name") == "apply_patch"
                )
            ]
    existing_system = anthropic_body.get("system")
    if isinstance(existing_system, str) and existing_system.strip():
        anthropic_body["system"] = guidance + "\n\n" + existing_system
    else:
        anthropic_body["system"] = guidance
    return tool_count



_WEB_PENDING_PER_BASE = 8


class ShimServer(DeepSeekMonitor):
    def __init__(self, settings_path: Path = DEFAULT_SETTINGS, host: str = DEFAULT_HOST,
                 *, responses_transport: LocalResponses | None = None):
       self.settings = ModelSettings(settings_path)
       self.host = host
       self.timeout = ClientTimeout(total=None, sock_connect=30, sock_read=None)
       self.picker_token = secrets.token_urlsafe(32)
       self._session: ClientSession | None = None
       self._deepseek_lock = asyncio.Lock()
       self._chatgpt_auth_lock = asyncio.Lock()
       self._ds = ds.DeepSeekStatus()
       self._firefox: FirefoxHeartbeat | None = None
       self._ds_transport = responses_transport
       self._deepseek_users = 0
       self._deepseek_process: asyncio.subprocess.Process | None = None
       self._deepseek_log_handle: Any | None = None
       self._deepseek_idle_handle: asyncio.TimerHandle | None = None
       self._deepseek_idle_seconds: float = 30.0
       self._grok_lock = asyncio.Lock()
       self._grok_process: asyncio.subprocess.Process | None = None
       self._grok_log_handle: Any | None = None
       self._session_platforms: dict[str, str] = {}
       self._gemini_calls = GeminiCalls()
       self._web_pending = {}
       self._web_auto = os.getenv('SHIM_GEMINI_WEB_AUTO') == '1'
       key_file = os.getenv('SHIM_GEMINI_FIREFOX_KEY_FILE')
       self._gemini_firefox = gemini_firefox.Bridge(Path(key_file).read_text().strip()) if key_file else None
       chatgpt_key_file = os.getenv('SHIM_CHATGPT_FIREFOX_KEY_FILE')
       self._chatgpt_firefox = chatgpt_firefox.Bridge(Path(chatgpt_key_file).read_text().strip()) if chatgpt_key_file else None
       self._guest_slots = asyncio.Semaphore(4)
       self._web_enabled = os.getenv('SHIM_GEMINI_WEB_MANUAL') == '1' and host == '127.0.0.1'
       self._web_remote = os.getenv('SHIM_GEMINI_WEB_MANUAL') == 'proxy'
       self._ds_proxy_ip = None
       self._session_costs: dict[str, dict[str, Any]] = {}

    def _request_platform(self, request, body):
        # An explicit prompt prefix takes precedence over first_platform, which
        # may be inherited from the parent model; use first_platform when absent.
        session = self._extract_session_id(request, body)
        body, prefix = _check_and_strip_platform_prefix(
            body, latest_only=session in self._session_platforms)
        requested = str(body.pop('first_platform', '') or '').strip().lower()
        header = _prime_loopback_platform(request)  # Always validate loopback identity.
        if session in self._session_platforms and not request.headers.get('x-codex-shim-platform'):
            header = None  # The Prime bearer is a default, not a model switch.
        return body, prefix or requested or header or None

    async def _select_ready_platform(self, request, explicit_platform, body):
        # Check a new selection before committing it, and sticky follow-ups before sending.
        platform = explicit_platform or self._resolve_session_platform(request, None, body)
        if chatgpt_firefox.is_web(platform):
            if platform not in chatgpt_firefox.ROUTES:
                raise web.HTTPBadRequest(text='Unknown ChatGPT Web mode')
            if request.remote not in ('127.0.0.1', '::1') and not (
                    self._ds_proxy_ip and request.remote == self._ds_proxy_ip):
                raise web.HTTPForbidden(text='ChatGPT Web requires a trusted proxy')
            if not self._chatgpt_firefox or self._chatgpt_firefox.socket is None:
                raise web.HTTPServiceUnavailable(text='Firefox ChatGPT 扩展未连接')
            return self._resolve_session_platform(request, explicit_platform, body)
        if gemini_firefox.is_web(platform):
            if platform not in gemini_firefox.ROUTES and platform != 'gemini-web-guest':
                raise web.HTTPBadRequest(text='Unknown Gemini Web mode')
            if platform != 'gemini-web' and not self._web_auto:
                raise web.HTTPServiceUnavailable(text='Gemini Web automatic mode disabled')
            if not self._web_base(request):
                raise web.HTTPServiceUnavailable(text='Gemini Web manual bridge disabled')
            if platform in gemini_firefox.ROUTES and (platform != 'gemini-web' or self._gemini_firefox):
                if not self._gemini_firefox or self._gemini_firefox.socket is None:
                    raise web.HTTPServiceUnavailable(text='Firefox Gemini 扩展未连接')
            return self._resolve_session_platform(request, explicit_platform, body)
        if _is_gemini(platform) and not re.fullmatch(r'gemini(?:-[a-z0-9][a-z0-9._-]{0,119})?', platform):
            raise web.HTTPBadRequest(text='Invalid Gemini model name')
        if _is_gemini(platform) and os.environ.get('SHIM_GEMINI_KEY_FILE'):
            if request.remote not in ('127.0.0.1', '::1') and not (
                    self._ds_proxy_ip and request.remote == self._ds_proxy_ip):
                raise web.HTTPForbidden(text='Gemini API requires a trusted proxy')
        if platform in DEEPSEEK_ROUTES and self._ds_transport:
            self._ds.check()
            if isinstance(self._ds_transport, OfficialResponses):
                # Trust the TCP peer only, never client-supplied forwarding headers.
                if request.remote not in ("127.0.0.1", "::1") and not (
                    self._ds_proxy_ip and request.remote == self._ds_proxy_ip
                ):
                    raise web.HTTPForbidden(text="DeepSeek API requires a trusted proxy")
                if not await self._ds_transport.ready(_official_model(platform)):
                    raise web.HTTPServiceUnavailable(text="DeepSeek API model or authentication unavailable")
            elif not await self._ds_transport.ready():
                raise web.HTTPServiceUnavailable(text="DeepSeek local Responses adapter not ready")
        if explicit_platform:
            if explicit_platform.startswith("workbuddy-"):
                if self._workbuddy_model(explicit_platform) is None:
                    raise web.HTTPNotFound(
                        text=f"Unknown model slug/model: {explicit_platform}"
                    )
            elif explicit_platform.startswith("local-"):
                if self.settings.by_slug_or_model(slugify(explicit_platform)) is None:
                    raise web.HTTPNotFound(
                        text=f"Unknown local model: {explicit_platform}"
                    )
            return self._resolve_session_platform(request, explicit_platform, body)
        return platform

    def _resolve_session_platform(
        self,
        request: web.Request,
        explicit_platform: str | None,
        body: "dict[str, Any] | None" = None,
    ) -> str | None:
        """Keep an explicit platform choice stable for the Codex session.

        Codex preserves ``session_id`` across automatic context compaction,
        while the compacted input no longer contains the original
        ``[chatgpt]`` prefix. Remembering the explicit choice by session keeps
        the compact request and all following turns on the same platform.

        When the HTTP ``session_id`` header is absent (observed after auto-
        compact), falls back to ``x-codex-turn-metadata`` JSON
        ``session_id``/``thread_id`` and then to ``prompt_cache_key`` in the
        request body.
        """
        session_id = self._extract_session_id(request, body)
        if explicit_platform:
            # Reject an unavailable route before mutating or evicting session entries.
            if explicit_platform in DEEPSEEK_ROUTES:
                self._check_deepseek_transport()
            if session_id:
                if (
                    session_id not in self._session_platforms
                    and len(self._session_platforms) >= 1024
                ):
                    self._session_platforms.pop(next(iter(self._session_platforms)))
                self._session_platforms[session_id] = explicit_platform
            return explicit_platform
        # A client default is not a new explicit user selection.
        if session_id in self._session_platforms:
            return self._session_platforms[session_id]
        requested_model = str((body or {}).get("model") or "").strip().lower()
        if requested_model.startswith("gpt-") and _chatgpt_platform_upstream_model(
            requested_model
        ):
            return requested_model
        return None

    @staticmethod
    def _extract_session_id(
        request: web.Request,
        body: dict[str, Any] | None,
    ) -> str:
        """Return the best available non-empty session identity string.

        Priority (highest first):
        1. Direct ``session_id`` HTTP header.
        2. ``session_id`` inside the ``x-codex-turn-metadata`` JSON header.
        3. ``thread_id`` inside the ``x-codex-turn-metadata`` JSON header.
        4. ``prompt_cache_key`` string field in the request body.

        All sources are limited to 256 characters.  Exceptions / malformed
        JSON are silently ignored and cause fallthrough to the next source.
        """
        _MAX_LEN = 256

        # 1. Direct header (existing behaviour – highest priority).
        sid = str(request.headers.get("session_id") or "").strip()[:_MAX_LEN]
        if sid:
            return sid

        # 2 & 3. x-codex-turn-metadata JSON header.
        meta_raw = request.headers.get("x-codex-turn-metadata") or ""
        if meta_raw:
            try:
                meta = json.loads(meta_raw)
            except (json.JSONDecodeError, TypeError):
                meta = None
            if isinstance(meta, dict):
                for key in ("session_id", "thread_id"):
                    val = meta.get(key)
                    if isinstance(val, str):
                        val = val.strip()[:_MAX_LEN]
                        if val:
                            return val

        # 4. prompt_cache_key in the request body.
        if isinstance(body, dict):
            pck = body.get("prompt_cache_key")
            if isinstance(pck, str):
                pck = pck.strip()[:_MAX_LEN]
                if pck:
                    return pck

        return ""

    @staticmethod
    def _normalize_explicit_platform_model(
        body: dict[str, Any],
        platform: str | None,
        settings: ModelSettings | None = None,
    ) -> dict[str, Any]:
        """Normalize provider-specific explicit platform choices.

        For Bedrock Opus prefixes, pin the model id explicitly so a stale body
        model cannot drift to another provider. Plain ``[claude]`` does not
        rewrite ``body.model`` because the default Claude gateway is selected by
        control flow later in ``responses()``/``responses_compact()`` rather
        than through ``_route()`` slug lookup.
        """
        if not platform:
            return body

        normalized = dict(body)
        if platform in BEDROCK_OPUS_PLATFORMS:
            model_id, _ = BEDROCK_OPUS_PLATFORMS[platform]
            normalized["model"] = model_id
        elif platform.startswith("workbuddy-"):
            normalized["model"] = platform
        elif platform.startswith("local-"):
            normalized["model"] = slugify(platform)
        elif settings is not None and (route := settings.by_slug_or_model(platform)):
            normalized["model"] = route.slug
        return normalized

    @staticmethod
    def _jwt_expiry(token: Any) -> int | None:
        if not isinstance(token, str) or token.count(".") < 2:
            return None
        import base64

        try:
            segment = token.split(".", 2)[1]
            segment += "=" * (-len(segment) % 4)
            payload = json.loads(base64.urlsafe_b64decode(segment.encode("ascii")))
            expiry = payload.get("exp")
            return int(expiry) if isinstance(expiry, (int, float)) else None
        except Exception:
            return None

    async def _chatgpt_auth_tokens(
        self,
        session: ClientSession,
        *,
        force_refresh: bool = False,
        rejected_access_token: str | None = None,
    ) -> tuple[str, str]:
        """Load Codex OAuth credentials and refresh them before/after expiry."""
        auth_path = DEFAULT_CODEX_AUTH.expanduser()
        async with self._chatgpt_auth_lock:
            try:
                auth = json.loads(auth_path.read_text())
            except FileNotFoundError:
                raise web.HTTPUnauthorized(text="~/.codex/auth.json not found")
            tokens = auth.get("tokens") or {}
            access_token = tokens.get("access_token")
            account_id = str(tokens.get("account_id") or "")
            expiry = self._jwt_expiry(access_token)
            token_changed = bool(
                rejected_access_token
                and isinstance(access_token, str)
                and access_token != rejected_access_token
            )
            if (
                isinstance(access_token, str)
                and access_token
                and (
                    token_changed
                    or (
                        not force_refresh
                        and (expiry is None or expiry > int(time.time()) + 300)
                    )
                )
            ):
                return access_token, account_id

            refresh_token = tokens.get("refresh_token")
            if not isinstance(refresh_token, str) or not refresh_token:
                raise web.HTTPUnauthorized(
                    text="ChatGPT login expired and auth.json has no refresh_token; run `codex login`"
                )

            refresh_response = await session.post(
                "https://auth.openai.com/oauth/token",
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                    "client_id": "app_EMoamEEZ73f0CkXaXp7hrann",
                },
                headers={"Accept": "application/json"},
            )
            refresh_text = await refresh_response.text()
            if refresh_response.status >= 400:
                print(
                    f"[shim] ChatGPT OAuth refresh failed status={refresh_response.status}: "
                    f"{refresh_text[:200]}",
                    flush=True,
                )
                raise web.HTTPUnauthorized(
                    text="ChatGPT login expired and automatic refresh failed; run `codex login`"
                )
            try:
                refreshed = json.loads(refresh_text)
            except json.JSONDecodeError as exc:
                raise web.HTTPUnauthorized(
                    text="ChatGPT automatic refresh returned invalid JSON; run `codex login`"
                ) from exc
            new_access_token = refreshed.get("access_token")
            if not isinstance(new_access_token, str) or not new_access_token:
                raise web.HTTPUnauthorized(
                    text="ChatGPT automatic refresh returned no access token; run `codex login`"
                )

            # Another Codex process may have refreshed the shared file while the
            # network request was in flight. Prefer its newer valid credentials.
            try:
                current_auth = json.loads(auth_path.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                current_auth = auth
            current_tokens = current_auth.get("tokens") or {}
            current_access = current_tokens.get("access_token")
            current_expiry = self._jwt_expiry(current_access)
            if (
                isinstance(current_access, str)
                and current_access
                and current_access != access_token
                and (current_expiry is None or current_expiry > int(time.time()) + 300)
            ):
                return current_access, str(current_tokens.get("account_id") or account_id)

            updated_auth = dict(auth)
            updated_tokens = dict(tokens)
            for key in ("access_token", "refresh_token", "id_token"):
                value = refreshed.get(key)
                if isinstance(value, str) and value:
                    updated_tokens[key] = value
            updated_auth["tokens"] = updated_tokens
            updated_auth["last_refresh"] = time.strftime(
                "%Y-%m-%dT%H:%M:%S.000000000Z", time.gmtime()
            )
            auth_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = auth_path.with_name(f".{auth_path.name}.{os.getpid()}.tmp")
            temp_path.write_text(json.dumps(updated_auth, ensure_ascii=False, indent=2) + "\n")
            os.chmod(temp_path, 0o600)
            os.replace(temp_path, auth_path)
            print("[shim] ChatGPT OAuth token refreshed automatically", flush=True)
            return new_access_token, account_id

    @staticmethod
    def _float_setting(*values: Any) -> float | None:
        for value in values:
            if value is None or isinstance(value, bool):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                return number
        return None

    def _session_cost_key(self, request: web.Request) -> str | None:
        session_id = str(request.headers.get("session_id") or "").strip()
        return session_id or None

    def _model_token_pricing(
        self,
        *,
        model_name: str,
        provider: str | None = None,
        raw: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        raw = raw or {}
        input_price = self._float_setting(
            raw.get("input_cost_per_million_tokens"),
            raw.get("input_cost_per_million_tokens_usd"),
            raw.get("inputTokenCostPerMillion"),
        )
        output_price = self._float_setting(
            raw.get("output_cost_per_million_tokens"),
            raw.get("output_cost_per_million_tokens_usd"),
            raw.get("outputTokenCostPerMillion"),
        )
        if input_price is not None and output_price is not None:
            return {
                "input": input_price,
                "output": output_price,
                "label": str(raw.get("display_name") or model_name),
                "provider": provider or raw.get("provider") or "",
                "source": "models.json",
            }

        built_in = MODEL_TOKEN_PRICING_USD_PER_MILLION.get(model_name)
        if built_in is None:
            return None
        return {
            "input": float(built_in["input"]),
            "output": float(built_in["output"]),
            "label": str(built_in.get("label") or model_name),
            "provider": provider or raw.get("provider") or "",
            "source": "builtin",
        }

    def _record_session_cost(
        self,
        request: web.Request,
        charge_key: str | None,
        request_cost_usd: float,
    ) -> float:
        session_key = self._session_cost_key(request)
        if not session_key:
            return request_cost_usd

        entry = self._session_costs.get(session_key)
        if entry is None:
            if len(self._session_costs) >= 1024:
                oldest_key = min(
                    self._session_costs.items(),
                    key=lambda item: float(item[1].get("updated_at") or 0.0),
                )[0]
                self._session_costs.pop(oldest_key, None)
            entry = {
                "total_usd": 0.0,
                "seen_keys": set(),
                "seen_order": [],
                "updated_at": time.time(),
            }
            self._session_costs[session_key] = entry

        seen_keys = entry["seen_keys"]
        if charge_key and charge_key in seen_keys:
            entry["updated_at"] = time.time()
            return float(entry["total_usd"])

        entry["total_usd"] = float(entry["total_usd"]) + request_cost_usd
        entry["updated_at"] = time.time()
        if charge_key:
            seen_keys.add(charge_key)
            entry["seen_order"].append(charge_key)
            while len(entry["seen_order"]) > 4096:
                stale = entry["seen_order"].pop(0)
                seen_keys.discard(stale)
        return float(entry["total_usd"])

    def _attach_usage_cost(
        self,
        request: web.Request,
        usage: dict[str, Any] | None,
        *,
        model_name: str,
        provider: str | None = None,
        raw: dict[str, Any] | None = None,
        charge_key: str | None = None,
    ) -> dict[str, Any] | None:
        normalized = normalize_responses_usage(usage)
        if normalized is None:
            return None
        pricing = self._model_token_pricing(model_name=model_name, provider=provider, raw=raw)
        if pricing is None:
            normalized["request_cost_usd"] = None
            normalized["task_cost_usd"] = None
            normalized["cost_details"] = {
                "estimated": False,
                "currency": "USD",
                "provider": provider or "",
                "pricing_source": "unavailable",
                "pricing_model": str((raw or {}).get("display_name") or model_name),
                "reason": "pricing_unavailable",
                "task_cost_scope": "session_id",
            }
            return normalized

        input_tokens = int(normalized.get("input_tokens") or 0)
        output_tokens = int(normalized.get("output_tokens") or 0)
        input_cost_usd = input_tokens * float(pricing["input"]) / 1_000_000.0
        output_cost_usd = output_tokens * float(pricing["output"]) / 1_000_000.0
        request_cost_usd = input_cost_usd + output_cost_usd
        task_cost_usd = self._record_session_cost(request, charge_key, request_cost_usd)

        normalized["request_cost_usd"] = round(request_cost_usd, 6)
        normalized["task_cost_usd"] = round(task_cost_usd, 6)
        normalized["cost_details"] = {
            "estimated": True,
            "currency": "USD",
            "provider": pricing.get("provider") or provider or "",
            "pricing_source": pricing.get("source") or "unknown",
            "pricing_model": pricing.get("label") or model_name,
            "input_cost_usd": round(input_cost_usd, 6),
            "output_cost_usd": round(output_cost_usd, 6),
            "input_cost_per_million_tokens_usd": float(pricing["input"]),
            "output_cost_per_million_tokens_usd": float(pricing["output"]),
            "task_cost_scope": "session_id",
        }
        return normalized

    def _attach_cost_to_responses_payload(
        self,
        request: web.Request,
        payload: dict[str, Any],
        *,
        model_name: str,
        provider: str | None = None,
        raw: dict[str, Any] | None = None,
        charge_key: str | None = None,
    ) -> dict[str, Any]:
        usage = payload.get("usage")
        if isinstance(usage, dict):
            payload["usage"] = self._attach_usage_cost(
                request,
                usage,
                model_name=model_name,
                provider=provider,
                raw=raw,
                charge_key=charge_key or str(payload.get("id") or ""),
            ) or usage
            self._append_cost_summary_to_responses_payload(payload)
        return payload

    def _attach_cost_to_chat_payload(
        self,
        request: web.Request,
        payload: dict[str, Any],
        *,
        model_name: str,
        provider: str | None = None,
        raw: dict[str, Any] | None = None,
        charge_key: str | None = None,
    ) -> dict[str, Any]:
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return payload
        normalized = self._attach_usage_cost(
            request,
            usage,
            model_name=model_name,
            provider=provider,
            raw=raw,
            charge_key=charge_key or str(payload.get("id") or ""),
        )
        if not isinstance(normalized, dict):
            return payload
        augmented = dict(usage)
        augmented.setdefault("prompt_tokens", int(normalized.get("input_tokens") or 0))
        augmented.setdefault("completion_tokens", int(normalized.get("output_tokens") or 0))
        augmented.setdefault("total_tokens", int(normalized.get("total_tokens") or 0))
        augmented["request_cost_usd"] = normalized.get("request_cost_usd")
        augmented["task_cost_usd"] = normalized.get("task_cost_usd")
        augmented["cost_details"] = normalized.get("cost_details")
        payload["usage"] = augmented
        self._append_cost_summary_to_chat_payload(payload)
        return payload

    def _attach_cost_to_anthropic_payload(
        self,
        request: web.Request,
        payload: dict[str, Any],
        *,
        model_name: str,
        provider: str | None = None,
        raw: dict[str, Any] | None = None,
        charge_key: str | None = None,
    ) -> dict[str, Any]:
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return payload
        normalized = self._attach_usage_cost(
            request,
            usage,
            model_name=model_name,
            provider=provider,
            raw=raw,
            charge_key=charge_key or str(payload.get("id") or ""),
        )
        if not isinstance(normalized, dict):
            return payload
        augmented = dict(usage)
        augmented.setdefault("input_tokens", int(normalized.get("input_tokens") or 0))
        augmented.setdefault("output_tokens", int(normalized.get("output_tokens") or 0))
        augmented["total_tokens"] = int(normalized.get("total_tokens") or 0)
        augmented["request_cost_usd"] = normalized.get("request_cost_usd")
        augmented["task_cost_usd"] = normalized.get("task_cost_usd")
        augmented["cost_details"] = normalized.get("cost_details")
        payload["usage"] = augmented
        self._append_cost_summary_to_anthropic_payload(payload)
        return payload

    def _format_cost_summary_text(self, usage: dict[str, Any] | None) -> str | None:
        if not isinstance(usage, dict):
            return None
        request_cost = usage.get("request_cost_usd")
        task_cost = usage.get("task_cost_usd")

        def _fmt(value: Any) -> str:
            if value is None:
                return "N/A"
            try:
                return f"${float(value):.6f}"
            except (TypeError, ValueError):
                return "N/A"

        return f"[Cost] Request: {_fmt(request_cost)} | Task total: {_fmt(task_cost)}"

    def _append_cost_summary_to_text(self, text: str, usage: dict[str, Any] | None) -> str:
        summary = self._format_cost_summary_text(usage)
        if not summary:
            return text
        if summary in text:
            return text
        if text.rstrip():
            return text.rstrip() + "\n\n" + summary
        return summary

    def _append_cost_summary_to_responses_payload(self, payload: dict[str, Any]) -> None:
        usage = payload.get("usage")
        output = payload.get("output")
        if not isinstance(output, list):
            return
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "output_text":
                    continue
                part["text"] = self._append_cost_summary_to_text(str(part.get("text") or ""), usage)
                return

    def _append_cost_summary_to_chat_payload(self, payload: dict[str, Any]) -> None:
        usage = payload.get("usage")
        choices = payload.get("choices")
        if not isinstance(choices, list):
            return
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = self._append_cost_summary_to_text(content, usage)
                return

    def _append_cost_summary_to_anthropic_payload(self, payload: dict[str, Any]) -> None:
        usage = payload.get("usage")
        content = payload.get("content")
        if not isinstance(content, list):
            return
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "text":
                continue
            block["text"] = self._append_cost_summary_to_text(str(block.get("text") or ""), usage)
            return

    async def _get_session(self) -> ClientSession:
        """Return a persistent ClientSession with connection pooling."""
        if self._session is None or self._session.closed:
            from aiohttp import TCPConnector
            connector = TCPConnector(
                limit=20,
                keepalive_timeout=120,
                enable_cleanup_closed=True,
                ttl_dns_cache=600,
            )
            self._session = ClientSession(
                timeout=self.timeout,
                connector=connector,
            )
        return self._session

    async def _reset_session(self) -> ClientSession:
        """Close stale session and create a fresh one."""
        if self._session and not self._session.closed:
            await self._session.close()
        self._session = None
        return await self._get_session()

    def app(self) -> web.Application:
        allowed_hosts = build_allowed_hosts(self.host)
        app = web.Application(
            client_max_size=64 * 1024 * 1024,
            middlewares=[host_guard_middleware(allowed_hosts)],
        )
        if self._gemini_firefox and self._web_auto:
            self._gemini_firefox.mount(app, os.getenv('SHIM_GEMINI_FIREFOX_PORT'))
        if self._chatgpt_firefox:
            self._chatgpt_firefox.mount(app, os.getenv('SHIM_CHATGPT_FIREFOX_PORT'))
        if not self._web_auto and self._web_remote and self._ds_proxy_ip:
            app.router.add_get('/v1/gemini-web/{ticket}', self._web_review)
            app.router.add_post('/v1/gemini-web/{ticket}', self._web_review)
        if not self._web_auto and (self._web_enabled or self._web_remote):
            app.router.add_get('/gemini-web/{ticket}', self._web_review)
            app.router.add_post('/gemini-web/{ticket}', self._web_review)
        app.router.add_get("/health", self.health)
        app.router.add_get("/api/deepseek/status", self.deepseek_status)
        app.router.add_get("/api/deepseek/ready", self.deepseek_ready)
        app.router.add_post("/api/deepseek/recheck", self.deepseek_recheck)
        app.router.add_get("/v1/models", self.models)
        app.router.add_post("/v1/chat/completions", self.chat_completions)
        app.router.add_post("/v1/messages", self.anthropic_messages)
        app.router.add_post("/v1/responses", self.responses)
        app.router.add_post("/v1/responses/compact", self.responses_compact)
        app.router.add_get("/picker", self.picker_page)
        app.router.add_get("/api/models", self.api_models)
        app.router.add_post("/api/switch", self.switch_model)
        app.on_cleanup.append(self._cleanup)
        return app

    @staticmethod
    def _check_deepseek_admin(request: web.Request) -> None:
        key = _get_deepseek_api_key()
        if not key or not secrets.compare_digest(request.headers.get("Authorization", "").encode(),
                                                 f"Bearer {key}".encode()):
            raise web.HTTPForbidden()

    async def deepseek_recheck(self, request: web.Request) -> web.Response:
        self._check_deepseek_admin(request)
        if isinstance(self._ds_transport, OfficialResponses):
            return await self.deepseek_status(request)
        async with self._deepseek_lock:
            if self._ds.block == ds.RESTRICTED:
                self._ds.check()
            if self._firefox:
                self._firefox.check()
                return await self.deepseek_status(request)
            if self._deepseek_users or self._deepseek_process is not None:
                raise web.HTTPConflict(text="DeepSeek adapter is active")
            try:
                state = await ds.probe_firefox()
            except OSError:
                state = "unknown"
            self._ds.observe(state, manual=True)
        return await self.deepseek_status(request)

    def _deepseek_snapshot(self):
        process = self._deepseek_process
        service = "idle" if process is None else "running" if process.returncode is None else "failed"
        if self._ds.issue == "adapter_failed":
            service = "failed"
        status = self._ds.snapshot(service)
        if self._firefox:
            status.update(self._firefox.snapshot(), service="monitor_only")
            if self._ds.block != ds.RESTRICTED:
                status.update(blocked="deepseek_transport_unavailable", issue="deepseek_transport_unavailable")
        # An idle worker or a Firefox process alone cannot establish readiness.
        status["ready"] = (not self._firefox and not status["blocked"] and
                           service == "running" and status["login"] == "present")
        return status

    async def deepseek_status(self, request: web.Request) -> web.Response:
        self._check_deepseek_admin(request)
        return web.json_response(await self._deepseek_readiness(), headers={"Cache-Control": "no-store"})

    async def _deepseek_readiness(self):
        status = self._deepseek_snapshot()
        if self._ds_transport:
            transport = "official_api" if isinstance(self._ds_transport, OfficialResponses) else "local_responses"
            status.update(service="external", transport=transport, blocked=self._ds.block,
                          issue=self._ds.issue, ready=not self._ds.block and await self._ds_transport.ready())
        elif status["ready"]:
            status["ready"] = await self._deepseek_healthcheck()
        return status

    async def deepseek_ready(self, request: web.Request) -> web.Response:
        self._check_deepseek_admin(request)
        status = await self._deepseek_readiness()
        ready = status["ready"]
        reason = None if ready else status["blocked"] or status["issue"] or "adapter_not_ready"
        return web.json_response({"ready": ready, "reason": reason}, status=200 if ready else 503,
                                 headers={"Cache-Control": "no-store"})

    async def _cleanup(self, _app: web.Application) -> None:
        if self._deepseek_idle_handle:
            self._deepseek_idle_handle.cancel()
        if self._session and not self._session.closed:
            await self._session.close()
        await self._stop_deepseek_service()

    def _check_deepseek_transport(self):
        if self._ds_transport:
            self._ds.check()
            return
        if self._firefox:
            if self._ds.block == ds.RESTRICTED:
                self._ds.check()
            raise web.HTTPServiceUnavailable(
                text="DeepSeek 普通 Firefox 模式仅监测进程，未接入自动调用通道。不会切换模型。"
            )

    async def _deepseek_healthcheck(self) -> bool:
        timeout = ClientTimeout(total=1)
        try:
            async with ClientSession(timeout=timeout) as session:
                async with session.get(f"{DEEPSEEK_API_BASE}/health") as response:
                    return response.status == 200
        except Exception:
            return False

    async def _start_deepseek_service(self) -> None:
        self._check_deepseek_transport()
        process = self._deepseek_process
        if process is not None:
            if process.returncode is None and await self._deepseek_healthcheck():
                return
            self._ds.notice("adapter_failed")
            await self._stop_deepseek_service()
        if not DEEPSEEK_RUN_SCRIPT.is_file():
            raise RuntimeError(f"DeepSeek launcher not found: {DEEPSEEK_RUN_SCRIPT}")
        self._reset_oversized_deepseek_sessions()
        await self._stop_deepseek_chrome()
        DEEPSEEK_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        self._deepseek_log_handle = DEEPSEEK_LOG_FILE.open("ab", buffering=0)
        os.fchmod(self._deepseek_log_handle.fileno(), 0o600)
        try:
            self._deepseek_process = await asyncio.create_subprocess_exec(
                str(DEEPSEEK_RUN_SCRIPT), stdout=self._deepseek_log_handle,
                stderr=asyncio.subprocess.STDOUT, start_new_session=True,
            )
        except BaseException:
            self._deepseek_log_handle.close()
            self._deepseek_log_handle = None
            raise

        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            process = self._deepseek_process
            if process is None or process.returncode is not None:
                code = None if process is None else process.returncode
                await self._stop_deepseek_service()
                reasons = {77: ds.AUTH, 78: ds.MISSING, 79: ds.RESTRICTED, 80: ds.BUSY, 81: ds.OFFLINE}
                if code in reasons:
                    self._ds.trip(reasons[code])
                    self._ds.check()
                raise RuntimeError(f"DeepSeek Web API exited during startup (code={code})")
            if await self._deepseek_healthcheck():
                print(f"[shim] DeepSeek Web API started on demand pid={process.pid}", flush=True)
                return
            await asyncio.sleep(0.25)

        await self._stop_deepseek_service()
        raise RuntimeError("DeepSeek Web adapter not ready after 20s; check Firefox remote debugging and login at chat.deepseek.com")

    @staticmethod
    def _reset_oversized_deepseek_sessions() -> None:
        """Prune the session index when it grows beyond the size limit.

        Instead of wiping everything (which makes DeepSeek forget the current
        conversation), keep the most-recently-updated sessions so the active
        task can continue.  Older sessions are discarded to stay under the
        size cap.
        """
        try:
            size = DEEPSEEK_SESSIONS_FILE.stat().st_size
        except FileNotFoundError:
            return
        if size <= DEEPSEEK_MAX_SESSIONS_BYTES:
            return

        # Try to prune rather than wipe so the current session survives.
        temporary = DEEPSEEK_SESSIONS_FILE.with_name(
            f"{DEEPSEEK_SESSIONS_FILE.name}.{os.getpid()}.reset"
        )
        try:
            try:
                raw = DEEPSEEK_SESSIONS_FILE.read_text(encoding="utf-8")
                parsed = json.loads(raw)
            except Exception:
                parsed = {}

            sessions: dict[str, Any] = parsed.get("sessions") or {}
            convs: dict[str, Any] = parsed.get("convs") or {}

            # Sort sessions by updatedAt descending and keep the 10 most recent.
            KEEP = 10
            sorted_ids = sorted(
                sessions,
                key=lambda sid: sessions[sid].get("updatedAt", 0) if isinstance(sessions[sid], dict) else 0,
                reverse=True,
            )
            kept_ids = set(sorted_ids[:KEEP])
            pruned_sessions = {sid: sessions[sid] for sid in kept_ids}
            # Rebuild convs to only reference kept sessions.
            pruned_convs = {k: v for k, v in convs.items() if v in kept_ids}
            payload = json.dumps({"sessions": pruned_sessions, "convs": pruned_convs}, ensure_ascii=False, separators=(",", ":"))
            temporary.write_text(payload + "\n", encoding="utf-8")
            temporary.chmod(0o600)
            temporary.replace(DEEPSEEK_SESSIONS_FILE)
            new_size = DEEPSEEK_SESSIONS_FILE.stat().st_size
        except OSError as exc:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            raise RuntimeError(
                f"Unable to reset oversized DeepSeek session index: {exc}"
            ) from exc

        print(
            f"[shim] Pruned DeepSeek session index: "
            f"{size} -> {new_size} bytes (kept {len(pruned_sessions)}/{len(sessions)} sessions)",
            flush=True,
        )

    async def _stop_deepseek_service(self) -> None:
        process = self._deepseek_process
        self._deepseek_process = None
        if process is not None and process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(process.wait(), timeout=12)
            except asyncio.TimeoutError:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await process.wait()
            print(f"[shim] DeepSeek Web API stopped after request pid={process.pid}", flush=True)
        if self._deepseek_log_handle is not None:
            self._deepseek_log_handle.close()
            self._deepseek_log_handle = None
        if process is not None and not self._firefox:
            await self._stop_deepseek_chrome()

    @staticmethod
    def _managed_deepseek_chrome_pid() -> int | None:
        lock_path = DEEPSEEK_CHROME_PROFILE / "SingletonLock"
        try:
            lock_target = os.readlink(lock_path)
            pid = int(lock_target.rsplit("-", 1)[-1])
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
        except (FileNotFoundError, OSError, ValueError):
            return None
        expected_profile = f"--user-data-dir={DEEPSEEK_CHROME_PROFILE}".encode()
        if b"chrome" not in cmdline.lower() or expected_profile not in cmdline:
            return None
        return pid

    async def _stop_deepseek_chrome(self) -> None:
        pid = self._managed_deepseek_chrome_pid()
        if pid is not None:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            else:
                for _ in range(30):
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        break
                    await asyncio.sleep(0.1)
                else:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            print(f"[shim] DeepSeek managed Chrome stopped pid={pid}", flush=True)

        try:
            DEEPSEEK_CDP_FILE.unlink()
        except FileNotFoundError:
            pass
        if pid is None or not Path(f"/proc/{pid}").exists():
            for name in ("SingletonLock", "SingletonCookie", "SingletonSocket"):
                try:
                    (DEEPSEEK_CHROME_PROFILE / name).unlink()
                except FileNotFoundError:
                    pass

    async def _acquire_deepseek_service(self) -> None:
        async with self._deepseek_lock:
            self._ds.check()
            # Cancel any pending idle-stop timer
            if self._deepseek_idle_handle is not None:
                self._deepseek_idle_handle.cancel()
                self._deepseek_idle_handle = None
            if self._deepseek_users == 0:
                try:
                    await self._start_deepseek_service()
                except (web.HTTPForbidden, web.HTTPServiceUnavailable):
                    raise
                except Exception:
                    self._ds.notice("adapter_failed")
                    raise
                self._ds.observe("present")
                self._ds.notice(None)
            self._deepseek_users += 1

    async def _release_deepseek_service(self) -> None:
        async with self._deepseek_lock:
            self._deepseek_users = max(0, self._deepseek_users - 1)
            if self._deepseek_users == 0:
                if self._ds.block:
                    await self._stop_deepseek_service()
                    return
                # Schedule stop after idle timeout instead of stopping immediately
                self._deepseek_idle_handle = asyncio.get_event_loop().call_later(
                    self._deepseek_idle_seconds, lambda: asyncio.ensure_future(self._idle_stop_deepseek())
                )

    async def _idle_stop_deepseek(self) -> None:
        async with self._deepseek_lock:
            if self._deepseek_users == 0:
                await self._stop_deepseek_service()

    async def picker_page(self, _request: web.Request) -> web.Response:
        return web.Response(text=_picker_html(self.picker_token), content_type="text/html")

    async def api_models(self, _request: web.Request) -> web.Response:
        current = _current_managed_model()
        data: list[dict[str, Any]] = []
        router_config = self._active_router()
        if router_config is not None:
            data.append(
                {
                    "slug": router_config.slug,
                    "display_name": router_config.display_name,
                    "provider": "auto",
                    "active": current == router_config.slug,
                }
            )
        if chatgpt_passthrough_available():
            for slug, display_name in chatgpt_passthrough_display_names().items():
                data.append(
                    {
                        "slug": slug,
                        "display_name": display_name,
                        "provider": "chatgpt",
                        "active": current == slug,
                    }
                )
        if cursor_passthrough_available():
            for slug, display_name in cursor_passthrough_display_names().items():
                data.append(
                    {
                        "slug": slug,
                        "display_name": display_name,
                        "provider": "cursor",
                        "active": current == slug,
                    }
                )
        for m in usable_byok_models(self.settings.load()):
            data.append(
                {
                    "slug": m.slug,
                    "display_name": m.display_name,
                    "provider": m.provider,
                    "active": current == m.slug,
                }
            )
        return web.json_response(data)

    def _valid_picker_token(self, request: web.Request) -> bool:
        token = request.headers.get(PICKER_TOKEN_HEADER, "")
        return secrets.compare_digest(token, self.picker_token)

    async def switch_model(self, request: web.Request) -> web.Response:
        if not self._valid_picker_token(request):
            return web.json_response({"error": "forbidden"}, status=403)
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "invalid JSON body"}, status=400)
        slug = str(body.get("slug") or "").strip()
        if not slug:
            return web.json_response({"error": "slug is required"}, status=400)
        models = usable_byok_models(self.settings.load())
        valid = {m.slug for m in models}
        display_for: dict[str, str] = {m.slug: m.display_name for m in models}
        router_config = self._active_router()
        if router_config is not None:
            valid.add(router_config.slug)
            display_for[router_config.slug] = router_config.display_name
        if chatgpt_passthrough_available():
            valid.update(chatgpt_passthrough_slugs())
            display_for.update(chatgpt_passthrough_display_names())
        if cursor_passthrough_available():
            valid.update(cursor_passthrough_display_names())
            display_for.update(cursor_passthrough_display_names())
        if slug not in valid:
            return web.json_response({"error": f"unknown model: {slug}"}, status=404)
        _set_active_model(slug, display_for.get(slug, slug))
        restart = bool(body.get("restart_codex"))
        if restart:
            _restart_codex_app()
        return web.json_response({"ok": True, "model": slug, "restarted": restart})

    async def health(self, _request: web.Request) -> web.Response:
        models = usable_byok_models(self.settings.load())
        chatgpt_ok = chatgpt_passthrough_available()
        cursor_ok = cursor_passthrough_available()
        passthrough_count = len(chatgpt_passthrough_slugs()) if chatgpt_ok else 0
        if cursor_ok:
            passthrough_count += len(cursor_passthrough_display_names())
        count = len(models) + passthrough_count
        return web.json_response(
            {
                "ok": True,
                "models": count,
                "chatgpt_passthrough": chatgpt_ok,
                "cursor_passthrough": cursor_ok,
                "auto_router": self._active_router() is not None,
            }
        )

    async def models(self, _request: web.Request) -> web.Response:
        now = int(time.time())
        data: list[dict[str, Any]] = []
        router_config = self._active_router()
        if router_config is not None:
            data.append(router_module.router_models_entry(router_config, now))
        if chatgpt_passthrough_available():
            data.extend(
                {"id": slug, "object": "model", "created": now, "owned_by": "chatgpt"}
                for slug in sorted(chatgpt_passthrough_slugs())
            )
        if cursor_passthrough_available():
            data.extend(
                {
                    "id": slug,
                    "object": "model",
                    "created": now,
                    "owned_by": "cursor",
                }
                for slug in sorted(cursor_passthrough_display_names())
            )
        data.extend({"id": model.slug, "object": "model", "created": now, "owned_by": "codex-shim"} for model in usable_byok_models(self.settings.load()))
        return web.json_response({"object": "list", "data": data})

    async def chat_completions(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        body = await self._maybe_apply_auto_router(body)
        route = self._route(body)
        if route.is_openai_chat:
            forwarded = dict(body)
            forwarded["model"] = route.model
            if "messages" in forwarded:
                forwarded["messages"] = _normalize_roles(forwarded["messages"])
            return await self._post_openai_chat(request, route, forwarded, as_responses=False)
        if route.is_anthropic:
            forwarded = chat_to_anthropic(body, route.model, route.max_output_tokens)
            return await self._post_anthropic(request, route, forwarded, as_responses=False)
        if route.is_bedrock:
            forwarded = chat_to_anthropic(body, route.model, route.max_output_tokens)
            return await self._post_bedrock(request, route, forwarded, as_responses=False)
        raise web.HTTPBadGateway(text=f"Unsupported model provider: {route.provider}")

    async def anthropic_messages(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        route = self._route(body)
        if route.is_openai_chat:
            forwarded = anthropic_messages_to_chat(body, route.model, route.max_output_tokens)
            return await self._post_openai_chat_as_anthropic(request, route, forwarded)
        if route.is_anthropic:
            forwarded = dict(body)
            forwarded["model"] = route.model
            return await self._post_anthropic_messages(request, route, forwarded)
        raise web.HTTPBadGateway(text=f"Unsupported model provider: {route.provider}")

    async def responses(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        _log_incoming_request("/v1/responses", body)
        print(f"[DEBUG] responses() called, model={body.get('model')}, session_id={request.headers.get('session_id','')}", flush=True)
        body, explicit_platform = self._request_platform(request, body)
        platform = await self._select_ready_platform(request, explicit_platform, body)
        if gemini_firefox.is_web(platform):
            return await self._web_turn(request, body, platform)
        if chatgpt_firefox.is_web(platform):
            return await self._chatgpt_web_turn(request, body, platform)
        if platform not in DEEPSEEK_ROUTES and not _is_gemini(platform):
            body = await self._maybe_apply_auto_router(body)
        body = self._normalize_explicit_platform_model(body, platform, self.settings)
        body = _compact_responses_tool_outputs(body)
        if platform:
            print(f"[shim] Platform prefix detected: [{platform}]", flush=True)
            if platform in DEEPSEEK_ROUTES:
                self._check_deepseek_transport()
                if not self._ds_transport and not _deepseek_available():
                    raise web.HTTPServiceUnavailable(
                        text=f"DeepSeek is not available; explicit [{platform}] requests will not switch models"
                    )
                body["model"] = DEEPSEEK_ROUTES[platform]
                return await self._deepseek_passthrough(request, body, "/v1/responses")
            elif platform in BEDROCK_OPUS_PLATFORMS:
                bedrock_model_id, bedrock_source_tag = BEDROCK_OPUS_PLATFORMS[platform]
                route = self._route_bedrock_opus(bedrock_model_id)
                if route is not None:
                    forwarded = responses_to_anthropic(body, route.model, route.max_output_tokens)
                    claude_tool_count = _add_claude_execution_guidance_anthropic(forwarded, body)
                    if claude_tool_count >= CLAUDE_LOOP_BREAK_TOOL_THRESHOLD:
                        print(
                            f"[shim] Claude loop breaker injected after {claude_tool_count} tool calls",
                            flush=True,
                        )
                    return await self._post_bedrock(
                        request, route, forwarded, as_responses=True,
                        source_tag=bedrock_source_tag,
                    )
                else:
                    raise web.HTTPServiceUnavailable(
                        text=f"No Bedrock model configured for [{platform}]; add it to models.json with provider=bedrock"
                    )
            elif platform == "kimi":
                return await self._kimi_passthrough(request, body)
            elif platform == "kimi-k3":
                return await self._kimi_api_passthrough(
                    request, body, model=KIMI_MODEL_K3, source_tag="[kimi-k3]"
                )
            elif platform == "kimi-k2.7":
                return await self._kimi_api_passthrough(request, body)
            elif platform in {"grok", "grok-build"}:
                return await self._grok_passthrough(request, body)
            elif platform == "grok-4.6":
                return await self._xai_passthrough(request, body)
            elif (
                platform == "chatgpt"
                or str(platform).startswith("chatgpt-")
                or (
                    str(platform).startswith("gpt-")
                    and self._workbuddy_model(str(platform)) is None
                )
            ):
                if chatgpt_passthrough_available():
                    model = _chatgpt_platform_upstream_model(platform) or CHATGPT_MODEL_SLUG
                    body = dict(body)
                    body["model"] = model
                    return await self._chatgpt_passthrough(
                        request,
                        body,
                        upstream_model=chatgpt_upstream_model(model),
                    )
                else:
                    raise web.HTTPServiceUnavailable(
                        text=f"ChatGPT passthrough unavailable; explicit [{platform}] requests will not be rerouted"
                    )
            elif _is_gemini(platform):
                return await self._gemini_passthrough(request, body, platform)
            elif platform in {"claud", "claude", "kiro", *CLAUDE_PREFIX_MODELS}:
                pass
            elif (
                platform.startswith(("workbuddy-", "local-"))
                or self._workbuddy_model(str(platform)) is not None
            ):
                pass
            else:
                print(
                    f"[shim] Unknown platform [{platform}], using default Claude gateway",
                    flush=True,
                )

        model = str(body.get("model") or "")
        configured_model_route = self.settings.by_slug_or_model(model)
        explicit_claude_platform = platform in {"claud", "claude", "kiro", *CLAUDE_PREFIX_MODELS}
        if explicit_claude_platform:
            print("[shim] Routing request to default Claude gateway", flush=True)
            claude_kwargs = {}
            if platform in CLAUDE_PREFIX_MODELS:
                claude_kwargs["upstream_model_override"] = CLAUDE_PREFIX_MODELS[platform]
            claude_result = await self._claude_gateway_fallback(
                request,
                body,
                response_model_override=_configured_claude_gateway_model(),
                **claude_kwargs,
            )
            if claude_result is not None:
                return claude_result
            raise web.HTTPBadGateway(text="Claude gateway on port 8901 is unavailable")

        if (
            is_chatgpt_passthrough_slug(model)
            and configured_model_route is None
            and not explicit_claude_platform
        ):
            if chatgpt_passthrough_available():
                body = dict(body)
                body["model"] = model
                return await self._chatgpt_passthrough(
                    request,
                    body,
                    upstream_model=chatgpt_upstream_model(model),
                )
            print("[shim] ⚠️  ChatGPT slug requested but unavailable, falling back to Claude", flush=True)

        if configured_model_route is not None or not is_chatgpt_passthrough_slug(model):
            if is_cursor_passthrough_slug(model):
                return await self._cursor_passthrough(
                    request,
                    body,
                    response_model_override=model,
                    upstream_model=cursor_upstream_model(model),
                )
            if self._needs_image_gen(body) or self._needs_image_followup(body):
                return await self._chatgpt_passthrough(request, body, response_model_override=model)
            route = configured_model_route or self._route(body)
            if route.is_openai_chat:
                forwarded = responses_to_chat(body, route.model)
                if route.slug.startswith("workbuddy-"):
                    repair_stats = _repair_claude_tool_rounds(forwarded)
                    if (
                        repair_stats["dropped_calls"]
                        or repair_stats["dropped_results"]
                        or repair_stats["moved_results"]
                    ):
                        print(
                            "[shim] WorkBuddy tool rounds repaired: "
                            f"{repair_stats}",
                            flush=True,
                        )
                    repeated_tool, repeat_count = (
                        _claude_current_turn_repeated_tool_call(body)
                    )
                    if repeat_count >= CLAUDE_REPEAT_TOOL_CALL_THRESHOLD:
                        forwarded["tools"] = []
                        forwarded["messages"].insert(
                            0,
                            {
                                "role": "system",
                                "content": CLAUDE_REPEAT_TOOL_RULES.format(
                                    tool_name=repeated_tool,
                                    repeat_count=repeat_count,
                                ),
                            },
                        )
                return await self._post_openai_chat(request, route, forwarded, as_responses=True)
            if route.is_anthropic:
                forwarded = responses_to_anthropic(body, route.model, route.max_output_tokens)
                claude_tool_count = _add_claude_execution_guidance_anthropic(forwarded, body)
                if claude_tool_count >= CLAUDE_LOOP_BREAK_TOOL_THRESHOLD:
                    print(
                        f"[shim] Claude loop breaker injected after {claude_tool_count} tool calls",
                        flush=True,
                    )
                return await self._post_anthropic(request, route, forwarded, as_responses=True)
            if route.is_bedrock:
                forwarded = responses_to_anthropic(body, route.model, route.max_output_tokens)
                claude_tool_count = _add_claude_execution_guidance_anthropic(forwarded, body)
                if claude_tool_count >= CLAUDE_LOOP_BREAK_TOOL_THRESHOLD:
                    print(
                        f"[shim] Claude loop breaker injected after {claude_tool_count} tool calls",
                        flush=True,
                    )
                return await self._post_bedrock(request, route, forwarded, as_responses=True)
            raise web.HTTPBadGateway(text=f"Unsupported model provider: {route.provider}")

        # ChatGPT passthrough unavailable uses the local Claude gateway
        # fallback. Explicit Claude/Kiro already returned above.
        print("[shim] Routing request to default Claude gateway", flush=True)
        claude_result = await self._claude_gateway_fallback(
            request,
            body,
            response_model_override=_configured_claude_gateway_model(),
        )
        if claude_result is not None:
            return claude_result
        raise web.HTTPBadGateway(text="Claude gateway on port 8901 is unavailable")

    async def responses_compact(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        _log_incoming_request("/v1/responses/compact", body)
        body, explicit_platform = self._request_platform(request, body)
        platform = await self._select_ready_platform(request, explicit_platform, body)
        if gemini_firefox.is_web(platform):
            raise web.HTTPBadRequest(text='Gemini Web does not support compaction')
        if chatgpt_firefox.is_web(platform):
            raise web.HTTPBadRequest(text='ChatGPT Web does not support compaction')
        if platform in DEEPSEEK_ROUTES:
            compact_body = _compact_request_body(body, DEEPSEEK_ROUTES[platform])
            response = await self._deepseek_passthrough(request, compact_body, "/v1/responses")
            return await _as_compact_response(response, platform)
        body = await self._maybe_apply_auto_router(body)
        body = self._normalize_explicit_platform_model(body, platform, self.settings)
        configured_platform_route = self._workbuddy_model(str(platform)) if platform else None
        if (
            platform == "chatgpt"
            or str(platform).startswith("chatgpt-")
            or (str(platform).startswith("gpt-") and configured_platform_route is None)
        ) and chatgpt_passthrough_available():
            model = _chatgpt_platform_upstream_model(platform) or CHATGPT_MODEL_SLUG
            body = dict(body)
            body["model"] = model
            upstream = chatgpt_upstream_model(model)
            return await self._chatgpt_compact_passthrough(request, body, upstream_model=upstream)
        if (
            platform == "chatgpt"
            or str(platform).startswith("chatgpt-")
            or (str(platform).startswith("gpt-") and configured_platform_route is None)
        ):
            raise web.HTTPServiceUnavailable(
                text=f"ChatGPT passthrough unavailable; explicit [{platform}] compact requests will not be rerouted"
            )
        elif platform in BEDROCK_OPUS_PLATFORMS:
            bedrock_model_id, bedrock_source_tag = BEDROCK_OPUS_PLATFORMS[platform]
            route = self._route_bedrock_opus(bedrock_model_id)
            if route is not None:
                compact_body = _compact_request_body(body, route.model)
                forwarded = responses_to_anthropic(compact_body, route.model, route.max_output_tokens)
                _add_claude_execution_guidance_anthropic(forwarded, compact_body)
                forwarded["stream"] = False
                response = await self._post_bedrock(
                    request, route, forwarded, as_responses=True,
                    source_tag=bedrock_source_tag,
                )
                return await _as_compact_response(
                    response,
                    route.slug,
                    usage_transform=lambda usage, charge_key: self._attach_usage_cost(
                        request,
                        usage,
                        model_name=route.model,
                        provider=route.provider,
                        raw=route.raw,
                        charge_key=charge_key,
                    ) or usage,
                )
            else:
                raise web.HTTPServiceUnavailable(
                    text=f"No Bedrock model configured for [{platform}]; add it to models.json with provider=bedrock"
                )
        model = str(body.get("model") or "")
        if _is_gemini(platform):
            route = self._gemini_route(platform)
            compact_body = _compact_request_body(body, route.model)
            forwarded = responses_to_chat(compact_body, route.model)
            forwarded["stream"] = False
            response = await self._post_openai_chat(request, route, forwarded, as_responses=True)
            return await _as_compact_response(response, route.slug)
        if platform in {"claud", "claude", "kiro"}:
            print("[shim] Compact request using default Claude gateway", flush=True)
            compact_body = _compact_request_body(body, _configured_claude_gateway_model())
            return await self._claude_gateway_compact(
                request,
                compact_body,
                response_model_override=_configured_claude_gateway_model(),
            )
        configured_model_route = self._workbuddy_model(model)
        if configured_model_route is not None or not is_chatgpt_passthrough_slug(model):
            if is_cursor_passthrough_slug(model):
                compact_body = dict(body)
                compact_body["input"] = body.get("input") or []
                compact_body["instructions"] = (
                    f"{body.get('instructions') or ''}\n\nSummarize the conversation above into a compact "
                    "context window suitable for continuing the task."
                ).strip()
                return await self._cursor_passthrough(
                    request,
                    compact_body,
                    response_model_override=model,
                    upstream_model=cursor_upstream_model(model),
                    force_non_stream=True,
                )
            route = configured_model_route or self._route(body)
            compact_body = _compact_request_body(body, route.model)
            if route.is_openai_chat:
                forwarded = responses_to_chat(compact_body, route.model)
                forwarded["stream"] = False
                response = await self._post_openai_chat(request, route, forwarded, as_responses=True)
                return await _as_compact_response(
                    response,
                    route.slug,
                    usage_transform=lambda usage, charge_key: self._attach_usage_cost(
                        request,
                        usage,
                        model_name=route.model,
                        provider=route.provider,
                        raw=route.raw,
                        charge_key=charge_key,
                    ) or usage,
                )
            if route.is_anthropic:
                forwarded = responses_to_anthropic(compact_body, route.model, route.max_output_tokens)
                _add_claude_execution_guidance_anthropic(forwarded, compact_body)
                forwarded["stream"] = False
                response = await self._post_anthropic(request, route, forwarded, as_responses=True)
                return await _as_compact_response(
                    response,
                    route.slug,
                    usage_transform=lambda usage, charge_key: self._attach_usage_cost(
                        request,
                        usage,
                        model_name=route.model,
                        provider=route.provider,
                        raw=route.raw,
                        charge_key=charge_key,
                    ) or usage,
                )
            if route.is_bedrock:
                forwarded = responses_to_anthropic(compact_body, route.model, route.max_output_tokens)
                _add_claude_execution_guidance_anthropic(forwarded, compact_body)
                forwarded["stream"] = False
                response = await self._post_bedrock(request, route, forwarded, as_responses=True)
                return await _as_compact_response(
                    response,
                    route.slug,
                    usage_transform=lambda usage, charge_key: self._attach_usage_cost(
                        request,
                        usage,
                        model_name=route.model,
                        provider=route.provider,
                        raw=route.raw,
                        charge_key=charge_key,
                    ) or usage,
                )
            raise web.HTTPBadGateway(text=f"Unsupported model provider: {route.provider}")
        return await self._claude_gateway_compact(body)

    async def _claude_gateway_compact(self, body: dict[str, Any]) -> web.Response:
        """Compact context through the default Kiro/Claude gateway."""
        claude_url = os.environ.get(
            "CLAUDE_GATEWAY_URL",
            DEFAULT_CLAUDE_GATEWAY_URL,
        ).strip()
        claude_key = os.environ.get(
            "CLAUDE_GATEWAY_API_KEY",
            os.environ.get("CODEX_SHIM_FALLBACK_KEY", "my-super-secret-password-123"),
        )
        claude_model = os.environ.get(
            "CLAUDE_GATEWAY_MODEL",
            DEFAULT_CLAUDE_GATEWAY_MODEL,
        ).strip()
        compact_body = _compact_request_body(body, claude_model)
        chat_body = responses_to_chat(compact_body, claude_model)
        chat_body["stream"] = False
        headers = {
            "Authorization": f"Bearer {claude_key}",
            "Content-Type": "application/json",
        }
        session = await self._get_session()
        try:
            import asyncio

            upstream = await asyncio.wait_for(
                session.post(claude_url, json=chat_body, headers=headers),
                timeout=90,
            )
        except Exception as exc:
            raise web.HTTPBadGateway(text=f"Claude compact request failed: {exc}") from exc
        try:
            if upstream.status >= 400:
                error_text = await upstream.text()
                raise web.HTTPBadGateway(
                    text=f"Claude compact request returned {upstream.status}: {error_text[:200]}"
                )
            payload = await upstream.json(content_type=None)
        finally:
            upstream.release()
        response_payload = chat_completion_to_response(
            payload,
            claude_model,
            _build_tool_types(compact_body),
        )
        summary = _compact_summary_from_output(response_payload.get("output"))
        return web.json_response(
            _compact_response_payload(
                claude_model,
                summary,
                response_payload.get("usage"),
            )
        )

    def _needs_image_gen(self, body: dict[str, Any]) -> bool:
        tools = body.get("tools") or []
        image_tool_names: set[str] = set()
        non_image_tool_count = 0
        for tool in tools:
            if not isinstance(tool, dict):
                non_image_tool_count += 1
                continue
            tool_type = str(tool.get("type") or "")
            fn = tool.get("function") or tool.get("name") or {}
            name = fn.get("name") if isinstance(fn, dict) else fn
            normalized = f"{tool_type} {name or ''}".lower()
            is_image_tool = tool_type in {"image_generation", "image_gen"} or ("image" in normalized and "gen" in normalized)
            if is_image_tool:
                image_tool_names.add(str(name or tool_type))
            else:
                non_image_tool_count += 1
        if not image_tool_names:
            return False

        tool_choice = body.get("tool_choice")
        if isinstance(tool_choice, str):
            if any(name.lower() in tool_choice.lower() for name in image_tool_names):
                return True
        elif isinstance(tool_choice, dict):
            fn = tool_choice.get("function") or {}
            choice_name = str(tool_choice.get("name") or (fn.get("name") if isinstance(fn, dict) else "") or tool_choice.get("type") or "").lower()
            if any(name.lower() in choice_name for name in image_tool_names):
                return True

        if non_image_tool_count == 0:
            return True

        latest = self._latest_user_text(body).lower()
        if not latest:
            return False
        image_intent_markers = (
            "@image",
            "imagegen",
            "image gen",
            "image_gen",
            "generate image",
            "generate an image",
            "generate a picture",
            "generate a photo",
            "generate an illustration",
            "create image",
            "create an image",
            "create a picture",
            "create a photo",
            "draw image",
            "draw an image",
            "make image",
            "make an image",
            "render image",
        )
        if any(marker in latest for marker in image_intent_markers):
            return True
        code_words = {"code", "component", "react", "tsx", "jsx", "html", "css", "svg", "file"}
        latest_words = {"".join(ch for ch in word if ch.isalnum()) for word in latest.split()}
        if latest_words & code_words:
            return False
        creative_objects = ("icon", "logo", "wallpaper", "poster", "banner", "avatar")
        creative_verbs = ("generate", "create", "draw", "design", "make", "render")
        return any(verb in latest for verb in creative_verbs) and any(obj in latest for obj in creative_objects)

    def _needs_image_followup(self, body: dict[str, Any]) -> bool:
        if not self._has_image_generation_history(body):
            return False
        latest = self._latest_user_text(body).lower()
        if not latest:
            return False
        direct_image_refs = ("image", "picture", "photo", "icon", "logo", "illustration")
        followup_actions = (
            "inspect",
            "look at",
            "view",
            "describe",
            "what do you see",
            "analyze",
            "modify",
            "edit",
            "change",
            "improve",
            "enhance",
            "upscale",
            "variation",
            "use",
            "based on",
            "same",
        )
        if any(ref in latest for ref in direct_image_refs) and any(action in latest for action in followup_actions):
            return True
        pronoun_followups = (
            "inspect it",
            "look at it",
            "view it",
            "describe it",
            "analyze it",
            "modify it",
            "edit it",
            "change it",
            "improve it",
            "enhance it",
            "upscale it",
            "make it brighter",
            "make it darker",
            "make it more",
            "use it",
            "based on it",
        )
        return any(marker in latest for marker in pronoun_followups)

    def _has_image_generation_history(self, body: dict[str, Any]) -> bool:
        inputs = body.get("input") or []
        if not isinstance(inputs, list):
            return False
        return any(isinstance(item, dict) and item.get("type") == "image_generation_call" for item in inputs)

    def _latest_user_text(self, body: dict[str, Any]) -> str:
        inputs = body.get("input") or []
        if isinstance(inputs, str):
            return inputs
        if not isinstance(inputs, list):
            return ""
        for item in reversed(inputs):
            if isinstance(item, str):
                return item
            if not isinstance(item, dict):
                continue
            if item.get("role") == "user":
                text = self._content_to_debug_text(item.get("content"))
                if text:
                    return text
            elif item.get("type") in {"input_text", "text"}:
                text = self._content_to_debug_text(item)
                if text:
                    return text
        return ""

    def _content_to_debug_text(self, content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict):
                    parts.append(str(part.get("text") or part.get("content") or ""))
                else:
                    parts.append(str(part))
            return "\n".join(part for part in parts if part)
        if isinstance(content, dict):
            return str(content.get("text") or content.get("content") or "")
        return str(content)

    async def _chatgpt_passthrough(
        self,
        request: web.Request,
        body: dict[str, Any],
        response_model_override: str | None = None,
        upstream_model: str | None = None,
    ) -> web.StreamResponse:
        """Forward a Responses request to chatgpt.com using the user's Codex auth.

        Lets the picker expose OpenAI GPT models (ChatGPT subscription) as
        first-class models alongside configured BYOK entries.
        """
        session = await self._get_session()
        access_token, account_id = await self._chatgpt_auth_tokens(session)
        forwarded = _sanitize_chatgpt_passthrough_body(body)
        requested_model = str(forwarded.get("model") or CHATGPT_MODEL_SLUG)
        original_client_model = (
            upstream_model
            or (
                chatgpt_upstream_model(requested_model)
                if is_chatgpt_passthrough_slug(requested_model)
                else CHATGPT_MODEL_SLUG
            )
        )
        forwarded["model"] = original_client_model
        reasoning = forwarded.get("reasoning")
        if not isinstance(reasoning, dict):
            forwarded["reasoning"] = {"effort": "medium"}
        elif not reasoning.get("effort"):
            reasoning["effort"] = "medium"
        # ChatGPT /codex/responses requires input to be a list
        if isinstance(forwarded.get("input"), str):
            forwarded["input"] = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": forwarded["input"]}]}]
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if forwarded.get("stream") else "application/json",
            "OpenAI-Beta": "responses=2026-02-06",
            "originator": "codex_cli_rs",
            "chatgpt-account-id": account_id,
            "session_id": request.headers.get("session_id", ""),
        }
        url = "https://chatgpt.com/backend-api/codex/responses"
        import asyncio as _asyncio
        from aiohttp import ClientConnectorError, ServerDisconnectedError, ClientOSError
        import os
        FALLBACK_TIMEOUT = int(os.environ.get("CODEX_SHIM_FALLBACK_TIMEOUT", "60"))
        STREAM_EVENT_TIMEOUT = int(
            os.environ.get("CODEX_SHIM_STREAM_EVENT_TIMEOUT", "300")
        )
        response = _sse_response()
        await response.prepare(request)
        await _safe_write(response, b": codex-shim connected\n\n")

        failure_detail = "Explicit ChatGPT model failed; provider fallback is disabled"

        async def fail_explicit_model(_message: str) -> web.StreamResponse:
            failed = {
                "type": "response.failed",
                "response": {
                    "id": f"resp_error_{uuid.uuid4().hex[:24]}",
                    "object": "response",
                    "created_at": int(time.time()),
                    "completed_at": int(time.time()),
                    "status": "failed",
                    "model": response_model_override or original_client_model,
                    "error": {
                        "code": "explicit_model_failed",
                        "message": failure_detail,
                    },
                    "incomplete_details": None,
                    "output": [],
                    "usage": normalize_responses_usage(
                        {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
                    ),
                },
            }
            await _write_sse(response, failed)
            await _safe_write(response, b"data: [DONE]\n\n")
            try:
                await response.write_eof()
            except Exception:
                pass
            return response

        # Honor an explicitly selected ChatGPT model first. The configured
        # default remains a capacity fallback for compatible requests.
        # Fallback models will be added dynamically if "at capacity" error is detected
        models_to_try = [original_client_model]
        # Only add the default model as a capacity fallback when the caller did
        # NOT explicitly pin a model (upstream_model is None).  When the user
        # specifies e.g. [chatgpt-5.4], we must NOT silently fall back to 5.6.
        if CHATGPT_MODEL_SLUG != original_client_model and upstream_model is None:
            models_to_try.append(CHATGPT_MODEL_SLUG)
        capacity_fallbacks_added = False

        timed_out = False
        model_idx = 0
        history_retries = 0
        auth_refresh_attempted = False
        try_model = models_to_try[0]  # Initialize for type checker
        while model_idx < len(models_to_try):
            try_model = models_to_try[model_idx]
            forwarded["model"] = try_model
            t0 = time.time()
            max_retries = 5
            model_failed = False
            upstream = None
            for attempt in range(max_retries):
                try:
                    upstream = await _await_with_sse_heartbeats(
                        session.post(url, json=forwarded, headers=headers),
                        response,
                        timeout=STREAM_EVENT_TIMEOUT,
                    )
                except _asyncio.TimeoutError:
                    elapsed = time.time() - t0
                    print(f"\n{'='*60}", flush=True)
                    print(f"[shim] ⚠️  ChatGPT TIMEOUT ({try_model}) after {elapsed:.1f}s", flush=True)
                    print(f"{'='*60}\n", flush=True)
                    model_failed = True
                    break
                except (ClientConnectorError, ServerDisconnectedError, ClientOSError, ConnectionResetError) as e:
                    if attempt < max_retries - 1:
                        print(f"[shim] connection error, resetting session (attempt {attempt+1}): {e}", flush=True)
                        session = await self._reset_session()
                        await _asyncio.sleep(1)
                        t0 = time.time()
                        continue
                    model_failed = True
                    break
                t1 = time.time()
                print(f"[shim] POST /codex/responses status={upstream.status} elapsed={t1-t0:.2f}s attempt={attempt+1} model={try_model}", flush=True)
                if upstream.status == 401 and not auth_refresh_attempted:
                    auth_refresh_attempted = True
                    rejected_token = access_token
                    await upstream.text()
                    try:
                        access_token, account_id = await self._chatgpt_auth_tokens(
                            session,
                            force_refresh=True,
                            rejected_access_token=rejected_token,
                        )
                    except web.HTTPUnauthorized as exc:
                        print(f"[shim] ChatGPT auth refresh unavailable: {exc.text}", flush=True)
                        model_failed = True
                        break
                    headers["Authorization"] = f"Bearer {access_token}"
                    headers["chatgpt-account-id"] = account_id
                    print("[shim] Retrying ChatGPT request after OAuth refresh", flush=True)
                    t0 = time.time()
                    continue
                if upstream.status in (429, 503, 529):
                    body_text = await upstream.text()
                    # usage_limit_reached is a hard limit for this model
                    if "usage_limit_reached" in body_text:
                        print(f"\n{'='*60}", flush=True)
                        print(f"[shim] ⚠️  ChatGPT USAGE LIMIT REACHED for {try_model}", flush=True)
                        print(f"{'='*60}\n", flush=True)
                        model_failed = True
                        break
                    if attempt < max_retries - 1:
                        wait = 2 ** attempt + 1
                        print(f"[shim] retrying in {wait}s: {body_text[:200]}", flush=True)
                        await _asyncio.sleep(wait)
                        t0 = time.time()
                        continue
                    # Last attempt still rate-limited
                    print(f"\n{'='*60}", flush=True)
                    print(f"[shim] ⚠️  ChatGPT RATE-LIMITED after {max_retries} attempts for {try_model}", flush=True)
                    print(f"{'='*60}\n", flush=True)
                    model_failed = True
                    break
                if upstream.status >= 400:
                    err_text = await upstream.text()
                    if upstream.status == 400 and history_retries < 2 and attempt + 1 < max_retries:
                        repaired = _recover_encrypted_history(
                            forwarded, err_text, repeated=history_retries > 0)
                        if repaired is not None:
                            history_retries += 1
                            forwarded = repaired
                            print(f'[shim] Retrying same model after reasoning rejection ({history_retries}/2)', flush=True)
                            continue
                        repaired = _recover_missing_input_content(forwarded, err_text)
                        if repaired is not None:
                            history_retries += 1
                            forwarded = repaired
                            print(f'[shim] Retrying same model after missing input content ({history_retries}/2)', flush=True)
                            continue
                    if upstream.status == 400 and upstream_model is not None:
                        # Report only a validated field path, never upstream text or history.
                        missing = re.search(r"Missing required parameter: '(input\[[0-9]{1,7}\]\.content)'", err_text)
                        if missing:
                            failure_detail = (f"ChatGPT HTTP 400: missing {missing[1]}; "
                                              "provider fallback is disabled")
                    print(f"\n{'='*60}", flush=True)
                    print(f"[shim] ⚠️  ChatGPT FAILED (status {upstream.status}) for {try_model}", flush=True)
                    print(f"[shim] Error: {err_text[:150]}", flush=True)
                    print(f"{'='*60}\n", flush=True)
                    # Check for "at capacity" error and add limited fallback models (up to gpt-5.3-codex)
                    if "at capacity" in err_text.lower() and not capacity_fallbacks_added and upstream_model is None:
                        capacity_fallbacks_added = True
                        for fb_model in ("gpt-5.5", "gpt-5.4", "gpt-5.3-codex"):
                            if fb_model not in models_to_try:
                                models_to_try.append(fb_model)
                        print(f"[shim] Model at capacity, added fallbacks: {models_to_try}", flush=True)
                    # Hard error: model not supported for this account — do not silently reroute
                    elif upstream_model is not None and (
                        "not supported" in err_text.lower()
                        or "model is not supported" in err_text.lower()
                    ):
                        print(f"[shim] ⛔ Model {try_model!r} not supported for this account — raising error", flush=True)
                        _err_payload = json.dumps({
                            "type": "error",
                            "error": {"message": err_text[:300], "type": "model_not_supported"}
                        })
                        await _safe_write(response, f"data: {_err_payload}\n\n".encode("utf-8"))
                        await response.write_eof()
                        return response
                    model_failed = True
                    break
                break

            if not model_failed:
                break  # Success, proceed with streaming
            # If this model failed but there's another to try, continue loop
            model_idx += 1
            if model_idx < len(models_to_try):
                print(f"[shim] Trying next model: {models_to_try[model_idx]}", flush=True)
                continue
            if upstream_model is not None:
                print(
                    f"[shim] Explicit ChatGPT model {original_client_model} failed; "
                    "provider fallback is disabled",
                    flush=True,
                )
            else:
                print("[shim] All ChatGPT models exhausted, trying Claude gateway", flush=True)
            timed_out = True

        if timed_out:
            if upstream_model is not None:
                return await fail_explicit_model(
                    f"Explicit ChatGPT model {original_client_model} failed; provider fallback is disabled"
                )
            claude_result = await self._claude_gateway_fallback(
                request,
                body,
                response_model_override,
                prepared_response=response,
            )
            if claude_result is not None:
                return claude_result
            print(f"[shim] Claude gateway also failed, switching to OpenAI API fallback", flush=True)
            return await self._openai_api_fallback(
                request,
                body,
                response_model_override,
                prepared_response=response,
            )



        if not forwarded.get("stream"):
            payload = await upstream.json(content_type=None)
            _log_chatgpt_usage(
                "/v1/responses",
                try_model,
                False,
                payload.get("usage") if isinstance(payload, dict) else None,
            )
            _rewrite_response_model(payload, response_model_override)
            if isinstance(payload, dict):
                payload = self._attach_cost_to_responses_payload(
                    request,
                    payload,
                    model_name=str(payload.get("model") or response_model_override or original_model or ""),
                    provider="chatgpt",
                )
            return web.json_response(payload)

        # --- In-stream error detection: buffer early data before committing ---
        _STREAM_ERROR_PHRASES = (
            "high demand",
            "experiencing high demand",
            "temporarily unavailable",
            "server_error",
            "overloaded",
            "capacity",
        )

        def _stream_has_error(text: str) -> bool:
            low = text.lower()
            return any(phrase in low for phrase in _STREAM_ERROR_PHRASES)

        # Always parse ChatGPT SSE streams here so we can:
        # 1) detect early in-stream errors before committing content, and
        # 2) inject the actual ChatGPT model source tag in the assistant text.
        if True:
            # Buffer SSE lines until we see actual content or an error.
            # "high demand" errors arrive AFTER metadata events (response.created,
            # response.in_progress) but BEFORE any content delta. So we buffer
            # until we see a content delta, then commit. If we see an error first,
            # we fallback.
            buffered_lines: list[str] = []
            stream_error_detected = False
            lines_iter = _sse_lines(upstream)
            _sentinel = object()
            # Buffer up to 30 events (covers metadata + error/first-content)
            for _ in range(30):
                try:
                    line = await _await_with_sse_heartbeats(
                        anext(lines_iter, _sentinel),  # type: ignore[arg-type]
                        response,
                        timeout=FALLBACK_TIMEOUT,
                    )
                except _asyncio.TimeoutError:
                    break
                if line is _sentinel:
                    break
                buffered_lines.append(line)
                if line == "[DONE]":
                    break
                if _stream_has_error(line):
                    stream_error_detected = True
                    break
                # If we see a content delta, it means real content is flowing — safe to commit
                if '"output_text.delta"' in line or '"response.output_item.added"' in line:
                    break

            if stream_error_detected:
                upstream.release()
                error_line = buffered_lines[-1] if buffered_lines else ""
                print(f"\n{'='*60}", flush=True)
                print(f"[shim] ⚠️  ChatGPT in-stream ERROR detected for {try_model}", flush=True)
                print(f"[shim] Trigger: {error_line[:200]}", flush=True)
                print(f"{'='*60}\n", flush=True)
                # Check for "at capacity" and add fallback models
                if "at capacity" in error_line.lower() and not capacity_fallbacks_added and upstream_model is None:
                    capacity_fallbacks_added = True
                    for fb_model in ("gpt-5.5", "gpt-5.4", "gpt-5.3-codex"):
                        if fb_model not in models_to_try:
                            models_to_try.append(fb_model)
                    print(f"[shim] Model at capacity, added fallbacks: {models_to_try}", flush=True)
                # Try next model if available
                model_idx += 1
                if model_idx < len(models_to_try):
                    print(f"[shim] Trying next model: {models_to_try[model_idx]}", flush=True)
                    forwarded["model"] = models_to_try[model_idx]
                    try_model = models_to_try[model_idx]
                    # Reset and retry with new model
                    session = await self._get_session()
                    upstream = await _await_with_sse_heartbeats(
                        session.post(url, json=forwarded, headers=headers),
                        response,
                        timeout=FALLBACK_TIMEOUT,
                    )
                    if upstream.status == 200:
                        # Re-run stream buffering for new model
                        buffered_lines = []
                        stream_error_detected = False
                        lines_iter = _sse_lines(upstream)
                        for _ in range(30):
                            try:
                                line = await _await_with_sse_heartbeats(
                                    anext(lines_iter, _sentinel),  # type: ignore[arg-type]
                                    response,
                                    timeout=STREAM_EVENT_TIMEOUT,
                                )
                            except _asyncio.TimeoutError:
                                break
                            if line is _sentinel:
                                break
                            line = str(line)  # type cast for pyright
                            buffered_lines.append(line)
                            if line == "[DONE]":
                                break
                            if _stream_has_error(line):
                                stream_error_detected = True
                                break
                            if '"output_text.delta"' in line or '"response.output_item.added"' in line:
                                break
                        if stream_error_detected:
                            # Recursively handle - but for simplicity, fall through to Claude
                            upstream.release()
                            print(f"[shim] Fallback model {try_model} also had stream error, trying Claude gateway", flush=True)
                        else:
                            # Success with fallback model - continue to streaming below
                            pass
                    else:
                        print(f"[shim] Fallback model {try_model} returned status {upstream.status}", flush=True)
                        stream_error_detected = True

                if stream_error_detected:
                    if upstream_model is not None:
                        return await fail_explicit_model(
                            f"Explicit ChatGPT model {original_client_model} failed in stream; provider fallback is disabled"
                        )
                    # All models failed, try Claude gateway
                    claude_result = await self._claude_gateway_fallback(
                        request,
                        body,
                        response_model_override,
                        prepared_response=response,
                    )
                    if claude_result is not None:
                        return claude_result
                    print(f"[shim] Claude gateway also failed, switching to OpenAI API fallback", flush=True)
                    return await self._openai_api_fallback(
                        request,
                        body,
                        response_model_override,
                        prepared_response=response,
                    )

            # No error — prepare response and flush buffered lines. Guard the
            # downstream protocol: Codex retries a whole turn when an upstream
            # SSE stream closes without response.completed.
            _source_injected = False
            _source_tag = _chatgpt_source_tag(try_model)
            terminal_guard = ChatGPTPassthroughTerminalGuard(
                response_model_override or try_model,
                _source_tag,
            )
            saw_done = False
            usage_logged = False

            async def _forward_chatgpt_payload(payload: dict[str, Any]) -> None:
                nonlocal _source_injected, usage_logged
                if payload.get("type") == "response.output_text.delta" and isinstance(payload.get("delta"), str):
                    payload = dict(payload)
                    payload["delta"] = _strip_leading_source_tags(payload["delta"])
                if payload.get("type") == "response.completed":
                    response_obj = payload.get("response")
                    if not usage_logged:
                        usage_logged = True
                        _log_chatgpt_usage(
                            "/v1/responses",
                            try_model,
                            True,
                            response_obj.get("usage") if isinstance(response_obj, dict) else None,
                        )
                    if isinstance(response_obj, dict):
                        patched_response = dict(response_obj)
                        normalized_usage = normalize_responses_usage(response_obj.get("usage"))
                        if normalized_usage is not None:
                            patched_response["usage"] = normalized_usage
                        # Codex CLI 0.130 treats response.completed as in-flight
                        # when error / incomplete_details are absent.  Ensure
                        # they are always present in the forwarded payload.
                        patched_response.setdefault("error", None)
                        patched_response.setdefault("incomplete_details", None)
                        payload = dict(payload)
                        payload["response"] = patched_response
                payload = _ensure_source_tag_on_response_completed(payload, _source_tag)
                if not _source_injected and payload.get("type") == "response.output_text.delta":
                    _source_injected = True
                    source_evt = dict(payload)
                    source_evt["delta"] = f"{_source_tag} "
                    await _write_sse(response, source_evt)
                _rewrite_response_model(payload, response_model_override)
                terminal_guard.observe(payload)
                await _write_sse(response, payload)

            async def _finish_chatgpt_stream_if_needed() -> None:
                nonlocal saw_done, usage_logged
                if not terminal_guard.saw_completed:
                    print(
                        f"[shim] ChatGPT stream ended without response.completed; "
                        f"synthesizing terminal event model={try_model}",
                        flush=True,
                    )
                    if not usage_logged:
                        usage_logged = True
                        _log_chatgpt_usage(
                            "/v1/responses", try_model, True, terminal_guard.usage
                        )
                    await _write_sse(response, terminal_guard.synthetic_completed())
                if not saw_done:
                    await _safe_write(response, b"data: [DONE]\n\n")
                    saw_done = True

            try:
                stop_stream = False
                for line in buffered_lines:
                    if line == "[DONE]":
                        stop_stream = True
                        break
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        await _safe_write(response, f"data: {line}\n\n".encode())
                        continue
                    await _forward_chatgpt_payload(payload)
                if not stop_stream:
                    async for line in lines_iter:
                        if line == "[DONE]":
                            break
                        if _stream_has_error(line):
                            print(f"[shim] ⚠️  late in-stream error (already streaming): {line[:150]}", flush=True)
                        try:
                            payload = json.loads(line)
                        except json.JSONDecodeError:
                            await _safe_write(response, f"data: {line}\n\n".encode())
                            continue
                        await _forward_chatgpt_payload(payload)
                await _finish_chatgpt_stream_if_needed()
            except ClientDisconnected:
                pass
            finally:
                upstream.release()
        else:
            # Raw chunk path — buffer first chunk to detect errors
            first_chunk = b""
            try:
                first_chunk = await _asyncio.wait_for(
                    upstream.content.read(4096), timeout=10
                )
            except (_asyncio.TimeoutError, Exception):
                pass

            first_chunk_text = first_chunk.decode("utf-8", errors="replace") if first_chunk else ""
            if first_chunk and _stream_has_error(first_chunk_text):
                upstream.release()
                print(f"\n{'='*60}", flush=True)
                print(f"[shim] ⚠️  ChatGPT in-stream ERROR detected (raw) for {try_model}", flush=True)
                print(f"[shim] Trigger: {first_chunk_text[:200]}", flush=True)
                print(f"{'='*60}\n", flush=True)

                # Check for "at capacity" and try fallback models
                if "at capacity" in first_chunk_text.lower() and not capacity_fallbacks_added and upstream_model is None:
                    capacity_fallbacks_added = True
                    for fb_model in ("gpt-5.5", "gpt-5.4", "gpt-5.3-codex"):
                        if fb_model not in models_to_try:
                            models_to_try.append(fb_model)
                    print(f"[shim] Model at capacity (raw), added fallbacks: {models_to_try}", flush=True)

                # Try next model if available
                model_idx += 1
                if model_idx < len(models_to_try):
                    print(f"[shim] Trying next model (raw): {models_to_try[model_idx]}", flush=True)
                    forwarded["model"] = models_to_try[model_idx]
                    try_model = models_to_try[model_idx]
                    session = await self._get_session()
                    try:
                        upstream = await _await_with_sse_heartbeats(
                            session.post(url, json=forwarded, headers=headers),
                            response,
                            timeout=FALLBACK_TIMEOUT,
                        )
                        if upstream.status == 200:
                            first_chunk = await _asyncio.wait_for(upstream.content.read(4096), timeout=10)
                            first_chunk_text = first_chunk.decode("utf-8", errors="replace") if first_chunk else ""
                            if not _stream_has_error(first_chunk_text):
                                # Success - continue to streaming below
                                pass
                            else:
                                upstream.release()
                                print(f"[shim] Fallback model {try_model} also had error (raw), trying Claude gateway", flush=True)
                                first_chunk = b""  # Signal to fall through to Claude
                        else:
                            print(f"[shim] Fallback model {try_model} returned status {upstream.status} (raw)", flush=True)
                            first_chunk = b""
                    except Exception as e:
                        print(f"[shim] Fallback model {try_model} failed (raw): {e}", flush=True)
                        first_chunk = b""

                if not first_chunk:
                    # All models failed, try Claude gateway
                    claude_result = await self._claude_gateway_fallback(
                        request,
                        body,
                        response_model_override,
                        prepared_response=response,
                    )
                    if claude_result is not None:
                        return claude_result
                    print(f"[shim] Claude gateway also failed (raw), switching to OpenAI API fallback", flush=True)
                    return await self._openai_api_fallback(
                        request,
                        body,
                        response_model_override,
                        prepared_response=response,
                    )

            try:
                if first_chunk:
                    await _safe_write(response, first_chunk)
                chunks_iter = upstream.content.iter_chunked(4096).__aiter__()
                while True:
                    chunk = await _await_with_sse_heartbeats(
                        anext(chunks_iter, _sentinel),
                        response,
                        timeout=STREAM_EVENT_TIMEOUT,
                    )
                    if chunk is _sentinel:
                        break
                    await _safe_write(response, chunk)
            except ClientDisconnected:
                pass
            except _asyncio.TimeoutError:
                print(
                    f"[shim] ChatGPT stream idle timeout after "
                    f"{STREAM_EVENT_TIMEOUT}s model={try_model}",
                    flush=True,
                )
            finally:
                upstream.release()

        try:
            await response.write_eof()
        except Exception:
            pass
        return response


    @staticmethod
    def _is_malformed_tool_call(text: str) -> bool:
        """Detect XML-like pseudo tool calls emitted as plain model text."""
        if "</exec_calls>" in text.lower():
            return True
        if bool(
            re.search(
                r"(?:<\s*|(?m:^\s*))(?:_?calls?|tool[_-]?calls?|invoke|parameter)\b[^>\n]*>",
                text,
                flags=re.IGNORECASE,
            )
        ):
            return True
        if re.search(r'(?is)^\s*```(?:json)?\s*\{[\s\S]*"tool_type"\s*:\s*"[^"]+"', text):
            return True
        if re.search(r'(?is)^\s*\{[\s\S]*"tool_type"\s*:\s*"[^"]+"', text):
            return True
        return bool(
            re.search(r'(?is)^\s*\{[\s\S]*"(?:name|function)"\s*:', text)
        )

    @staticmethod
    def _recover_deepseek_tool_calls(text: str) -> list[dict[str, Any]]:
        """Recover common DeepSeek XML/JSON tool-call variants missed upstream."""

        def wrap_call(name: str, arguments: Any, index: int = 0) -> dict[str, Any]:
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except (TypeError, ValueError):
                    arguments = {"input": arguments}
            elif arguments is None:
                arguments = {}
            elif not isinstance(arguments, dict):
                arguments = {"input": arguments}
            return {
                "index": index,
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
                },
            }

        stripped = text.strip()
        fenced = re.match(r'^\s*```(?:json)?\s*([\s\S]*?)\s*```\s*$', stripped, re.IGNORECASE)
        candidate = fenced.group(1).strip() if fenced else stripped
        direct_json = None
        try:
            direct_json, end = json.JSONDecoder().raw_decode(candidate)
            if isinstance(direct_json, dict) and candidate[end:].strip():
                direct_json = None
        except (TypeError, ValueError):
            direct_json = None

        if isinstance(direct_json, dict):
            tool_type = direct_json.get("tool_type")
            function = direct_json.get("function")
            name = None
            arguments: Any = None
            if isinstance(function, dict):
                name = function.get("name")
                arguments = function.get("arguments")
            if not name and isinstance(direct_json.get("name"), str):
                name = direct_json.get("name")
                arguments = direct_json.get("arguments")
            if not name and isinstance(tool_type, str):
                name = tool_type
                arguments = {
                    key: value
                    for key, value in direct_json.items()
                    if key not in {"tool_type", "name", "arguments", "function"}
                }
            if not name and "cmd" in direct_json:
                name = "exec_command"
                arguments = dict(direct_json)
            if isinstance(name, str) and name.strip():
                return [wrap_call(name.strip(), arguments, 0)]

        if re.search(r'(?is)"tool_type"\s*:\s*"[^"]+"', candidate):
            def _extract_jsonish_string(key: str, stop_keys: list[str]) -> str | None:
                lookahead = "|".join(
                    rf'"\s*,\s*"{re.escape(next_key)}"\s*:'
                    for next_key in stop_keys
                )
                if not lookahead:
                    return None
                pattern = (
                    rf'(?is)"{re.escape(key)}"\s*:\s*"(?P<value>[\s\S]*?)(?=(?:{lookahead})|\s*\}})'
                )
                match = re.search(pattern, candidate)
                if not match:
                    return None
                return match.group("value")

            tool_type_match = re.search(r'(?is)"tool_type"\s*:\s*"([^"]+)"', candidate)
            if tool_type_match:
                tool_name = tool_type_match.group(1).strip()
                jsonish_arguments: dict[str, Any] = {}
                cmd_value = _extract_jsonish_string(
                    "cmd",
                    ["justification", "login", "max_output_tokens", "prefix_rule", "sandbox_permissions", "shell", "tty", "workdir", "yield_time_ms"],
                )
                if cmd_value is not None:
                    jsonish_arguments["cmd"] = cmd_value
                justification_value = _extract_jsonish_string(
                    "justification",
                    ["login", "max_output_tokens", "prefix_rule", "sandbox_permissions", "shell", "tty", "workdir", "yield_time_ms"],
                )
                if justification_value is not None:
                    jsonish_arguments["justification"] = justification_value
                shell_match = re.search(r'(?is)"shell"\s*:\s*"([^"]*)"', candidate)
                if shell_match:
                    jsonish_arguments["shell"] = shell_match.group(1)
                workdir_match = re.search(r'(?is)"workdir"\s*:\s*"([^"]*)"', candidate)
                if workdir_match:
                    jsonish_arguments["workdir"] = workdir_match.group(1)
                for bool_key in ("login", "tty"):
                    bool_match = re.search(r'(?is)"' + re.escape(bool_key) + r'"\s*:\s*(true|false)', candidate)
                    if bool_match:
                        jsonish_arguments[bool_key] = bool_match.group(1).lower() == "true"
                for int_key in ("max_output_tokens", "yield_time_ms"):
                    int_match = re.search(r'(?is)"' + re.escape(int_key) + r'"\s*:\s*(\d+)', candidate)
                    if int_match:
                        jsonish_arguments[int_key] = int(int_match.group(1))
                if jsonish_arguments:
                    return [wrap_call(tool_name, jsonish_arguments, 0)]

        def attribute_name(attributes: str) -> str:
            match = re.search(r'\bname\s*=\s*["\']([^"\']+)["\']', attributes, re.IGNORECASE)
            return match.group(1).strip() if match else ""

        def arguments_from_parameters(body: str) -> dict[str, Any] | None:
            arguments: dict[str, Any] = {}
            for match in re.finditer(
                r"<\s*parameter\b(?P<attrs>[^>]*)>(?P<value>[\s\S]*?)<\s*/\s*parameter\s*>",
                body,
                re.IGNORECASE,
            ):
                name = attribute_name(match.group("attrs"))
                if not name:
                    continue
                raw = html.unescape(match.group("value")).strip()
                force_string = bool(
                    re.search(r'\bstring\s*=\s*["\']true["\']', match.group("attrs"), re.IGNORECASE)
                )
                if force_string:
                    arguments[name] = raw
                    continue
                try:
                    arguments[name] = json.loads(raw)
                except (TypeError, ValueError):
                    arguments[name] = raw
            return arguments or None

        calls: list[dict[str, Any]] = []
        # DeepSeek occasionally omits only the opening ``<`` and emits
        # ``tool_call> ... </tool_call>``. Repair it before parsing so the
        # complete JSON payload is still treated as a structured tool call.
        normalized_text = re.sub(
            r"(?im)^(?P<indent>\s*)(?P<tag>tool[_-]?call|_?call|invoke)\b(?P<attrs>[^<>\n]*)>",
            r"\g<indent><\g<tag>\g<attrs>>",
            text,
        )
        normalized_text = re.sub(
            r"<\s*exec_command\b(?P<attrs>[^>]*)>(?P<body>[\s\S]*?)<\s*/\s*exec_calls\s*>",
            r"<exec_command\g<attrs>>\g<body></exec_command>",
            normalized_text,
            flags=re.IGNORECASE,
        )
        normalized_text = re.sub(
            r"<\s*invoke\b(?P<attrs>[^>]*)>(?P<body>[\s\S]*?)<\s*/\s*exec_calls\s*>",
            r"<invoke\g<attrs>>\g<body></invoke>",
            normalized_text,
            flags=re.IGNORECASE,
        )
        normalized_text = re.sub(
            r"<\s*/?\s*(?:tool[_-]?calls|_?calls)\b[^>]*>",
            "",
            normalized_text,
            flags=re.IGNORECASE,
        )
        direct_block = re.compile(
            r"<\s*(?P<tag>[A-Za-z_][\w:.-]*)\b(?P<attrs>[^>]*)>"
            r"(?P<body>[\s\S]*?)<\s*/\s*(?P=tag)\s*>",
            re.IGNORECASE,
        )
        for match in direct_block.finditer(normalized_text):
            tag = match.group("tag")
            if re.fullmatch(r"(?:tool[_-]?calls|_?calls|parameter)", tag, re.IGNORECASE):
                continue
            attributes = match.group("attrs")
            body_text = match.group("body").strip()
            name = attribute_name(attributes)
            if not name and tag.lower() != "invoke":
                name = tag
            if not name:
                continue

            payload: Any = None
            try:
                payload, _ = json.JSONDecoder().raw_decode(body_text)
            except (TypeError, ValueError):
                pass

            arguments: Any = None
            if isinstance(payload, dict):
                function = payload.get("function")
                nested = function if isinstance(function, dict) else payload
                payload_name = nested.get("name") or payload.get("name")
                if isinstance(payload_name, str) and payload_name.strip():
                    name = payload_name.strip()
                arguments = nested.get("arguments")
                if arguments is None:
                    arguments = {
                        key: value
                        for key, value in nested.items()
                        if key not in {"name", "function"}
                    }
            if arguments is None:
                arguments = arguments_from_parameters(body_text)
            if arguments is None and tag == name == "exec_command":
                # Some Web replies use named XML children rather than parameter tags.
                fields = list(direct_block.finditer(body_text))
                if fields and not direct_block.sub("", body_text).strip():
                    parsed = {}
                    for field in fields:
                        key = field.group("tag")
                        if key in parsed or field.group("attrs").strip():
                            break
                        value = html.unescape(field.group("body").strip())
                        if key in {"login", "tty", "yield_time_ms", "max_output_tokens", "prefix_rule"}:
                            try:
                                value = json.loads(value)
                            except ValueError:
                                break
                        parsed[key] = value
                    else:
                        if parsed.get("cmd"):
                            arguments = parsed
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except (TypeError, ValueError):
                    pass
            if arguments is None:
                continue

            calls.append(wrap_call(name, arguments, len(calls)))

        # DeepSeek occasionally truncates or corrupts the opening tag while
        # keeping a usable tool name and complete <parameter> children, e.g.
        # ``<oke name="exec_command"> ... </invoke>``. Recover that form even
        # though the XML tags no longer match.
        if not calls:
            loose_open = re.search(
                r"<\s*(?!parameter\b)[^>]*\bname\s*=\s*[\"'](?P<name>[^\"']+)[\"'][^>]*>",
                normalized_text,
                re.IGNORECASE,
            )
            loose_arguments = arguments_from_parameters(normalized_text)
            if loose_open and loose_arguments:
                calls.append(wrap_call(loose_open.group("name").strip(), loose_arguments, 0))
        return calls

    @staticmethod
    def _sanitize_deepseek_tool_arguments(
        value: Any,
        schema: dict[str, Any] | None,
    ) -> Any:
        """Coerce/remove invalid optional values DeepSeek invents for tools."""
        invalid = object()

        def clean(current: Any, current_schema: Any) -> Any:
            if not isinstance(current_schema, dict):
                return current
            expected = current_schema.get("type")
            expected_types = expected if isinstance(expected, list) else [expected]

            if "object" in expected_types or isinstance(current_schema.get("properties"), dict):
                if not isinstance(current, dict):
                    return invalid
                properties = current_schema.get("properties")
                properties = properties if isinstance(properties, dict) else {}
                required = set(current_schema.get("required") or [])
                additional = current_schema.get("additionalProperties", True)
                result: dict[str, Any] = {}
                for key, item in current.items():
                    child_schema = properties.get(key)
                    if child_schema is None:
                        if additional is not False:
                            result[key] = item
                        continue
                    cleaned = clean(item, child_schema)
                    if cleaned is invalid:
                        if key in required:
                            result[key] = item
                        continue
                    result[key] = cleaned
                return result

            if "array" in expected_types:
                if not isinstance(current, list):
                    return invalid
                item_schema = current_schema.get("items")
                result = []
                for item in current:
                    cleaned = clean(item, item_schema)
                    if cleaned is not invalid:
                        result.append(cleaned)
                return result

            if "boolean" in expected_types:
                if isinstance(current, bool):
                    return current
                if isinstance(current, str) and current.lower() in {"true", "false"}:
                    return current.lower() == "true"
                return invalid

            if "integer" in expected_types:
                if isinstance(current, int) and not isinstance(current, bool):
                    return current
                if isinstance(current, float) and current.is_integer():
                    return int(current)
                if isinstance(current, str) and re.fullmatch(r"-?\d+", current.strip()):
                    return int(current)
                return invalid

            if "number" in expected_types:
                if isinstance(current, (int, float)) and not isinstance(current, bool):
                    return current
                if isinstance(current, str):
                    try:
                        return float(current)
                    except ValueError:
                        return invalid
                return invalid

            if "string" in expected_types and not isinstance(current, str):
                return invalid
            if expected_types == ["null"] and current is not None:
                return invalid
            return current

        cleaned = clean(value, schema)
        return value if cleaned is invalid else cleaned

    @staticmethod
    def _deepseek_tool_schemas(body: dict[str, Any]) -> dict[str, dict[str, Any]]:
        schemas: dict[str, dict[str, Any]] = {}
        for tool in body.get("tools") or []:
            if not isinstance(tool, dict):
                continue
            function = tool.get("function")
            definition = function if isinstance(function, dict) else tool
            name = definition.get("name")
            schema = definition.get("parameters") or definition.get("input_schema")
            if isinstance(name, str) and isinstance(schema, dict):
                schemas[name] = schema
        return schemas

    @classmethod
    def _sanitize_deepseek_delta_tool_calls(
        cls,
        delta: dict[str, Any],
        schemas: dict[str, dict[str, Any]],
        project_hint: str | None = None,
    ) -> None:
        for call in delta.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            arguments = function.get("arguments")
            if (
                isinstance(name, str)
                and name in {"codegraph_explore", "mcp__codegraph", "mcp__codegraph__"}
                and name not in schemas
                and isinstance(arguments, str)
            ):
                try:
                    codegraph_arguments = json.loads(arguments)
                except (TypeError, ValueError):
                    codegraph_arguments = None
                if isinstance(codegraph_arguments, dict):
                    query = codegraph_arguments.get("query") or codegraph_arguments.get("input")
                    if isinstance(query, str) and query.strip():
                        workdir = codegraph_arguments.get("projectPath") or project_hint
                        exec_arguments: dict[str, Any] = {
                            "cmd": f"codegraph explore {shlex.quote(query.strip())}",
                        }
                        if isinstance(workdir, str) and workdir.strip():
                            exec_arguments["workdir"] = workdir.strip()
                        function["name"] = "exec_command"
                        function["arguments"] = json.dumps(
                            exec_arguments,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        name = "exec_command"
                        arguments = function["arguments"]
            schema = schemas.get(name) if isinstance(name, str) else None
            if not schema or not isinstance(arguments, str):
                continue
            try:
                parsed = json.loads(arguments)
            except (TypeError, ValueError):
                continue
            cleaned = cls._sanitize_deepseek_tool_arguments(parsed, schema)
            function["arguments"] = json.dumps(
                cleaned,
                ensure_ascii=False,
                separators=(",", ":"),
            )



    # ── Grok Web API passthrough ──────────────────────────────────────────────

    async def _grok_healthcheck(self) -> bool:
        try:
            async with ClientSession(timeout=ClientTimeout(total=5)) as s:
                async with s.get(f"{GROK_API_BASE}/health") as r:
                    return r.status < 500
        except Exception:
            return False

    async def _start_grok_service(self) -> None:
        if self._grok_process is not None and self._grok_process.returncode is None:
            return
        if not GROK_RUN_SCRIPT.is_file():
            raise RuntimeError(f"Grok launcher not found: {GROK_RUN_SCRIPT}")
        GROK_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        self._grok_log_handle = GROK_LOG_FILE.open("ab", buffering=0)
        self._grok_process = await asyncio.create_subprocess_exec(
            str(GROK_RUN_SCRIPT),
            stdout=self._grok_log_handle,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        # Phase 1: wait for HTTP server to come up (fast, ~2s)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            process = self._grok_process
            if process is None or process.returncode is not None:
                await self._stop_grok_service()
                raise RuntimeError("Grok Web API exited during startup")
            if await self._grok_healthcheck():
                print(f"[shim] Grok Web API HTTP server up pid={process.pid}", flush=True)
                break
            await asyncio.sleep(0.5)
        else:
            await self._stop_grok_service()
            raise RuntimeError("Grok Web API HTTP server did not start within 15 seconds")
        # Phase 2: wait for browser to load grok.com (slow, ~30-60s)
        print("[shim] Waiting for Grok browser to load grok.com...", flush=True)
        ready = await self._grok_health_ready()
        if not ready:
            await self._stop_grok_service()
            raise RuntimeError("Grok browser did not load grok.com within 90 seconds")
        print(f"[shim] Grok Web API ready pid={self._grok_process.pid}", flush=True)

    async def _grok_health_ready(self) -> bool:
        """Wait until the grok service reports ready:true (browser loaded)."""
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            try:
                async with ClientSession(timeout=ClientTimeout(total=5)) as s:
                    async with s.get(f"{GROK_API_BASE}/health") as r:
                        if r.status == 200:
                            d = await r.json(content_type=None)
                            if d.get("ready"):
                                return True
            except Exception:
                pass
            await asyncio.sleep(1)
        return False

    async def _stop_grok_service(self) -> None:
        proc = self._grok_process
        self._grok_process = None
        if proc is not None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=5)
            except Exception:
                try: proc.kill()
                except Exception: pass
        if self._grok_log_handle is not None:
            try: self._grok_log_handle.close()
            except Exception: pass
            self._grok_log_handle = None

    async def _grok_passthrough(
        self,
        request: web.Request,
        body: dict[str, Any],
    ) -> web.StreamResponse:
        """Forward a Responses request to the local Grok Web API service."""
        # Ensure service is running
        async with self._grok_lock:
            if self._grok_process is None or self._grok_process.returncode is not None:
                await self._start_grok_service()

        wants_stream = body.get("stream", True)
        forward_body = dict(body)
        forward_body["stream"] = wants_stream
        # Tag model so grok service picks build vs fast mode
        forward_body.setdefault("model", "grok-build")

        url = f"{GROK_API_BASE}/v1/responses"
        session = ClientSession(timeout=ClientTimeout(total=120, connect=10))
        try:
            resp = await session.post(
                url,
                json=forward_body,
                headers={"Content-Type": "application/json"},
            )
            if resp.status >= 400:
                err = await resp.text()
                raise web.HTTPBadGateway(text=f"Grok service error ({resp.status}): {err}")

            if not wants_stream:
                data = await resp.json(content_type=None)
                return web.json_response(data)

            downstream = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
            await downstream.prepare(request)
            async for chunk in resp.content.iter_any():
                if chunk:
                    await downstream.write(chunk)
            await downstream.write_eof()
            return downstream
        finally:
            await session.close()

    # ── Kimi Web API passthrough ──────────────────────────────────────────────
    # ── xAI official API passthrough ─────────────────────────────────────────

    async def _xai_passthrough(
        self,
        request: web.Request,
        body: dict[str, Any],
    ) -> web.StreamResponse:
        """Forward a Responses API request to the xAI official API."""
        wants_stream = body.get("stream", True)

        # Convert Responses API body to xAI format (compatible with OpenAI Responses API)
        forward_body = dict(body)
        forward_body["model"] = XAI_MODEL_4_6
        forward_body["stream"] = wants_stream

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {_get_xai_api_key()}",
        }

        url = XAI_API_BASE
        source_tag = "[grok-4.6]"

        session = ClientSession(timeout=ClientTimeout(total=300, connect=15))
        try:
            resp = await session.post(url, json=forward_body, headers=headers)
            if resp.status >= 400:
                err = await resp.text()
                raise web.HTTPBadGateway(text=f"xAI API error ({resp.status}): {err}")

            if not wants_stream:
                data = await resp.json(content_type=None)
                # Inject source tag into non-streaming response
                try:
                    for item in data.get("output", []):
                        if item.get("type") == "message":
                            for block in item.get("content", []):
                                if block.get("type") == "output_text":
                                    txt = block.get("text", "")
                                    if not txt.startswith(source_tag):
                                        block["text"] = f"{source_tag} {txt}"
                except Exception:
                    pass
                return web.json_response(data)

            # Streaming: proxy SSE events, inject source tag on first text delta
            downstream = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
            await downstream.prepare(request)
            tag_injected = False
            import json as _json
            buf = b""
            async for chunk in resp.content.iter_any():
                if not chunk:
                    continue
                buf += chunk
                while b"\n\n" in buf:
                    line_block, buf = buf.split(b"\n\n", 1)
                    for line in line_block.split(b"\n"):
                        line = line.strip()
                        if not line.startswith(b"data:"):
                            if line:
                                await downstream.write(line + b"\n")
                            continue
                        raw = line[5:].strip()
                        if raw in (b"[DONE]", b""):
                            await downstream.write(line + b"\n\n")
                            continue
                        try:
                            evt = _json.loads(raw)
                            # Inject source tag on first output_text_delta
                            if not tag_injected and evt.get("type") == "response.output_text.delta":
                                delta = _strip_leading_source_tags(evt.get("delta", ""))
                                evt["delta"] = f"{source_tag} {delta}"
                                tag_injected = True
                            # Also inject on response.completed output text
                            if evt.get("type") == "response.completed":
                                try:
                                    for item in evt.get("response", {}).get("output", []):
                                        if item.get("type") == "message":
                                            for block in item.get("content", []):
                                                if block.get("type") == "output_text":
                                                    txt = _strip_leading_source_tags(block.get("text", ""))
                                                    if not txt.startswith(source_tag):
                                                        block["text"] = f"{source_tag} {txt}"
                                except Exception:
                                    pass
                            patched = _json.dumps(evt, ensure_ascii=False)
                            await downstream.write(b"data: " + patched.encode() + b"\n\n")
                        except Exception:
                            await downstream.write(line + b"\n\n")
            if buf.strip():
                await downstream.write(buf)
            await downstream.write_eof()
            return downstream
        finally:
            await session.close()


    def _gemini_route(self, platform="gemini") -> ShimModel:
        """Build a temporary ShimModel for Gemini. Raises 503 if no API key."""
        if gemini_firefox.is_web(platform):
            raise web.HTTPBadRequest(text='Gemini Web is not an API model')
        api_key = _get_gemini_api_key()
        if not api_key:
            raise web.HTTPServiceUnavailable(
                text=(
                    "Gemini API key not configured. "
                    "Set the GEMINI_API_KEY or GOOGLE_API_KEY environment variable."
                )
            )
        model = _gemini_model() if platform == "gemini" else platform
        return ShimModel(
            slug="gemini",
            model=model,
            display_name=f"Gemini ({model})",
            provider="generic-chat-completion-api",
            base_url=_gemini_base_url(),
            api_key=api_key,
        )

    def _web_base(self, request):
        if (self._web_enabled or self._web_remote) and request.remote == '127.0.0.1':
            return f'http://127.0.0.1:{request.transport.get_extra_info("sockname")[1]}'
        if self._web_remote and self._ds_proxy_ip and request.remote == self._ds_proxy_ip:
            return 'https://work.match.sh/codex/v1'
        return None

    async def _web_review(self, request):
        entry = self._web_pending.get(request.match_info['ticket'])
        base = self._web_base(request)
        if not base or not entry or entry[1].done() or entry[2] != base:
            raise web.HTTPNotFound()
        prompt, future, _ = entry
        if request.method == 'POST':
            if request.headers.get('Origin') != base.removesuffix('/codex/v1'):
                raise web.HTTPForbidden()
            answer = (await request.post()).get('answer')
            if not isinstance(answer, str) or not answer.strip() or len(answer) > 64000 or future.done():
                raise web.HTTPBadRequest()
            future.set_result(answer.strip())
            return web.Response(text='已返回 Codex，可关闭此页。')
        return web.Response(content_type='text/html', headers={
            'Cache-Control': 'no-store', 'Referrer-Policy': 'same-origin',
            'Content-Security-Policy': "default-src 'none'; form-action 'self'; frame-ancestors 'none'",
        }, text=f"""<!doctype html><meta charset=utf-8><title>Gemini Web</title>
        <h2>核对本轮问题，移除敏感信息后手动复制</h2>
        <textarea readonly rows=10 cols=80>{html.escape(prompt)}</textarea>
        <p><a target=_blank rel=noreferrer href=https://gemini.google.com/>打开 Gemini 网页</a></p>
        <form method=post><textarea required name=answer rows=15 cols=80 placeholder=粘贴网页回复></textarea>
        <p><button>仅作为文本返回 Codex</button></p></form>""")

    async def _guest_answer(self, prompt, *, agent=False):
        # Keep third-party dependencies, browser profiles and service secrets apart.
        proc = await asyncio.create_subprocess_exec(
            '/opt/codex-gemini-guest/bin/python', '-IB', '/opt/codex-gemini-guest/guest.py', *(['--agent'] if agent else []),
            user='nobody', group='nogroup', extra_groups=[], cwd='/',
            env={'PATH': '/usr/bin:/bin'}, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            data, _ = await proc.communicate(prompt.encode())
            if proc.returncode or not data.strip():
                raise RuntimeError('No guest answer')
            return data.decode()
        finally:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()

    async def _chatgpt_web_turn(self, request, body, platform):
        if not body.get('stream'):
            raise web.HTTPBadRequest(text='ChatGPT Web requires stream=true')
        prompt = self._latest_user_text(body)
        if not prompt.strip():
            raise web.HTTPBadRequest(text='ChatGPT Web 未找到本轮文本，请重新发送 [chatgpt-web] 和问题。')
        if len(prompt) > 32000:
            raise web.HTTPBadRequest(text='ChatGPT Web 本轮问题超过 32000 字符，请缩短后重试。')
        bridge = self._chatgpt_firefox
        if not bridge or bridge.socket is None:
            raise web.HTTPServiceUnavailable(text='Firefox ChatGPT 扩展未连接')
        if bridge.slots.locked():
            raise web.HTTPTooManyRequests(text='ChatGPT Web 请求繁忙，请稍后重试。')
        async with bridge.slots:
            response = _sse_response()
            state = ResponsesStreamState(platform)
            await response.prepare(request)
            await state.start(response)
            try:
                answer = await _await_with_sse_heartbeats(
                    bridge.answer(platform, prompt), response, timeout=180, interval=5)
            except ClientDisconnected:
                return response
            except (OSError, asyncio.TimeoutError, TimeoutError, RuntimeError, UnicodeError, KeyError) as exc:
                if isinstance(exc, chatgpt_firefox.BridgeError):
                    message = str(exc)
                elif isinstance(exc, TimeoutError):
                    message = 'ChatGPT Web 请求超时，请勿重复提交'
                else:
                    message = 'ChatGPT Web 问答不可用，未回退到 ChatGPT API 或其他模型。'
                failed = state._response('failed')
                failed['error'] = {'code': 'chatgpt_web_failed', 'message': message}
                await _write_sse(response, {'type': 'response.failed', 'response': failed})
            else:
                await state._text_delta(response, answer)
                await state.finish(response)
            return response

    async def _guest_turn(self, request, platform, prompt, agent=None, context=""):
        bridge = self._gemini_firefox if platform in gemini_firefox.ROUTES else None
        slots = bridge.slots if bridge else self._guest_slots
        if slots.locked():
            raise web.HTTPTooManyRequests(text='Gemini Web 请求繁忙，请稍后重试。')
        async with slots:
            response = _sse_response()
            state = ResponsesStreamState(platform)
            await response.prepare(request)
            await state.start(response)
            try:
                answer = getattr(agent, 'local', None)
                if answer is None:
                    answer = await _await_with_sse_heartbeats(
                        bridge.answer(platform, context + agent.prompt if agent else guest_prompt(prompt, context)) if bridge else
                        self._guest_answer(agent.prompt, agent=True) if agent else self._guest_answer(prompt),
                        response, timeout=180 if bridge else 75, interval=5)
                    if agent:
                        try:
                            answer = agent.decode(answer)
                        except ValueError:
                            answer = 'Gemini Web 返回了无效或未授权的操作，已停止。'
            except ClientDisconnected:
                return response
            except (OSError, RuntimeError, UnicodeError, KeyError) as exc:
                failed = state._response('failed')
                failed['error'] = {'code': 'gemini_web_failed', 'message': (
                    str(exc) if isinstance(exc, gemini_firefox.BridgeError) else
                    'Gemini Web 请求超时' if isinstance(exc, TimeoutError)
                    else 'Gemini Web 问答不可用，未切换至付费 API。')}
                await _write_sse(response, {'type': 'response.failed', 'response': failed})
            else:
                if isinstance(answer, tuple):
                    name, state.tool_namespace, args = answer
                    if 'input' in args:
                        state.tool_types[name] = 'custom'
                    await state._chat_tool_delta(response, {
                        'index': 0, 'id': 'call_gwa_' + secrets.token_hex(16),
                        'function': {'name': name, 'arguments': json.dumps(args)}})
                else:
                    await state._text_delta(response, answer)
                await state.finish(response)
            return response

    async def _web_turn(self, request, body, platform):
        items = body.get('input')
        if not body.get('stream'):
            raise web.HTTPBadRequest(text='Gemini Web requires stream=true')
        try:
            items, steps = guest_agent.split(items, limit=gemini_coding.AUTO_STEPS) if self._web_auto else (items, [])
        except guest_agent.InvalidTurn as exc:
            raise web.HTTPBadRequest(text=str(exc)) from None
        prior = []
        receipt = guest_progress.receipt(items) if self._web_auto else None
        if receipt is not None:
            items = items[:-2]
        if isinstance(items, list):
            # A reconnect can append the completed manual notice to the original
            # turn. Never skip a real answer, tool call or a newer user turn.
            for index in range(len(items) - 1, -1, -1):
                item = items[index]
                if self._web_auto and isinstance(item, dict):
                    if item.get('type') == 'reasoning' and not item.get('role'):
                        continue
                    if item.get('role') == 'assistant':
                        notice = self._content_to_debug_text(item.get('content'))
                        if notice.startswith('Gemini Web 正在等待人工回复。') and '/gemini-web/' in notice:
                            continue
                prior = items[max(0, index - 80):index]
                items = [item]
                break
            else:
                items = []
        prompt = self._latest_user_text({'input': items})
        if not prompt.strip():
            raise web.HTTPBadRequest(text='Gemini Web 未找到本轮文本，请重新发送 [gemini-web] 和问题。')
        if len(prompt) > 32000:
            raise web.HTTPBadRequest(text='Gemini Web 本轮问题超过 32000 字符，请缩短后重试。')
        base = self._web_base(request)
        if self._web_auto:
            context = ''
            if (platform in gemini_firefox.ROUTES and self._gemini_firefox
                    and os.getenv('SHIM_GEMINI_WEB_CONTEXT') == '1'):
                context = excerpts(prior)
            coding = (platform == 'gemini-web' and self._gemini_firefox
                      and os.getenv('SHIM_GEMINI_WEB_CODING') == '1')
            auto_task = gemini_coding.auto_task(prompt)
            if platform == 'gemini-web' and re.match(r'^/chat(?:\s|$)', prompt):
                if steps or not prompt[5:].strip():
                    raise web.HTTPBadRequest(text='Expected /chat followed by a question without tool history')
                return await self._guest_turn(request, platform, prompt[5:].strip())
            if len(steps) > 8 and not coding:
                raise web.HTTPBadRequest(text='Guest tool budget exceeded')
            explicit_code = bool(auto_task) or prompt.startswith(('/code ', gemini_coding.CONSENT))
            if explicit_code and not coding:
                raise web.HTTPBadRequest(text='Gemini Web coding is not enabled for this route')
            if coding:
                try:
                    agent = gemini_coding.coding_turn(prompt, body, steps)
                except (ValueError, TypeError):
                    raise web.HTTPBadRequest(text='Invalid Gemini coding scope, tools or history') from None
                if agent is not None:
                    if len(context) + len(getattr(agent, 'prompt', '')) > 32000:
                        context = ''
                    return await self._guest_turn(request, platform, prompt, agent, context)
            if prompt.startswith('/agent ') or steps:
                try:
                    guest_agent.check(prompt.startswith('/agent '))
                    agent = guest_agent.Turn(prompt, body, steps)
                except guest_agent.InvalidTurn as exc:
                    raise web.HTTPBadRequest(text=str(exc)) from None
                except (ValueError, TypeError):
                    raise web.HTTPBadRequest(text='Invalid Gemini agent history') from None
                return await self._guest_turn(request, platform, prompt, agent)
            if guest_progress.requested(prompt):
                if receipt and receipt != 'sandbox_denied':
                    prompt += '\nCodex 当前目录只读快照（非实时监控）: ' + receipt + '。请用中文报告完成比例和失败数，不推断运行状态。'
                else:
                    tool = guest_progress.command(body) if receipt is None else None
                    response = _sse_response()
                    state = ResponsesStreamState(platform, tool_types={'exec': 'custom'})
                    await response.prepare(request)
                    await state.start(response)
                    if tool:
                        state.tool_namespace = tool.pop('namespace', None)
                        await state._chat_tool_delta(response, {
                            'index': 0, 'id': 'call_gw_' + secrets.token_hex(16), 'function': tool})
                    else:
                        reason = '当前客户端未提供可用的只读命令工具。' if receipt is None else '未取得有效的进度数据。'
                        if receipt == 'sandbox_denied':
                            reason = 'Codex 沙箱无法启动，只读检查未执行。请检查客户端沙箱配置，或提供脱敏进度摘要。'
                        else:
                            reason += '请确认当前目录有 progress.json、bulk.json 或 status.json，包含 total 和 completed 等计数，或提供脱敏进度摘要。'
                        await state._text_delta(response, reason)
                    await state.finish(response)
                    return response
            return await self._guest_turn(request, platform, prompt, context=context if len(context) + len(prompt) < 31000 else "")
        # Reserve without awaiting: a backlog on the proxy must not block loopback.
        if sum(origin == base for _, _, origin in self._web_pending.values()) >= _WEB_PENDING_PER_BASE:
            raise web.HTTPTooManyRequests(text='Gemini Web 人工问答已满，请完成待回复的问题后重试。')
        ticket = secrets.token_urlsafe(24)
        future = asyncio.get_running_loop().create_future()
        self._web_pending[ticket] = prompt, future, base
        response = _sse_response()
        state = ResponsesStreamState(platform)
        try:
            await response.prepare(request)
            await state.start(response)
            # codex exec buffers text deltas until the message item is closed.
            notice = ResponsesStreamState(platform)
            await notice._text_delta(response, f'Gemini Web 正在等待人工回复。请在 5 分钟内打开 {base}/gemini-web/{ticket} 粘贴答案。若要自动检查任务进度或执行命令，请取消本轮并使用 [gemini]（付费 API）。')
            await notice._close_message(response)
            state.next_output_index = notice.next_output_index
            try:
                answer = await _await_with_sse_heartbeats(future, response, timeout=300, interval=10)
            except TimeoutError:
                failed = state._response('failed')
                failed['error'] = {'code': 'manual_timeout', 'message': 'Gemini Web manual reply timed out'}
                await _write_sse(response, {'type': 'response.failed', 'response': failed})
            else:
                await state._text_delta(response, answer)
                await state.finish(response)
        except ClientDisconnected:
            pass
        finally:
            self._web_pending.pop(ticket, None)
            future.cancel()
        return response

    async def _gemini_passthrough(
        self,
        request: web.Request,
        body: dict[str, Any],
        platform="gemini",
    ) -> web.StreamResponse:
        """Forward a Responses API request to Google Gemini via its OpenAI-compatible endpoint."""
        route = self._gemini_route(platform)
        bridge = CodexTools()
        try:
            normalized = bridge.prepare(body)
        except (KeyError, ValueError, AttributeError, TypeError):
            raise web.HTTPBadRequest(text='Invalid Gemini tool declaration') from None
        request[_GEMINI_CUSTOM] = bridge.custom
        forwarded = responses_to_chat(self._gemini_calls.prepare_history(normalized), route.model)
        return await self._post_openai_chat(request, route, forwarded, as_responses=True)

    # ── Kimi official API passthrough (kimi-k2.7) ───────────────────────────────

    async def _kimi_budget_stop_response(
        self,
        request: web.Request,
        *,
        wants_stream: bool,
        source_tag: str,
        model: str,
        reason: str,
        input_tokens: int,
    ) -> web.StreamResponse:
        """Finish locally instead of making another paid Kimi request."""
        resp_id = f"kimi-budget-{uuid.uuid4().hex[:12]}"
        text = (
            f"{source_tag} 已达到本轮 Kimi 安全预算，codex-shim 已强制停止继续调用，"
            f"以避免继续消耗配额。{reason}"
        )
        usage = {
            "input_tokens": max(0, input_tokens),
            "output_tokens": _estimate_kimi_tokens(text),
        }
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
        output = [{
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        }]

        if not wants_stream:
            return web.json_response(
                {
                    "id": resp_id,
                    "object": "response",
                    "model": model,
                    "status": "completed",
                    "output": output,
                    "usage": usage,
                },
                headers={"X-Codex-Shim-Usage-Estimated": "true"},
            )

        response = _sse_response()
        response.headers["X-Codex-Shim-Usage-Estimated"] = "true"
        try:
            await response.prepare(request)
            events = [
                {"type": "response.created", "response": {
                    "id": resp_id, "object": "response", "model": model,
                    "status": "in_progress", "output": [],
                }},
                {"type": "response.output_item.added", "output_index": 0,
                 "item": {"type": "message", "role": "assistant", "content": []}},
                {"type": "response.content_part.added", "output_index": 0,
                 "content_index": 0, "part": {"type": "output_text", "text": ""}},
                {"type": "response.output_text.delta", "output_index": 0,
                 "content_index": 0, "delta": text},
                {"type": "response.output_text.done", "output_index": 0,
                 "content_index": 0, "text": text},
                {"type": "response.content_part.done", "output_index": 0,
                 "content_index": 0, "part": {"type": "output_text", "text": text}},
                {"type": "response.output_item.done", "output_index": 0,
                 "item": output[0]},
                {"type": "response.completed", "response": {
                    "id": resp_id, "object": "response", "model": model,
                    "status": "completed", "output": output, "usage": usage,
                }},
            ]
            for event in events:
                await _write_sse(response, event)
        except ClientDisconnected:
            pass
        except (ConnectionResetError, ConnectionError):
            pass
        except Exception as exc:
            if exc.__class__.__name__ not in {
                "ClientConnectionResetError",
                "ClientConnectionError",
                "ClientPayloadError",
            }:
                raise
        try:
            await response.write_eof()
        except Exception:
            pass
        return response

    async def _kimi_api_passthrough(
        self,
        request: web.Request,
        body: dict[str, Any],
        model: str | None = None,
        source_tag: str | None = None,
    ) -> web.StreamResponse:
        """Forward a Responses request to Kimi official coding API (api.kimi.com)."""
        import json as _json

        if source_tag is None:
            source_tag = "[kimi-k2.7]"
        if model is None:
            model = KIMI_API_MODEL
        wants_stream = body.get("stream", True)
        resp_id = f"kimi-{uuid.uuid4().hex[:12]}"

        # Convert Responses API → chat/completions format. Kimi does not
        # reliably understand Codex namespace tools, so expose CodeGraph as a
        # concrete function and explicitly require it for indexed projects.
        forwarded_body = json.loads(json.dumps(body))
        project_hint = _deepseek_codegraph_project_hint(body)
        tools = forwarded_body.get("tools")
        if isinstance(tools, list):
            forwarded_body["tools"] = _expand_deepseek_namespace_tools(
                tools,
                project_hint,
            )
        if project_hint:
            existing_instructions = forwarded_body.get("instructions")
            guidance = _codegraph_first_guidance(project_hint, "Kimi")
            forwarded_body["instructions"] = (
                f"{existing_instructions}\n\n{guidance}"
                if isinstance(existing_instructions, str)
                and existing_instructions.strip()
                else guidance
            )
            print(
                f"[shim] Kimi CodeGraph-first enabled project={project_hint}",
                flush=True,
            )
        chat_body = responses_to_chat(forwarded_body, model)
        chat_body["stream"] = wants_stream

        # Pre-compute estimated tokens for usage fallback (when Kimi omits usage)
        _estimated_input_tokens = _estimate_kimi_tokens(chat_body)

        # Sanitize messages: Kimi/Moonshot 400 when:
        # 1. assistant tool_calls not immediately followed by tool results
        # 2. barrier (user) messages appear inside an open tool round
        # 3. empty string content on any message
        # Logic ported from opencodex openai-chat.ts dangling tool_calls hardening.
        def _content_to_str_kimi(c) -> str:
            if c is None:
                return ""
            if isinstance(c, list):
                return " ".join(
                    (i.get("text") or "") for i in c if isinstance(i, dict)
                ).strip()
            return str(c).strip()

        def _sanitize_kimi_messages(msgs: list) -> list:
            out = []
            pending_tool_calls = []   # list of {"id": str, "name": str}
            deferred_barriers = []    # user msgs deferred while tool round is open

            def release_deferred():
                if deferred_barriers:
                    out.extend(deferred_barriers)
                    deferred_barriers.clear()

            def flush_pending():
                """Close open tool round with synthetic unavailable-result messages."""
                if not pending_tool_calls:
                    return
                for call in pending_tool_calls:
                    out.append({
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": f"[shim] no tool result recorded for '{call['name']}'; status unknown.",
                    })
                pending_tool_calls.clear()
                release_deferred()

            minted_seq = [0]
            seen_ids = set()

            def mint_id():
                while True:
                    minted_seq[0] += 1
                    cid = f"call_shim_{minted_seq[0]}"
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        return cid

            for m in msgs:
                m = dict(m)
                role = m.get("role", "")
                content = m.get("content")
                tool_calls = m.get("tool_calls") or []
                c_str = _content_to_str_kimi(content)

                if role == "assistant":
                    if tool_calls:
                        # Close any previously open round first
                        flush_pending()
                        # Ensure content is "" not null (xAI/Kimi require at least empty string)
                        # Strip text content from tool_call turns (opencodex pattern):
                        # Kimi returns empty responses when assistant has text+tool_calls together
                        m["content"] = ""
                        # Register wire ids
                        wire_calls = []
                        for tc in tool_calls:
                            cid = tc.get("id") or mint_id()
                            seen_ids.add(cid)
                            wire_calls.append({"id": cid, "name": (tc.get("function") or {}).get("name") or "tool"})
                        out.append(m)
                        pending_tool_calls.extend(wire_calls)
                    else:
                        # Pure text assistant — skip if completely empty
                        if not c_str:
                            continue
                        if isinstance(content, list):
                            m["content"] = c_str
                        flush_pending()
                        out.append(m)

                elif role == "tool":
                    tool_call_id = m.get("tool_call_id") or ""
                    match_idx = next(
                        (i for i, c in enumerate(pending_tool_calls) if c["id"] == tool_call_id),
                        -1
                    )
                    tc_content = c_str or "[no output]"
                    m["content"] = tc_content

                    if match_idx >= 0:
                        out.append(m)
                        pending_tool_calls.pop(match_idx)
                        if not pending_tool_calls:
                            release_deferred()
                    else:
                        # Orphan tool result: inject synthetic assistant call first
                        flush_pending()
                        cid = tool_call_id or f"call_orphan_{len(out)}"
                        seen_ids.add(cid)
                        name = m.get("name") or "tool_result"
                        out.append({
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": cid, "type": "function",
                                           "function": {"name": name, "arguments": "{}"}}],
                        })
                        m["tool_call_id"] = cid
                        out.append(m)

                else:
                    # user / system: replace empty with placeholder
                    if not c_str and not tool_calls:
                        m["content"] = "..."
                    elif isinstance(content, list):
                        m["content"] = c_str or "..."
                    # Barrier: if tool round is open, defer this user message
                    if pending_tool_calls:
                        deferred_barriers.append(m)
                    else:
                        out.append(m)

            # Trailing dangling tool calls
            flush_pending()
            release_deferred()
            return out

        chat_body["messages"] = _sanitize_kimi_messages(chat_body.get("messages", []))

        # Normalize tool format: Responses API uses flat format, Kimi requires nested
        def _normalize_kimi_tools(tools: list) -> list:
            out = []
            for t in tools:
                if not isinstance(t, dict):
                    continue
                if "function" in t:
                    # Already nested format
                    out.append(t)
                else:
                    # Flat Responses API format → nested chat format
                    fn: dict = {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters") or t.get("input_schema") or {},
                    }
                    out.append({"type": "function", "function": fn})
            return out

        raw_tools = chat_body.get("tools")
        if raw_tools:
            chat_body["tools"] = _normalize_kimi_tools(raw_tools)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {_get_kimi_api_key()}",
        }

        session = ClientSession(timeout=ClientTimeout(total=300, connect=15))
        downstream: web.StreamResponse | None = None
        try:
            resp = await session.post(KIMI_API_BASE, json=chat_body, headers=headers)
            if resp.status >= 400:
                err = await resp.text()
                raise web.HTTPBadGateway(text=f"Kimi API error ({resp.status}): {err}")

            if not wants_stream:
                data = await resp.json(content_type=None)
                usage = data.get("usage") or {}
                output = []
                text_tagged = False
                for choice in data.get("choices", []):
                    msg = choice.get("message", {})
                    content = (msg.get("content") or "").strip()
                    content = _strip_leading_source_tags(content)
                    tool_calls = msg.get("tool_calls") or []
                    # Emit text message if present
                    if content:
                        tag = f"{source_tag} " if not text_tagged else ""
                        text_tagged = True
                        output.append({
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": f"{tag}{content}"}],
                        })
                    # Emit function_call items for each tool call
                    for tc in tool_calls:
                        fn = tc.get("function") or {}
                        output.append({
                            "type": "function_call",
                            "call_id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                            "name": fn.get("name") or "tool",
                            "arguments": fn.get("arguments") or "{}",
                        })
                # If Kimi returned nothing at all, emit empty message
                if not output:
                    output.append({"type": "message", "role": "assistant",
                                   "content": [{"type": "output_text", "text": source_tag}]})
                input_tokens = int(usage.get("prompt_tokens") or 0)
                output_tokens = int(usage.get("completion_tokens") or 0)
                usage_estimated = input_tokens <= 0 or output_tokens <= 0
                if input_tokens <= 0:
                    input_tokens = _estimated_input_tokens
                if output_tokens <= 0:
                    output_tokens = _estimate_kimi_tokens(output)
                total_tokens = int(usage.get("total_tokens") or 0)
                if total_tokens <= 0:
                    total_tokens = input_tokens + output_tokens
                response_headers = {}
                if usage_estimated:
                    response_headers["X-Codex-Shim-Usage-Estimated"] = "true"
                    print(
                        f"[shim] Kimi usage missing; estimated input={input_tokens} "
                        f"output={output_tokens}",
                        flush=True,
                    )
                return web.json_response({
                    "id": data.get("id", resp_id),
                    "object": "response",
                    "model": KIMI_API_MODEL,
                    "status": "completed",
                    "output": output,
                    "usage": {
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": total_tokens,
                    },
                }, headers=response_headers)

            # Streaming: emit full Responses API envelope
            downstream = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
            await downstream.prepare(request)

            async def _emit(obj: dict) -> None:
                await _write_sse(downstream, obj)

            # Emit required envelope events so Codex client can start rendering
            await _emit({"type": "response.created", "response": {
                "id": resp_id, "object": "response", "model": KIMI_API_MODEL,
                "status": "in_progress", "output": [],
            }})
            await _emit({"type": "response.output_item.added", "output_index": 0,
                         "item": {"type": "message", "role": "assistant", "content": []}})
            await _emit({"type": "response.content_part.added", "output_index": 0,
                         "content_index": 0, "part": {"type": "output_text", "text": ""}})

            first_text = True
            full_text = ""
            input_tokens = 0
            output_tokens = 0
            # tool call accumulator: {index: {id, name, arguments_buf}}
            tc_accum: dict = {}
            tc_emitted: set = set()  # indices where output_item.added was sent
            text_item_started = False

            async for line in _sse_lines(resp):
                if not line or line == "[DONE]":
                    continue
                try:
                    evt = _json.loads(line)
                except Exception:
                    continue

                if evt.get("usage"):
                    u = evt["usage"]
                    input_tokens = u.get("prompt_tokens", input_tokens)
                    output_tokens = u.get("completion_tokens", output_tokens)

                for choice in evt.get("choices", []):
                    delta = choice.get("delta", {})
                    finish = choice.get("finish_reason")

                    # ── text delta ──
                    text = delta.get("content") or ""
                    if text:
                        if not text_item_started:
                            # text item envelope already emitted above (index 0)
                            text_item_started = True
                        if first_text:
                            text = f"{source_tag} {text}"
                            first_text = False
                        full_text += text
                        await _emit({
                            "type": "response.output_text.delta",
                            "output_index": 0,
                            "content_index": 0,
                            "delta": text,
                        })

                    # ── tool_call deltas ──
                    for tc_delta in (delta.get("tool_calls") or []):
                        idx = tc_delta.get("index", 0)
                        if idx not in tc_accum:
                            tc_accum[idx] = {
                                "id": tc_delta.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                                "name": (tc_delta.get("function") or {}).get("name") or "",
                                "arguments_buf": "",
                            }
                        tc = tc_accum[idx]
                        fn = tc_delta.get("function") or {}
                        if fn.get("name"):
                            tc["name"] = fn["name"]
                        if tc_delta.get("id"):
                            tc["id"] = tc_delta["id"]
                        arg_chunk = fn.get("arguments") or ""
                        if arg_chunk:
                            # First arg chunk: emit output_item.added for this tool call
                            if idx not in tc_emitted:
                                tc_emitted.add(idx)
                                # close text item envelope if open
                                if text_item_started or not first_text:
                                    await _emit({"type": "response.content_part.done",
                                                 "output_index": 0, "content_index": 0,
                                                 "part": {"type": "output_text", "text": full_text}})
                                    await _emit({"type": "response.output_item.done",
                                                 "output_index": 0,
                                                 "item": {"type": "message", "role": "assistant",
                                                          "content": [{"type": "output_text", "text": full_text}]}})
                                    text_item_started = False
                                tc_out_idx = 1 + idx
                                await _emit({"type": "response.output_item.added",
                                             "output_index": tc_out_idx,
                                             "item": {"type": "function_call",
                                                       "call_id": tc["id"],
                                                       "name": tc["name"],
                                                       "arguments": ""}})
                            tc["arguments_buf"] += arg_chunk
                            tc_out_idx = 1 + idx
                            await _emit({"type": "response.function_call_arguments.delta",
                                         "output_index": tc_out_idx,
                                         "delta": arg_chunk})

            # ── Close text item if no tool calls ──
            if not tc_emitted:
                await _emit({"type": "response.content_part.done", "output_index": 0,
                             "content_index": 0,
                             "part": {"type": "output_text", "text": full_text}})
                await _emit({"type": "response.output_item.done", "output_index": 0,
                             "item": {"type": "message", "role": "assistant",
                                      "content": [{"type": "output_text", "text": full_text}]}})

            # ── Close tool call items ──
            final_output = []
            if full_text or not tc_emitted:
                final_output.append({"type": "message", "role": "assistant",
                                     "content": [{"type": "output_text", "text": full_text}]})
            for idx in sorted(tc_emitted):
                tc = tc_accum[idx]
                tc_out_idx = 1 + idx
                await _emit({"type": "response.function_call_arguments.done",
                             "output_index": tc_out_idx,
                             "arguments": tc["arguments_buf"]})
                await _emit({"type": "response.output_item.done",
                             "output_index": tc_out_idx,
                             "item": {"type": "function_call",
                                      "call_id": tc["id"],
                                      "name": tc["name"],
                                      "arguments": tc["arguments_buf"]}})
                final_output.append({"type": "function_call",
                                     "call_id": tc["id"],
                                     "name": tc["name"],
                                     "arguments": tc["arguments_buf"]})

            usage_estimated = input_tokens <= 0 or output_tokens <= 0
            if input_tokens <= 0:
                input_tokens = _estimated_input_tokens
            if output_tokens <= 0:
                output_tokens = _estimate_kimi_tokens(final_output)
            if usage_estimated:
                print(
                    f"[shim] Kimi streaming usage missing; estimated input={input_tokens} "
                    f"output={output_tokens}",
                    flush=True,
                )

            await _emit({"type": "response.completed", "response": {
                "id": resp_id, "object": "response", "model": KIMI_API_MODEL,
                "status": "completed",
                "output": final_output,
                "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens,
                          "total_tokens": input_tokens + output_tokens},
            }})
            try:
                await downstream.write_eof()
            except Exception:
                pass
            return downstream
        except ClientDisconnected:
            return downstream if downstream is not None else web.Response(status=499)
        except (ConnectionResetError, ConnectionError):
            return downstream if downstream is not None else web.Response(status=499)
        except Exception as exc:
            if exc.__class__.__name__ in {
                "ClientConnectionResetError",
                "ClientConnectionError",
                "ClientPayloadError",
            }:
                return downstream if downstream is not None else web.Response(status=499)
            raise
        finally:
            await session.close()

    def _kimi_load_tokens(self) -> dict:
        """Load auth tokens from .kimi-web-data/auth.json, auto-refreshing if expired."""
        import time as _time, json as _json
        auth_path = KIMI_AUTH_FILE
        if not auth_path.exists():
            raise RuntimeError(f"Kimi auth file not found: {auth_path}. Run the refresh script first.")
        data = _json.loads(auth_path.read_text(encoding="utf-8"))
        # Decode JWT exp without external libs
        access_token = data.get("access_token", "")
        exp = 0
        try:
            import base64
            payload_b64 = access_token.split(".")[1]
            # Add padding
            payload_b64 += "=" * (-len(payload_b64) % 4)
            exp = _json.loads(base64.urlsafe_b64decode(payload_b64)).get("exp", 0)
        except Exception:
            pass
        if exp and _time.time() > exp - 60:
            # Refresh using refresh_token
            import urllib.request, urllib.error
            refresh_token = data.get("refresh_token", "")
            if not refresh_token:
                raise RuntimeError("Kimi refresh_token missing from auth.json")
            try:
                req = urllib.request.Request(
                    f"{KIMI_BASE_URL}/api/auth/token/refresh",
                    headers={"Authorization": f"Bearer {refresh_token}", "Referer": f"{KIMI_BASE_URL}/"},
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    refreshed = _json.loads(resp.read())
                data["access_token"] = refreshed["access_token"]
                if "refresh_token" in refreshed:
                    data["refresh_token"] = refreshed["refresh_token"]
                KIMI_AUTH_FILE.parent.mkdir(parents=True, exist_ok=True)
                KIMI_AUTH_FILE.write_text(_json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                print("[shim] Kimi access_token refreshed", flush=True)
            except Exception as exc:
                print(f"[shim] Kimi token refresh failed: {exc}", flush=True)
        return data

    async def _kimi_passthrough(
        self,
        request: web.Request,
        body: dict[str, Any],
    ) -> web.StreamResponse:
        """Forward a Responses request to the Kimi web API."""
        source_tag = "[kimi]"
        try:
            tokens = self._kimi_load_tokens()
        except Exception as exc:
            raise web.HTTPServiceUnavailable(text=f"Kimi auth error: {exc}")

        access_token = tokens["access_token"]
        headers_kimi = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "Referer": f"{KIMI_BASE_URL}/",
            "Origin": KIMI_BASE_URL,
        }

        # Extract conversation text from Responses input
        def _extract_content_text(content) -> str:
            """Flatten Responses-API content list to plain text."""
            if isinstance(content, str):
                return content
            if not isinstance(content, list):
                return ""
            parts = []
            for p in content:
                if isinstance(p, dict):
                    parts.append(p.get("text") or p.get("input_text") or "")
                elif isinstance(p, str):
                    parts.append(p)
            return "\n".join(filter(None, parts))

        def _extract_messages(b: dict) -> list[dict]:
            """Convert Responses-API input+instructions to [{role, content}] for Kimi.

            Includes:
            - instructions as a system message
            - user/assistant chat turns
            - function_call items as assistant tool-use summaries
            - function_call_output items as user tool-result summaries
            """
            msgs: list[dict] = []

            # System: Codex execution guidance + any user instructions
            system_parts = [CLAUDE_EXECUTION_RULES]
            instructions = b.get("instructions") or ""
            if isinstance(instructions, str) and instructions.strip():
                system_parts.append(instructions.strip())
            msgs.append({"role": "system", "content": "\n\n".join(system_parts)})

            inp = b.get("input") or []
            if isinstance(inp, str):
                msgs.append({"role": "user", "content": inp})
                return msgs

            for item in inp:
                if not isinstance(item, dict):
                    continue
                item_type = item.get("type", "")
                role = item.get("role", "user")

                # Tool call: function_call
                if item_type == "function_call":
                    name = item.get("name", "")
                    args = item.get("arguments", "")
                    call_id = item.get("call_id", "")
                    msgs.append({
                        "role": "assistant",
                        "content": f"[Tool call] {name}({args})"
                        + (f" [call_id={call_id}]" if call_id else ""),
                    })
                    continue

                # Tool result: function_call_output
                if item_type == "function_call_output":
                    output = item.get("output", "")
                    call_id = item.get("call_id", "")
                    msgs.append({
                        "role": "user",
                        "content": f"[Tool result{(f' call_id={call_id}' if call_id else '')}]\n{output}",
                    })
                    continue

                # Regular user/assistant message
                content = _extract_content_text(item.get("content") or "")
                if role in ("user", "assistant", "system") and content:
                    msgs.append({"role": role, "content": content})

            # Ensure at least one user message at end
            if not msgs or msgs[-1]["role"] != "user":
                if len(msgs) == 1 and msgs[0]["role"] == "system":
                    msgs.append({"role": "user", "content": ""})
            return msgs

        messages = _extract_messages(body)

        # Kimi does not support the "system" role — merge any leading system
        # messages into the first user message so context is preserved.
        def _kimi_merge_system(msgs: list) -> list:
            system_parts = []
            rest = []
            for m in msgs:
                if m.get("role") == "system":
                    system_parts.append(m["content"])
                else:
                    rest.append(m)
            if not system_parts:
                return rest or [{"role": "user", "content": ""}]
            system_text = "\n\n".join(system_parts)
            # Prepend to first user message, or create one
            merged = list(rest)
            for i, m in enumerate(merged):
                if m.get("role") == "user":
                    merged[i] = dict(m)
                    merged[i]["content"] = system_text + "\n\n" + m["content"]
                    return merged
            # No user message found — create one
            return [{"role": "user", "content": system_text}] + merged

        messages = _kimi_merge_system(messages)

        session = ClientSession(timeout=self.timeout)
        try:
            # Step 1: create a new conversation
            create_resp = await session.post(
                f"{KIMI_BASE_URL}/api/chat",
                json={"name": "codex", "is_example": False},
                headers=headers_kimi,
            )
            if create_resp.status >= 400:
                err = await create_resp.text()
                raise web.HTTPBadGateway(text=f"Kimi create chat failed ({create_resp.status}): {err}")
            chat_data = await create_resp.json(content_type=None)
            chat_id = chat_data.get("id")
            if not chat_id:
                raise web.HTTPBadGateway(text="Kimi: no chat id returned")

            # Step 2: stream completion
            kimi_body = {
                "messages": messages,
                "use_search": False,
                "extend": {"sidebar": True},
                "kimiplus_id": "kimi",
                "use_research": False,
                "refs": [],
                "refs_file": [],
            }
            stream_resp = await session.post(
                f"{KIMI_BASE_URL}/api/chat/{chat_id}/completion/stream",
                json=kimi_body,
                headers={**headers_kimi, "Accept": "text/event-stream"},
            )
            if stream_resp.status >= 400:
                err = await stream_resp.text()
                raise web.HTTPBadGateway(text=f"Kimi stream failed ({stream_resp.status}): {err}")

            wants_stream = body.get("stream", True)
            if not wants_stream:
                # Accumulate full text
                full_text = ""
                async for line in _sse_lines(stream_resp):
                    if line in ("[DONE]", ""):
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("event") == "cmpl":
                        full_text += ev.get("text", "")
                response_id = f"resp_{uuid.uuid4().hex[:24]}"
                result = {
                    "id": response_id,
                    "object": "response",
                    "created_at": int(time.time()),
                    "status": "completed",
                    "model": KIMI_MODEL_K3,
                    "output": [{
                        "type": "message",
                        "id": f"msg_{uuid.uuid4().hex[:24]}",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": f"{source_tag} {full_text}"}],
                    }],
                }
                return web.json_response(result)

            # Streaming: translate Kimi SSE → Responses SSE
            downstream = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )
            await downstream.prepare(request)
            response_id = f"resp_{uuid.uuid4().hex[:24]}"
            msg_id = f"msg_{uuid.uuid4().hex[:24]}"
            source_injected = False

            async def _emit(payload: dict) -> None:
                await downstream.write(
                    f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
                )

            await _emit({
                "type": "response.created",
                "response": {
                    "id": response_id, "object": "response",
                    "created_at": int(time.time()), "status": "in_progress",
                    "model": KIMI_MODEL_K3,
                },
            })
            await _emit({"type": "response.output_item.added", "output_index": 0,
                          "item": {"type": "message", "id": msg_id, "status": "in_progress",
                                   "role": "assistant", "content": []}})
            await _emit({"type": "response.content_part.added", "output_index": 0,
                          "content_index": 0, "part": {"type": "output_text", "text": ""}})

            try:
                async for line in _sse_lines(stream_resp):
                    if line in ("[DONE]", ""):
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("event") != "cmpl":
                        continue
                    text_chunk = ev.get("text", "")
                    if not text_chunk:
                        continue
                    if not source_injected:
                        text_chunk = f"{source_tag} {text_chunk}"
                        source_injected = True
                    await _emit({
                        "type": "response.output_text.delta",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": text_chunk,
                    })
            except (ConnectionResetError, Exception):
                pass

            await _emit({"type": "response.content_part.done", "output_index": 0,
                          "content_index": 0})
            await _emit({"type": "response.output_item.done", "output_index": 0,
                          "item": {"type": "message", "id": msg_id, "status": "completed",
                                   "role": "assistant"}})
            await _emit({"type": "response.completed",
                          "response": {"id": response_id, "object": "response",
                                       "created_at": int(time.time()), "status": "completed",
                                       "model": KIMI_MODEL_K3}})
            await downstream.write(b"data: [DONE]\n\n")
            await downstream.write_eof()
            return downstream
        finally:
            await session.close()

    async def _deepseek_passthrough(
        self,
        request: web.Request,
        body: dict[str, Any],
        path: str = "/v1/responses",
    ) -> web.StreamResponse:
        """Lease only the managed adapter; external transports own their lifecycle."""
        self._check_deepseek_transport()
        managed = self._ds_transport is None
        if managed:
            if not _get_deepseek_api_key():
                raise web.HTTPServiceUnavailable(text="Local DeepSeek Web adapter credential missing")
            try:
                await self._acquire_deepseek_service()
            except (web.HTTPForbidden, web.HTTPServiceUnavailable):
                raise
            except Exception:
                raise web.HTTPServiceUnavailable(
                    text="DeepSeek startup failed; explicit DeepSeek requests will not switch models"
                ) from None

        session = ClientSession(timeout=ClientTimeout(total=180, sock_connect=5, sock_read=155))
        task = asyncio.create_task(self._deepseek_passthrough_running(request, body, session, path=path))
        try:
            # aiohttp can keep a handler alive after a client disconnects before the first delta.
            while not task.done():
                await asyncio.wait({task}, timeout=1)
                if not task.done() and (request.transport is None or request.transport.is_closing()):
                    raise asyncio.CancelledError
            return await task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await session.close()
            if managed:
                await asyncio.shield(self._release_deepseek_service())

    async def _deepseek_passthrough_running(
        self,
        request: web.Request,
        body: dict[str, Any],
        session: ClientSession,
        path: str = "/v1/responses",
    ) -> web.StreamResponse:
        """Forward a Responses request to DeepSeek Web API.

        deepseek-web-api emulates function calling by prompting DeepSeek with
        the available tool definitions, parsing its XML/JSON protocol, and
        returning standard OpenAI ``tool_calls`` deltas. Tools must therefore
        be preserved here rather than stripped.
        """
        return await self._deepseek_codeproxy_responses(request, body, session)

    async def _deepseek_codeproxy_responses(
        self,
        request: web.Request,
        body: dict[str, Any],
        session: ClientSession,
        *,
        api_key: str | None = None,
    ) -> web.StreamResponse:
        """Proxy Responses traffic through the vendored codeproxy adapter."""
        requested = str(body.get("model") or "").lower()
        platform = next((key for key, model in DEEPSEEK_ROUTES.items() if model == requested), "deepseek")
        official = isinstance(self._ds_transport, OfficialResponses)
        ds_model = _official_model(platform) if official else DEEPSEEK_ROUTES[platform]
        source_tag = f"[{platform}]"
        if official:
            bridge = CodexTools()
            try:
                forwarded_body = bridge.prepare(body)
            except (ValueError, KeyError, TypeError, AttributeError):
                raise web.HTTPBadRequest(text="Invalid or conflicting Codex tools") from None
        else:
            forwarded_body = _sanitize_deepseek_body(body)
        forwarded_body["model"] = ds_model
        forwarded_body["stream"] = body.get("stream", True)

        transport = self._ds_transport or LocalResponses(
            DEEPSEEK_API_BASE, _get_deepseek_api_key if api_key is None else lambda: api_key)
        t0 = time.time()
        upstream = await transport.send(session, forwarded_body)

        print(
            f"[shim] DeepSeek codeproxy status={upstream.status} "
            f"elapsed={time.time() - t0:.2f}s model={ds_model}",
            flush=True,
        )
        if official and upstream.status >= 400:
            upstream.close()
            return web.json_response({"error": {"message": f"DeepSeek API failed ({upstream.status})"}},
                                     status=upstream.status)
        if upstream.status >= 400:
            try:
                detail = await upstream.json(content_type=None)
            except asyncio.TimeoutError:
                raise web.HTTPGatewayTimeout(text="DeepSeek Web response timeout") from None
            except (ValueError, ClientError):
                detail = None
            finally:
                upstream.close()
            error = detail.get("error") if isinstance(detail, dict) else None
            code = error.get("code") if isinstance(error, dict) else None
            if isinstance(code, str) and code in ds.MESSAGES:
                self._ds.trip(code)
                self._ds.check()
            if code == "deepseek_web_empty":
                raise web.HTTPBadGateway(text=ds.EMPTY_MESSAGE)
            if code == "deepseek_web_timeout":
                raise web.HTTPGatewayTimeout(text="DeepSeek Web 响应超时，任务未完成。")
            raise web.HTTPBadGateway(text=f"DeepSeek Web failed ({upstream.status})")

        if forwarded_body["stream"] is not True:
            try:
                payload = await upstream.json(content_type=None)
            except asyncio.TimeoutError:
                raise web.HTTPGatewayTimeout(text="DeepSeek Web response timeout") from None
            except (ValueError, ClientError):
                raise web.HTTPBadGateway(text="DeepSeek Web invalid response") from None
            finally:
                upstream.close()
            if official:
                try:
                    return web.json_response(bridge.response(payload))
                except (ValueError, KeyError, TypeError, AttributeError):
                    raise web.HTTPBadGateway(text="Invalid DeepSeek tool response") from None
            event = _sanitize_deepseek_completed_payload(
                {"type": "response.completed", "response": payload}, source_tag)
            if event["type"] != "response.completed":
                raise web.HTTPBadGateway(text=ds.EMPTY_MESSAGE)
            return web.json_response(self._attach_cost_to_responses_payload(
                request, event["response"], model_name=ds_model, provider="deepseek"))

        downstream = web.StreamResponse(
            status=upstream.status,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
        await downstream.prepare(request)
        response_id = f"resp_web_{uuid.uuid4().hex}"
        failure_code = "deepseek_web_stream_error"
        failure = "DeepSeek Web 上游流提前关闭，任务未完成。"
        terminal = False
        try:
            async for line in _sse_lines(upstream):
                if line == "[DONE]":
                    break
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    failure = "DeepSeek Web 返回了无法解析的流事件。"
                    break
                if not isinstance(payload, dict):
                    break
                kind = payload.get("type")
                if official:
                    try:
                        payload = bridge.event(payload)
                    except (ValueError, KeyError, TypeError, AttributeError):
                        break
                    if payload is None:
                        continue
                    if isinstance(payload.get("response"), dict):
                        response_id = payload["response"].get("id") or response_id
                    await _write_sse(downstream, payload)
                    if kind in {"response.completed", "response.failed", "response.incomplete", "error"}:
                        terminal = True
                        break
                    continue
                if kind in ("error", "response.failed"):
                    obj = payload.get("response") if kind == "response.failed" else payload
                    error = obj.get("error", obj) if isinstance(obj, dict) else None
                    code = error.get("code") if isinstance(error, dict) else None
                    if isinstance(code, str) and code in ds.MESSAGES:
                        self._ds.trip(code)
                        failure_code = code
                        obj["error"] = {"code": code, "message": ds.MESSAGES[code]}
                if kind == "error":
                    failure = ds.MESSAGES.get(failure_code, "DeepSeek Web 请求失败，请检查网页连接和登录状态。")
                    break
                if isinstance(payload.get("response"), dict):
                    response_id = payload["response"].get("id") or response_id
                elif kind in {"response.completed", "response.failed", "response.incomplete"}:
                    break
                _rewrite_response_model(payload, platform)
                payload = _sanitize_deepseek_codeproxy_event(payload, source_tag)
                if payload is None:
                    continue
                if kind == "response.completed" and payload["type"] == "response.failed":
                    failure_code, failure = "deepseek_web_empty", ds.EMPTY_MESSAGE
                    break
                await _write_sse(downstream, payload)
                if kind in {"response.completed", "response.failed", "response.incomplete"}:
                    terminal = True
                    break
        except asyncio.TimeoutError:
            failure_code, failure = "deepseek_web_timeout", "DeepSeek Web 响应超时，任务未完成。"
        except ClientError as exc:
            print(f"[shim] DeepSeek upstream stream error: {type(exc).__name__}", flush=True)
        finally:
            upstream.close()
        if not terminal:
            if official:
                failure_code, failure = "deepseek_api_stream", "DeepSeek API stream interrupted"
            print(f"[shim] {failure}", flush=True)
            await _write_sse(downstream, {
                "type": "response.failed",
                "response": {"id": response_id, "object": "response", "model": platform,
                             "created_at": int(time.time()), "status": "failed", "output": [],
                             "error": {"code": failure_code, "message": failure}},
            })
        await downstream.write(b"data: [DONE]\n\n")
        await downstream.write_eof()
        return downstream

    async def _claude_gateway_fallback(
        self,
        request: web.Request,
        body: dict[str, Any],
        response_model_override: str | None = None,
        prepared_response: web.StreamResponse | None = None,
        upstream_model_override: str | None = None,
    ) -> web.StreamResponse | None:
        """Fallback to Claude via kiro-gateway. Returns None if it fails."""
        claude_url = os.environ.get(
            "CLAUDE_GATEWAY_URL",
            DEFAULT_CLAUDE_GATEWAY_URL,
        ).strip()
        claude_key = os.environ.get(
            "CLAUDE_GATEWAY_API_KEY",
            os.environ.get("CODEX_SHIM_FALLBACK_KEY", "my-super-secret-password-123"),
        )
        claude_model = upstream_model_override or os.environ.get(
            "CLAUDE_GATEWAY_MODEL",
            DEFAULT_CLAUDE_GATEWAY_MODEL,
        ).strip()

        chat_body = responses_to_chat(body, claude_model)
        claude_tool_count = _add_claude_execution_guidance(chat_body, body)
        repeated_tool, repeated_count = _claude_current_turn_repeated_tool_call(body)
        if repeated_count >= CLAUDE_REPEAT_TOOL_CALL_THRESHOLD:
            print(
                "[shim] Claude repeated-tool hard stop "
                f"tool={repeated_tool} repeats={repeated_count}",
                flush=True,
            )
        repair_stats = _repair_claude_tool_rounds(chat_body)
        if any(repair_stats.values()):
            print(
                "[shim] Claude tool history repaired "
                f"paired={repair_stats['paired']} "
                f"dropped_calls={repair_stats['dropped_calls']} "
                f"dropped_results={repair_stats['dropped_results']} "
                f"moved_results={repair_stats['moved_results']}",
                flush=True,
            )
        if claude_tool_count >= CLAUDE_LOOP_BREAK_TOOL_THRESHOLD:
            print(
                f"[shim] Claude loop breaker injected after {claude_tool_count} tool calls",
                flush=True,
            )
        chat_body["stream"] = True
        if not chat_body.get("tools") and "parallel_tool_calls" in chat_body:
            del chat_body["parallel_tool_calls"]

        headers = {
            "Authorization": f"Bearer {claude_key}",
            "Content-Type": "application/json",
        }

        session = await self._get_session()
        response = prepared_response or _sse_response()
        model_name = claude_model or response_model_override or _configured_claude_gateway_model()
        repeated_tool, repeated_count = _claude_current_turn_repeated_tool_call(body)
        repeated_tool_hard_stop = repeated_count >= CLAUDE_REPEAT_TOOL_CALL_THRESHOLD
        tool_types = {} if repeated_tool_hard_stop else _build_tool_types(body)
        state = ResponsesStreamState(
            model_name,
            tool_types,
            usage_finalizer=lambda usage, charge_key: self._attach_usage_cost(
                request,
                usage,
                model_name=model_name,
                provider="claude-gateway",
                charge_key=charge_key,
            ) or usage,
            source_tag=_claude_source_tag(model_name),
            block_tool_calls=repeated_tool_hard_stop,
            blocked_tool_name=repeated_tool,
        )
        state_started = False
        if prepared_response is None and request is not None:
            await response.prepare(request)
            await _safe_write(response, b": codex-shim connected\n\n")
        if request is not None:
            await state.start(response)
            state_started = True
        t0 = time.time()
        try:
            if request is None:
                import asyncio

                upstream = await asyncio.wait_for(
                    session.post(claude_url, json=chat_body, headers=headers),
                    timeout=90,
                )
            else:
                upstream = await _await_with_sse_heartbeats(
                    session.post(claude_url, json=chat_body, headers=headers),
                    response,
                    timeout=90,
                )
        except Exception as e:
            print(f"[shim] Claude gateway failed: {e}", flush=True)
            if state_started:
                visible_message = f"Claude 网关请求失败：{e}"
                await _write_sse(
                    response,
                    {
                        "type": "error",
                        "error": {
                            "type": "server_error",
                            "message": f"Claude gateway request failed before streaming began: {e}",
                        },
                    },
                )
                await state.write_chat_delta(
                    response,
                    {
                        "choices": [
                            {
                                "delta": {
                                    "content": visible_message,
                                }
                            }
                        ]
                    },
                )
                await state.finish(response)
                try:
                    await response.write_eof()
                except Exception:
                    pass
                return response
            return None

        t1 = time.time()
        print(
            f"[shim] CLAUDE gateway status={upstream.status} "
            f"elapsed={t1-t0:.2f}s model={claude_model}",
            flush=True,
        )

        err_text = ""
        if upstream.status >= 400:
            err_text = await upstream.text()
            if upstream.status == 400 and _is_claude_tool_pairing_error(err_text):
                upstream.release()
                strict_stats = _repair_claude_tool_rounds(
                    chat_body,
                    strip_all_tool_history=True,
                )
                print(
                    "[shim] Claude tool-pairing 400; retrying once without "
                    "historical tool rounds "
                    f"dropped_calls={strict_stats['dropped_calls']} "
                    f"dropped_results={strict_stats['dropped_results']}",
                    flush=True,
                )
                retry_started = time.time()
                try:
                    if request is None:
                        upstream = await asyncio.wait_for(
                            session.post(
                                claude_url,
                                json=chat_body,
                                headers=headers,
                            ),
                            timeout=90,
                        )
                    else:
                        upstream = await _await_with_sse_heartbeats(
                            session.post(
                                claude_url,
                                json=chat_body,
                                headers=headers,
                            ),
                            response,
                            timeout=90,
                        )
                    print(
                        f"[shim] CLAUDE gateway retry status={upstream.status} "
                        f"elapsed={time.time()-retry_started:.2f}s "
                        f"model={claude_model}",
                        flush=True,
                    )
                    err_text = (
                        await upstream.text()
                        if upstream.status >= 400
                        else ""
                    )
                except Exception as retry_error:
                    print(
                        f"[shim] Claude gateway retry failed: {retry_error}",
                        flush=True,
                    )
                    err_text = str(retry_error)

        if upstream.status >= 400:
            print(f"[shim] Claude gateway error: {err_text[:300]}", flush=True)
            if state_started:
                visible_message = f"Claude 当前不可用：HTTP {upstream.status}。"
                if "kiro-cli login" in err_text or "Token expired" in err_text:
                    visible_message = "Claude 当前不可用：登录态已过期，请先运行 `kiro-cli login` 后再重试。"
                await _write_sse(
                    response,
                    {
                        "type": "error",
                        "error": {
                            "type": "server_error",
                            "message": f"Claude gateway returned HTTP {upstream.status}: {err_text[:300]}",
                        },
                    },
                )
                await state.write_chat_delta(
                    response,
                    {
                        "choices": [
                            {
                                "delta": {
                                    "content": visible_message,
                                }
                            }
                        ]
                    },
                )
                await state.finish(response)
                try:
                    await response.write_eof()
                except Exception:
                    pass
                return response
            return None

        chunk_count = 0
        pending_content = ""
        try:
            if not state_started:
                await state.start(response)
                state_started = True
            async for line in _sse_lines(upstream):
                if line == "[DONE]":
                    print(f"[shim] CLAUDE stream done, chunks={chunk_count} content_len={len(state.message_text)}", flush=True)
                    break
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                if chunk_count == 0:
                    print(f"[shim] CLAUDE first delta keys: {list(delta.keys())} finish_reason={choices[0].get('finish_reason')}", flush=True)
                chunk_count += 1
                content = delta.get("content")
                if isinstance(content, str) and not state._source_tag_injected:
                    pending_content += content
                    delta = dict(delta)
                    delta.pop("content", None)
                    candidate = pending_content.strip().lower()
                    if candidate and not "(empty placeholder)".startswith(candidate):
                        delta["content"] = pending_content
                        pending_content = ""
                    chunk = dict(chunk)
                    chunk["choices"] = [dict(choices[0], delta=delta)]
                await state.write_chat_delta(response, chunk)
            if pending_content:
                if pending_content.strip().lower() == "(empty placeholder)":
                    if not state.tool_calls:
                        await state.write_chat_delta(
                            response,
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "content": "Claude 未生成有效回复，请重试本轮。"
                                        }
                                    }
                                ]
                            },
                        )
                else:
                    await state.write_chat_delta(
                        response,
                        {
                            "choices": [
                                {"delta": {"content": pending_content}}
                            ]
                        },
                    )
            if not state.message_text.strip() and not state.tool_calls:
                print(
                    f"[shim] Claude gateway produced no assistant text; injecting fallback message (chunks={chunk_count})",
                    flush=True,
                )
                await state.write_chat_delta(
                    response,
                    {
                        "choices": [
                            {
                                "delta": {
                                    "content": "Claude 本轮没有返回可显示的正文内容，请直接重试本轮，或缩短上下文后再试。"
                                }
                            }
                        ]
                    },
                )
            await state.finish(response)
        except ClientDisconnected:
            pass
        finally:
            upstream.release()

        try:
            await response.write_eof()
        except Exception:
            pass
        return response

    async def _openai_api_fallback(
        self,
        request: web.Request,
        body: dict[str, Any],
        response_model_override: str | None = None,
        prepared_response: web.StreamResponse | None = None,
    ) -> web.StreamResponse:
        """Fallback to OpenAI official API when ChatGPT passthrough fails."""
        import os
        OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")
        # Use the model from the original Codex request (what user selected in Codex UI)
        OPENAI_MODEL = body.get("model") or os.environ.get("CODEX_SHIM_OPENAI_FALLBACK_MODEL", "gpt-5.6-sol")

        if not OPENAI_KEY:
            if prepared_response is not None:
                await _write_sse(
                    prepared_response,
                    {
                        "type": "error",
                        "error": {
                            "type": "server_error",
                            "message": "ChatGPT and Claude failed; no OPENAI_API_KEY is configured",
                        },
                    },
                )
                try:
                    await prepared_response.write_eof()
                except Exception:
                    pass
                return prepared_response
            raise web.HTTPServiceUnavailable(text="ChatGPT failed and no OPENAI_API_KEY set for fallback")

        # Convert responses-format to chat completions format
        chat_body = responses_to_chat(body, OPENAI_MODEL)
        chat_body["stream"] = True
        # Remove parallel_tool_calls when no tools are present (OpenAI rejects it)
        if not chat_body.get("tools") and "parallel_tool_calls" in chat_body:
            del chat_body["parallel_tool_calls"]

        headers = {
            "Authorization": f"Bearer {OPENAI_KEY}",
            "Content-Type": "application/json",
        }

        url = "https://api.openai.com/v1/chat/completions"
        session = await self._get_session()
        t0 = time.time()

        try:
            upstream = await session.post(url, json=chat_body, headers=headers)
        except Exception as e:
            print(f"[shim] OpenAI API fallback failed: {e}", flush=True)
            raise web.HTTPServiceUnavailable(text=f"Both ChatGPT and OpenAI API failed: {e}")

        t1 = time.time()
        print(f"[shim] FALLBACK OpenAI API status={upstream.status} elapsed={t1-t0:.2f}s model={OPENAI_MODEL}", flush=True)

        if upstream.status >= 400:
            err_text = await upstream.text()
            print(f"[shim] OpenAI API error: {err_text[:300]}", flush=True)
            raise web.HTTPServiceUnavailable(text=f"OpenAI API returned {upstream.status}: {err_text[:200]}")

        # Stream SSE back using ResponsesStreamState (handles text + tool_calls)
        response = prepared_response or _sse_response()
        if prepared_response is None:
            await response.prepare(request)

        model_name = response_model_override or "gpt-5.6-sol"
        tool_types = _build_tool_types(body)
        state = ResponsesStreamState(
            model_name,
            tool_types,
            usage_finalizer=lambda usage, charge_key: self._attach_usage_cost(
                request,
                usage,
                model_name=model_name,
                provider="openai-api",
                charge_key=charge_key,
            ) or usage,
        )

        chunk_count = 0
        source_injected = False
        try:
            await state.start(response)
            async for line in _sse_lines(upstream):
                if line == "[DONE]":
                    print(f"[shim] FALLBACK stream done, chunks={chunk_count} content_len={len(state.message_text)}", flush=True)
                    break
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    print(f"[shim] FALLBACK bad json: {line[:100]}", flush=True)
                    continue
                choices = chunk.get("choices", [])
                if not choices:
                    if chunk_count == 0:
                        print(f"[shim] FALLBACK no choices in chunk: {line[:200]}", flush=True)
                    continue
                delta = choices[0].get("delta", {})
                if chunk_count == 0:
                    print(f"[shim] FALLBACK first delta keys: {list(delta.keys())} finish_reason={choices[0].get('finish_reason')}", flush=True)
                chunk_count += 1
                # Inject source indicator before first text content
                if not source_injected and delta.get("content"):
                    source_injected = True
                    await state.write_chat_delta(
                        response,
                        {"choices": [{"delta": {"content": "[OpenAI API] "}}]},
                    )
                await state.write_chat_delta(response, chunk)
            await state.finish(response)
        except ClientDisconnected:
            pass
        finally:
            upstream.release()

        try:
            await response.write_eof()
        except Exception:
            pass
        return response

    async def _chatgpt_compact_passthrough(
        self,
        request: web.Request,
        body: dict[str, Any],
        upstream_model: str | None = None,
    ) -> web.StreamResponse:
        session = await self._get_session()
        access_token, account_id = await self._chatgpt_auth_tokens(session)
        forwarded = _sanitize_chatgpt_passthrough_body(body)
        requested_model = str(forwarded.get("model") or CHATGPT_MODEL_SLUG)
        original_model = (
            upstream_model
            or (
                chatgpt_upstream_model(requested_model)
                if is_chatgpt_passthrough_slug(requested_model)
                else CHATGPT_MODEL_SLUG
            )
        )
        forwarded["model"] = original_model
        forwarded.pop("stream", None)
        forwarded.pop("store", None)
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "OpenAI-Beta": "responses=2026-02-06",
            "originator": "codex_cli_rs",
            "chatgpt-account-id": account_id,
            "session_id": request.headers.get("session_id", ""),
        }
        url = "https://chatgpt.com/backend-api/codex/responses/compact"
        import asyncio as _asyncio
        from aiohttp import ClientConnectorError, ServerDisconnectedError, ClientOSError

        # Honor an explicitly selected ChatGPT model first. The configured
        # default remains a capacity fallback for compatible requests.
        # Fallback models will be added dynamically if "at capacity" error is detected
        models_to_try = [original_model]
        # Same pin-model guard as _chatgpt_passthrough: skip default fallback
        # when the caller explicitly requested a specific model.
        if CHATGPT_MODEL_SLUG != original_model and upstream_model is None:
            models_to_try.append(CHATGPT_MODEL_SLUG)
        capacity_fallbacks_added = False

        model_idx = 0
        history_retries = 0
        auth_refresh_attempted = False
        while model_idx < len(models_to_try):
            try_model = models_to_try[model_idx]
            forwarded["model"] = try_model
            t0 = time.time()
            max_retries = 5
            model_failed = False
            upstream = None
            for attempt in range(max_retries):
                try:
                    upstream = await session.post(url, json=forwarded, headers=headers)
                except (ClientConnectorError, ServerDisconnectedError, ClientOSError, ConnectionResetError) as e:
                    if attempt < max_retries - 1:
                        print(f"[shim] compact connection error, resetting session (attempt {attempt+1}): {e}", flush=True)
                        session = await self._reset_session()
                        await _asyncio.sleep(1)
                        t0 = time.time()
                        continue
                    model_failed = True
                    break
                t1 = time.time()
                print(f"[shim] POST /codex/responses/compact status={upstream.status} elapsed={t1-t0:.2f}s attempt={attempt+1} model={try_model}", flush=True)
                if upstream.status == 401 and not auth_refresh_attempted:
                    auth_refresh_attempted = True
                    rejected_token = access_token
                    await upstream.text()
                    try:
                        access_token, account_id = await self._chatgpt_auth_tokens(
                            session,
                            force_refresh=True,
                            rejected_access_token=rejected_token,
                        )
                    except web.HTTPUnauthorized as exc:
                        print(f"[shim] compact auth refresh unavailable: {exc.text}", flush=True)
                        model_failed = True
                        break
                    headers["Authorization"] = f"Bearer {access_token}"
                    headers["chatgpt-account-id"] = account_id
                    print("[shim] Retrying compact request after OAuth refresh", flush=True)
                    t0 = time.time()
                    continue
                if upstream.status in (429, 503, 529):
                    body_text = await upstream.text()
                    if "usage_limit_reached" in body_text:
                        print(f"\n{'='*60}", flush=True)
                        print(f"[shim] ⚠️  ChatGPT USAGE LIMIT REACHED for {try_model} (compact)", flush=True)
                        print(f"{'='*60}\n", flush=True)
                        model_failed = True
                        break
                    if attempt < max_retries - 1:
                        wait = 2 ** attempt + 1
                        print(f"[shim] retrying in {wait}s: {body_text[:200]}", flush=True)
                        await _asyncio.sleep(wait)
                        t0 = time.time()
                        continue
                    model_failed = True
                    break
                if upstream.status >= 400:
                    err_text = await upstream.text()
                    if upstream.status == 400 and history_retries < 2 and attempt + 1 < max_retries:
                        repaired = _recover_encrypted_history(
                            forwarded, err_text, repeated=history_retries > 0)
                        if repaired is not None:
                            history_retries += 1
                            forwarded = repaired
                            print(f'[shim] Retrying same model after reasoning rejection ({history_retries}/2)', flush=True)
                            continue
                        repaired = _recover_missing_input_content(forwarded, err_text)
                        if repaired is not None:
                            history_retries += 1
                            forwarded = repaired
                            print(f'[shim] Retrying same model after missing input content ({history_retries}/2)', flush=True)
                            continue
                    # Check for "at capacity" error and add limited fallback models (up to gpt-5.3-codex)
                    if "at capacity" in err_text.lower() and not capacity_fallbacks_added and upstream_model is None:
                        capacity_fallbacks_added = True
                        for fb_model in ("gpt-5.5", "gpt-5.4", "gpt-5.3-codex"):
                            if fb_model not in models_to_try:
                                models_to_try.append(fb_model)
                        print(f"[shim] compact: Model at capacity, added fallbacks: {models_to_try}", flush=True)
                    model_failed = True
                    break
                break

            if not model_failed:
                break
            model_idx += 1
            if model_idx < len(models_to_try):
                print(f"[shim] compact: trying next model: {models_to_try[model_idx]}", flush=True)
                continue
            # All models exhausted — return last error
            if upstream:
                return await _error_response(upstream)
            raise web.HTTPBadGateway(text="All ChatGPT models failed (compact)")

        payload = await upstream.json(content_type=None)
        _log_chatgpt_usage(
            "/v1/responses/compact",
            try_model,
            False,
            payload.get("usage") if isinstance(payload, dict) else None,
        )
        _rewrite_response_model(payload, original_model or None)
        if isinstance(payload, dict):
            payload = self._attach_cost_to_responses_payload(
                request,
                payload,
                model_name=str(payload.get("model") or original_model or ""),
                provider="chatgpt",
            )
        return web.json_response(payload)

    async def _cursor_passthrough(
        self,
        request: web.Request,
        body: dict[str, Any],
        response_model_override: str | None = None,
        upstream_model: str | None = None,
        force_non_stream: bool = False,
    ) -> web.StreamResponse:
        """Route Composer through cursor-agent using Cursor subscription login."""
        if not cursor_passthrough_available():
            raise web.HTTPUnauthorized(
                text="Cursor subscription auth unavailable. Run `cursor-agent login`, then retry."
            )
        slug = response_model_override or CURSOR_MODEL_SLUG
        upstream = upstream_model or cursor_upstream_model(slug)
        prompt = build_cursor_prompt(body)
        stream = bool(body.get("stream")) and not force_non_stream

        if not stream:
            text = ""
            usage: dict[str, Any] | None = None
            async for event in iter_cursor_agent_events(prompt, upstream):
                if event["type"] == "completed":
                    text = str(event.get("text") or text)
                elif event["type"] == "usage":
                    usage = event.get("usage") if isinstance(event.get("usage"), dict) else None
                elif event["type"] == "error":
                    raise web.HTTPBadGateway(text=str(event.get("message") or "cursor-agent failed"))
            payload: dict[str, Any] = {
                "id": f"resp_{int(time.time() * 1000)}",
                "object": "response",
                "model": slug,
                "status": "completed",
                "output": [
                    {
                        "id": "msg_0",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    }
                ],
            }
            normalized_usage = normalize_responses_usage(usage)
            if normalized_usage:
                payload["usage"] = normalized_usage
                payload = self._attach_cost_to_responses_payload(
                    request,
                    payload,
                    model_name=slug,
                    provider="cursor-subscription",
                    charge_key=str(payload.get("id") or ""),
                )
            return web.json_response(payload)

        response = _sse_response()
        await response.prepare(request)
        tool_types = _build_tool_types(body)
        state = ResponsesStreamState(
            slug,
            tool_types,
            usage_finalizer=lambda usage, charge_key: self._attach_usage_cost(
                request,
                usage,
                model_name=slug,
                provider="cursor-subscription",
                charge_key=charge_key,
            ) or usage,
        )
        try:
            await state.start(response)
            async for event in iter_cursor_agent_events(prompt, upstream):
                if event["type"] == "text_delta":
                    await state.write_chat_delta(
                        response,
                        {"choices": [{"delta": {"content": event["delta"]}}]},
                    )
                elif event["type"] == "usage":
                    normalized_usage = normalize_responses_usage(event.get("usage"))
                    if normalized_usage:
                        state.usage = normalized_usage
                elif event["type"] == "error":
                    message = str(event.get("message") or "cursor-agent failed")
                    await state.write_chat_delta(
                        response,
                        {"choices": [{"delta": {"content": message}}]},
                    )
                    break
            await state.finish(response)
        except ClientDisconnected:
            pass
        except Exception as exc:
            print(f"[err] cursor passthrough {slug}: {exc}", flush=True)
            raise web.HTTPBadGateway(text=str(exc)) from exc
        try:
            await response.write_eof()
        except Exception:
            pass
        return response

    # ------------------------------------------------------------------
    # Auto Router
    # ------------------------------------------------------------------
    def _active_router(self):
        """Return the RouterConfig only when enabled and at least one candidate
        backend is usable, so discovery never advertises a dead Auto entry."""
        config = self.settings.load_router()
        if config and router_module.router_is_active(config, available_model_slugs(self.settings.load())):
            return config
        return None

    async def _maybe_apply_auto_router(self, body: dict[str, Any]) -> dict[str, Any]:
        """If the request targets the Auto Router slug, classify the task and
        rewrite ``model`` to the concrete backend that should handle it. Any
        failure leaves the body untouched so the request still routes normally."""
        config = self.settings.load_router()
        if not config or not config.effective_enabled:
            return body
        if str(body.get("model") or "") != config.slug:
            return body
        resolved = await self._resolve_auto_model(config, body)
        if resolved and resolved != config.slug:
            if router_module.router_log_enabled():
                print(f"[router] {config.slug} -> {resolved}", flush=True)
            new_body = dict(body)
            new_body["model"] = resolved
            return new_body
        return body

    async def _resolve_auto_model(self, config, body: dict[str, Any]) -> str | None:
        models = self.settings.load()
        candidates = router_module.filter_available(config, available_model_slugs(models))
        if not candidates:
            return None
        classify = None
        if config.classifier:
            classifier_model = self.settings.by_slug_or_model(config.classifier)
            if (
                classifier_model is not None
                and byok_model_has_credentials(classifier_model)
                and (classifier_model.is_openai_chat or classifier_model.is_anthropic)
            ):
                classify = self._make_classifier(classifier_model, config)
        log = (lambda message: print(message, flush=True)) if router_module.router_log_enabled() else None
        resolved, _info = await router_module.resolve_auto(config, candidates, body, classify, log=log)
        return resolved or router_module.fallback_slug(
            config, candidates, has_image_task=router_module.has_images(body)
        )

    def _make_classifier(self, model: ShimModel, config):
        timeout = ClientTimeout(total=config.timeout + 5, sock_connect=config.timeout, sock_read=config.timeout)

        async def classify(system_prompt: str, user_content: str) -> str:
            async with ClientSession(timeout=timeout) as session:
                if model.is_anthropic:
                    url = _join_url(model.base_url, "/messages")
                    payload = {
                        "model": model.model,
                        "max_tokens": config.max_tokens,
                        "system": system_prompt,
                        "messages": [{"role": "user", "content": user_content}],
                    }
                    upstream = await session.post(url, json=payload, headers=_anthropic_headers(model))
                    upstream.raise_for_status()
                    data = await upstream.json(content_type=None)
                    return _anthropic_text(data)
                url = _join_url(model.base_url, "/chat/completions")
                payload = {
                    "model": model.model,
                    "stream": False,
                    "temperature": 0,
                    "max_tokens": config.max_tokens,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                }
                upstream = await session.post(url, json=payload, headers=_openai_headers(model))
                upstream.raise_for_status()
                data = await upstream.json(content_type=None)
                message = (data.get("choices") or [{}])[0].get("message") or {}
                return str(message.get("content") or "")

        return classify

    def _workbuddy_model(self, requested: str) -> ShimModel | None:
        route = self.settings.by_slug_or_model(requested)
        if route is not None or not requested.startswith("workbuddy-"):
            return route

        model_id = requested.removeprefix("workbuddy-")
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", model_id, re.IGNORECASE):
            return None

        profiles = [
            model
            for model in self.settings.load()
            if model.slug.startswith("workbuddy-")
            and model.is_openai_chat
            and byok_model_has_credentials(model)
        ]
        connections = {
            (model.provider, model.base_url, model.api_key, tuple(sorted(model.extra_headers.items())))
            for model in profiles
        }
        if not profiles or len(connections) != 1:
            return None

        profile = profiles[0]
        raw = dict(profile.raw)
        raw.update({"slug": requested, "model": model_id, "display_name": model_id})
        return ShimModel(
            slug=requested,
            model=model_id,
            display_name=model_id,
            provider=profile.provider,
            base_url=profile.base_url,
            api_key=profile.api_key,
            index=profile.index,
            max_context_limit=profile.max_context_limit,
            max_output_tokens=profile.max_output_tokens,
            no_image_support=profile.no_image_support,
            extra_headers=profile.extra_headers,
            raw=raw,
        )

    def _route(self, body: dict[str, Any]) -> ShimModel:
        requested = str(body.get("model") or "")
        route = self._workbuddy_model(requested)
        if route is None:
            raise web.HTTPNotFound(text=f"Unknown model slug/model: {requested}")
        if not byok_model_has_credentials(route):
            raise web.HTTPUnauthorized(text=_missing_api_key_message(route))
        return route

    async def _stream_gemini(self, request, session, route, body, url, headers):
        response = _sse_response()
        await response.prepare(request)
        types = _build_tool_types(body)
        types.update(dict.fromkeys(request.get(_GEMINI_CUSTOM, {}), 'custom'))
        state = ResponsesStreamState(
            route.slug, types, source_tag=_claude_source_tag(route.model),
            usage_finalizer=lambda usage, charge_key: self._attach_usage_cost(
                request, usage, model_name=route.model, provider=route.provider,
                raw=route.raw, charge_key=charge_key),
        )

        async def consume():
            async with await _gemini_request(session, url, headers, body) as upstream:
                if upstream.status == 429:
                    try:
                        payload = await upstream.json(content_type=None)
                    except (ValueError, ClientError):
                        payload = None
                    return quota_message(upstream.headers, payload)
                if upstream.status != 200:
                    return f'Gemini API HTTP {upstream.status}'
                finished = False
                async for line in _sse_lines(upstream):
                    if line == '[DONE]':
                        break
                    if not line:
                        continue
                    event = json.loads(line)
                    if not isinstance(event, dict) or 'error' in event:
                        return 'Gemini API stream error'
                    choices = event.get('choices') or []
                    if choices and choices[0].get('finish_reason'):
                        if choices[0]['finish_reason'] not in ('stop', 'tool_calls'):
                            return 'Gemini generation incomplete'
                        finished = True
                    self._gemini_calls.capture(route.model, event)
                    await state.write_chat_delta(response, event)
                if not finished:
                    return 'Gemini stream ended before finish_reason'

        try:
            await state.start(response)
            try:
                error = await _await_with_sse_heartbeats(
                    consume(), response, timeout=self.timeout.total or 300, interval=_GEMINI_HEARTBEAT)
            except TimeoutError:
                error = 'Gemini API timeout'
            except (ClientError, ValueError, KeyError, AttributeError, TypeError):
                error = 'Gemini API interrupted or invalid stream'
            if error:
                failed = state._response('failed')
                failed['error'] = {'code': 'gemini_upstream_error', 'message': error}
                await _write_sse(response, {'type': 'response.failed', 'response': failed})
            else:
                await state.finish(response)
            await response.write_eof()
        except (ClientDisconnected, ConnectionResetError):
            pass
        return response

    async def _post_openai_chat(
        self, request: web.Request, route: ShimModel, body: dict[str, Any], as_responses: bool
    ) -> web.StreamResponse:
        url = _join_url(route.base_url, "/chat/completions")
        headers = _openai_headers(route)
        if route.slug == 'gemini':
            self._gemini_calls.restore(route.model, body['messages'])
        else:
            _dump_debug_request(route.slug, url, body)
        async with ClientSession(timeout=self.timeout) as session:
            if route.slug == 'gemini':
                if as_responses and body.get('stream'):
                    return await self._stream_gemini(request, session, route, body, url, headers)
                upstream = await _gemini_request(session, url, headers, body)
            else:
                upstream = await session.post(url, json=body, headers=headers)
            if route.slug == 'gemini' and 300 <= upstream.status < 400:
                raise web.HTTPBadGateway(text='Unexpected upstream redirect')
            if upstream.status >= 400:
                return await _error_response(upstream, slug=route.slug)
            if body.get("stream"):
                return await self._stream_openai_chat(request, upstream, route, as_responses, body)
            payload = await upstream.json(content_type=None)
        if as_responses:
            tool_types = _build_tool_types(body)
            if route.slug == 'gemini':
                self._gemini_calls.capture(route.model, payload)
                tool_types.update(dict.fromkeys(request.get(_GEMINI_CUSTOM, {}), 'custom'))
            payload = chat_completion_to_response(payload, route.model, tool_types)
            if route.slug == 'gemini':
                for item in payload.get('output', []):
                    if item.get('type') == 'custom_tool_call' and 'arguments' in item:
                        item['input'] = _custom_tool_input(item.pop('arguments'))
            if isinstance(payload, dict):
                payload = self._attach_cost_to_responses_payload(
                    request,
                    payload,
                    model_name=route.model,
                    provider=route.provider,
                    raw=route.raw,
                )
            intercepted = _maybe_intercept_web_search(payload)
            return web.json_response(intercepted or payload)
        if isinstance(payload, dict):
            payload = self._attach_cost_to_chat_payload(
                request,
                payload,
                model_name=route.model,
                provider=route.provider,
                raw=route.raw,
            )
        return web.json_response(payload)

    async def _post_openai_chat_as_anthropic(
        self, request: web.Request, route: ShimModel, body: dict[str, Any]
    ) -> web.StreamResponse:
        url = _join_url(route.base_url, "/chat/completions")
        headers = _openai_headers(route)
        _dump_debug_request(route.slug, url, body)
        async with ClientSession(timeout=self.timeout) as session:
            upstream = await session.post(url, json=body, headers=headers)
            if upstream.status >= 400:
                return await _anthropic_error_response(upstream)
            if body.get("stream"):
                return await self._stream_openai_chat_as_anthropic(request, upstream, route)
            payload = await upstream.json(content_type=None)
        converted = chat_completion_to_anthropic_message(payload, route.slug)
        if isinstance(converted, dict):
            converted = self._attach_cost_to_anthropic_payload(
                request,
                converted,
                model_name=route.model,
                provider=route.provider,
                raw=route.raw,
            )
        return web.json_response(converted)

    async def _post_anthropic(
        self, request: web.Request, route: ShimModel, body: dict[str, Any], as_responses: bool
    ) -> web.StreamResponse:
        url = _join_url(route.base_url, "/messages")
        headers = _anthropic_headers(route)
        async with ClientSession(timeout=self.timeout) as session:
            upstream = await session.post(url, json=body, headers=headers)
            if upstream.status >= 400:
                return await _error_response(upstream)
            if body.get("stream"):
                return await self._stream_anthropic(request, upstream, route, as_responses, body)
            payload = await upstream.json(content_type=None)
        if as_responses:
            tool_types = _build_tool_types(body)
            payload = anthropic_to_response(payload, route.slug, tool_types)
            payload = _ensure_source_tag_on_response_completed(payload, _claude_source_tag(route.model))
            payload = self._attach_cost_to_responses_payload(
                request,
                payload,
                model_name=route.model,
                provider=route.provider,
                raw=route.raw,
                charge_key=str(payload.get("id") or ""),
            )
            intercepted = _maybe_intercept_web_search(payload)
            return web.json_response(intercepted or payload)
        converted = anthropic_to_chat_response(payload, route.slug)
        if isinstance(converted, dict):
            converted = self._attach_cost_to_chat_payload(
                request,
                converted,
                model_name=route.model,
                provider=route.provider,
                raw=route.raw,
            )
        return web.json_response(converted)

    @staticmethod
    def _bedrock_chunks_to_anthropic_message(chunks: list, model: str) -> dict:
        """Reassemble Bedrock streaming chunks into a single Anthropic message dict."""
        import json as _json
        content: list = []
        stop_reason = "end_turn"
        usage: dict = {}
        for chunk in chunks:
            ctype = chunk.get("type")
            if ctype == "message_start":
                msg = chunk.get("message") or {}
                usage = dict(msg.get("usage") or {})
                model = msg.get("model") or model
            elif ctype == "content_block_start":
                block = dict(chunk.get("content_block") or {})
                content.append(block)
            elif ctype == "content_block_delta":
                idx = chunk.get("index", 0)
                delta = chunk.get("delta") or {}
                if idx < len(content):
                    dtype = delta.get("type")
                    if dtype == "text_delta":
                        content[idx]["text"] = content[idx].get("text", "") + delta.get("text", "")
                    elif dtype == "thinking_delta":
                        content[idx]["thinking"] = content[idx].get("thinking", "") + delta.get("thinking", "")
                    elif dtype == "signature_delta":
                        content[idx]["signature"] = content[idx].get("signature", "") + delta.get("signature", "")
                    elif dtype == "input_json_delta":
                        content[idx]["_raw_input"] = content[idx].get("_raw_input", "") + delta.get("partial_json", "")
            elif ctype == "content_block_stop":
                idx = chunk.get("index", 0)
                if idx < len(content) and "_raw_input" in content[idx]:
                    try:
                        content[idx]["input"] = _json.loads(content[idx].pop("_raw_input"))
                    except Exception:
                        content[idx]["input"] = {}
            elif ctype == "message_delta":
                d = chunk.get("delta") or {}
                stop_reason = d.get("stop_reason") or stop_reason
                u = chunk.get("usage") or {}
                usage.update(u)
        return {
            "id": f"msg_bedrock_{int(time.time() * 1000)}",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": usage,
        }

    def _route_bedrock_opus(self, model_id: str) -> "ShimModel | None":
        """Find a configured Bedrock ShimModel matching model_id.

        Falls back to the first available bedrock model if no exact match.
        """
        models = self.settings.load()
        bedrock = [m for m in models if m.is_bedrock]
        exact = next((m for m in bedrock if m.model == model_id), None)
        if exact:
            return exact
        # Accept prefix match: us.anthropic.claude-opus-4-8 matches claude-opus-4-8
        suffix = model_id.split(".")[-1] if "." in model_id else model_id
        partial = next((m for m in bedrock if suffix in m.model), None)
        return partial or (bedrock[0] if bedrock else None)

    @staticmethod
    def _sanitize_bedrock_messages(messages: Any) -> Any:
        """Drop replayed thinking blocks/signatures for Bedrock.

        Bedrock validates historical thinking blocks more strictly than the
        direct Anthropic API and rejects replayed signatures from prior turns.
        Preserve regular text + tool flow, but strip thinking-only blocks.

        Additional rules:
        - If an assistant message becomes empty (was thinking-only), drop it.
        - Merge consecutive user messages left by dropped assistant turns.
        - Strip empty-string signature fields Bedrock rejects even on kept blocks.
        """
        if not isinstance(messages, list):
            return messages

        sanitized_messages: list[dict[str, Any]] = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            cloned = dict(msg)
            content = cloned.get("content")
            if isinstance(content, list):
                filtered: list[Any] = []
                for block in content:
                    if not isinstance(block, dict):
                        filtered.append(block)
                        continue
                    btype = block.get("type")
                    if btype in {"thinking", "redacted_thinking"}:
                        continue
                    # Some models emit a signature field on text blocks that
                    # Bedrock rejects; remove it defensively.
                    if "signature" in block:
                        block = {k: v for k, v in block.items() if k != "signature"}
                    filtered.append(block)
                # Drop the message entirely if content is now empty and role is
                # assistant (was a thinking-only turn).
                if not filtered and cloned.get("role") == "assistant":
                    continue
                cloned["content"] = filtered
            sanitized_messages.append(cloned)

        # Merge consecutive same-role messages that may appear after dropping
        # thinking-only assistant turns (e.g. user … user).
        merged: list[dict[str, Any]] = []
        for msg in sanitized_messages:
            if (
                merged
                and merged[-1].get("role") == msg.get("role")
                and isinstance(merged[-1].get("content"), list)
                and isinstance(msg.get("content"), list)
            ):
                merged[-1]["content"].extend(msg["content"])
            else:
                merged.append(msg)
        while merged and isinstance(merged[-1], dict) and merged[-1].get("role") == "assistant":
            merged.pop()
        while merged and isinstance(merged[-1], dict) and merged[-1].get("role") != "user":
            merged.pop()
        return merged

    async def _post_bedrock(
        self, request: web.Request, route: ShimModel, body: dict[str, Any], as_responses: bool,
        source_tag: str | None = None,
    ) -> web.StreamResponse:
        """Invoke an AWS Bedrock model using boto3 with the Anthropic Messages API.

        Bedrock returns standard Anthropic event chunks which are fed directly
        into ResponsesStreamState.write_anthropic_delta (streaming) or
        reassembled into an Anthropic message dict (non-streaming).
        """
        try:
            import boto3  # type: ignore
        except ImportError:
            raise web.HTTPBadGateway(
                text="boto3 is required for the bedrock provider; run: pip install boto3"
            )

        aws_profile = bedrock_aws_profile(route.raw)
        aws_region = bedrock_aws_region(route.raw)
        try:
            session = boto3.Session(profile_name=aws_profile or None)
        except Exception as exc:
            return web.json_response(
                {
                    "error": {
                        "type": "server_error",
                        "code": "bedrock_configuration_error",
                        "message": f"Bedrock initialization failed: {exc}",
                    }
                },
                status=502,
            )

        def _invoke() -> list:
            import json as _json
            from botocore.config import Config as _BotocoreConfig
            client = session.client(
                "bedrock-runtime",
                region_name=aws_region,
                config=_BotocoreConfig(read_timeout=600, connect_timeout=30),
            )
            bedrock_body = {k: v for k, v in body.items() if k != "stream"}
            # Bedrock selects the model via modelId, so the Anthropic Messages
            # body must not repeat a top-level `model` field.
            bedrock_body.pop("model", None)
            bedrock_body.setdefault("anthropic_version", "bedrock-2023-05-31")
            # Bedrock does not support assistant message prefill: the
            # conversation must end with a user message. Strip any trailing
            # assistant turns that Codex appends from the previous turn.
            msgs = bedrock_body.get("messages")
            if isinstance(msgs, list):
                while msgs and isinstance(msgs[-1], dict) and msgs[-1].get("role") == "assistant":
                    msgs = msgs[:-1]
                bedrock_body["messages"] = self._sanitize_bedrock_messages(msgs)
            response = client.invoke_model_with_response_stream(
                modelId=route.model,
                body=_json.dumps(bedrock_body),
                contentType="application/json",
                accept="application/json",
            )
            chunks = []
            chunk_type_counts: dict[str, int] = {}
            for event in response["body"]:
                raw = event.get("chunk", {}).get("bytes", b"")
                if raw:
                    try:
                        parsed = _json.loads(raw)
                        chunks.append(parsed)
                        ctype = str(parsed.get("type") or "unknown")
                        chunk_type_counts[ctype] = chunk_type_counts.get(ctype, 0) + 1
                    except Exception:
                        pass
            print(
                "[shim] Bedrock stream collected"
                f" model={route.model} chunks={len(chunks)} types={chunk_type_counts}",
                flush=True,
            )
            return chunks

        loop = asyncio.get_event_loop()
        model_name = route.slug
        tool_types = _build_tool_types(body)
        print(
            "[shim] Bedrock request start"
            f" model={route.model} stream={bool(body.get('stream'))}"
            f" as_responses={as_responses} tools={len(tool_types)}",
            flush=True,
        )

        if body.get("stream"):
            response = _sse_response()
            await response.prepare(request)
            state = ResponsesStreamState(
                model_name,
                tool_types,
                usage_finalizer=lambda usage, charge_key: self._attach_usage_cost(
                    request,
                    usage,
                    model_name=route.model,
                    provider=route.provider,
                    raw=route.raw,
                    charge_key=charge_key,
                ) or usage,
                source_tag=source_tag,
            )
            try:
                await state.start(response)
                await _safe_write(response, b": codex-shim connected\n\n")
                started_at = time.monotonic()
                chunks = await _await_with_sse_heartbeats(
                    loop.run_in_executor(None, _invoke),
                    response,
                    timeout=60 * 15,
                    interval=1.0,
                )
                print(
                    "[shim] Bedrock stream replay start"
                    f" model={route.model} chunks={len(chunks)}"
                    f" wait_s={time.monotonic() - started_at:.2f}",
                    flush=True,
                )
                source_injected = False
                first_text_delta_emitted = False
                for chunk in chunks:
                    if (
                        source_tag
                        and not source_injected
                        and chunk.get("type") == "content_block_delta"
                        and (chunk.get("delta") or {}).get("type") == "text_delta"
                    ):
                        # Prepend source tag to first text fragment
                        patched = dict(chunk)
                        patched["delta"] = dict(chunk["delta"])
                        patched["delta"]["text"] = source_tag + " " + patched["delta"]["text"]
                        chunk = patched
                        source_injected = True
                    if (
                        not first_text_delta_emitted
                        and chunk.get("type") == "content_block_delta"
                        and (chunk.get("delta") or {}).get("type") == "text_delta"
                    ):
                        first_text_delta_emitted = True
                        print(
                            f"[shim] Bedrock first text delta model={route.model}",
                            flush=True,
                        )
                    await state.write_anthropic_delta(response, chunk)
                await state.finish(response)
                print(
                    "[shim] Bedrock stream completed"
                    f" model={route.model} first_text_delta={first_text_delta_emitted}",
                    flush=True,
                )
            except ClientDisconnected:
                pass
            except Exception as exc:
                print(f"[shim] Bedrock stream failed model={route.model}: {exc}", flush=True)
                if as_responses:
                    failed = state._response("failed")
                    failed["error"] = {
                        "code": "server_error",
                        "message": f"Bedrock invocation failed: {exc}",
                    }
                    try:
                        await _write_sse(
                            response,
                            {"type": "response.failed", "response": failed},
                        )
                        await _write_sse(response, {"type": "done"})
                    except ClientDisconnected:
                        pass
                else:
                    try:
                        await _write_sse(
                            response,
                            {
                                "type": "error",
                                "error": {
                                    "type": "server_error",
                                    "message": f"Bedrock invocation failed: {exc}",
                                },
                            },
                        )
                    except Exception:
                        pass
            try:
                await response.write_eof()
            except Exception:
                pass
            return response

        try:
            chunks = await loop.run_in_executor(None, _invoke)
        except Exception as exc:
            print(f"[shim] Bedrock non-stream failed model={route.model}: {exc}", flush=True)
            raise web.HTTPBadGateway(text=f"Bedrock invocation failed: {exc}")

        # Non-streaming: reassemble and convert
        payload = self._bedrock_chunks_to_anthropic_message(chunks, route.model)
        if source_tag:
            for block in payload.get("content", []):
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    if not block["text"].startswith(source_tag):
                        block["text"] = source_tag + " " + block["text"]
                    break
        if as_responses:
            payload = anthropic_to_response(payload, model_name, tool_types)
            payload = self._attach_cost_to_responses_payload(
                request,
                payload,
                model_name=route.model,
                provider=route.provider,
                raw=route.raw,
                charge_key=str(payload.get("id") or ""),
            )
            return web.json_response(payload)
        return web.json_response(anthropic_to_chat_response(payload, model_name))

    async def _post_anthropic_messages(
        self, request: web.Request, route: ShimModel, body: dict[str, Any]
    ) -> web.StreamResponse:
        url = _join_url(route.base_url, "/messages")
        headers = _anthropic_headers(route)
        async with ClientSession(timeout=self.timeout) as session:
            upstream = await session.post(url, json=body, headers=headers)
            if upstream.status >= 400:
                return await _error_response(upstream, slug=route.slug)
            if body.get("stream"):
                return await self._stream_raw_sse(
                    request,
                    upstream,
                    route.slug,
                    model_name=route.model,
                    provider=route.provider,
                    raw=route.raw,
                )
            payload = await upstream.json(content_type=None)
        if isinstance(payload, dict):
            payload["model"] = route.slug
            payload = self._attach_cost_to_anthropic_payload(
                request,
                payload,
                model_name=route.model,
                provider=route.provider,
                raw=route.raw,
            )
        return web.json_response(payload)

    async def _stream_openai_chat(
        self, request: web.Request, upstream, route: ShimModel, as_responses: bool, body: dict[str, Any] | None = None
    ) -> web.StreamResponse:
        response = _sse_response()
        await response.prepare(request)
        stream_usage: dict[str, Any] | None = None
        if as_responses:
            tool_types = _build_tool_types(body) if body else {}
            if route.slug == 'gemini':
                tool_types.update(dict.fromkeys(request.get(_GEMINI_CUSTOM, {}), 'custom'))
            state = ResponsesStreamState(
                route.slug,
                tool_types,
                source_tag=(
                    None
                    if route.slug.startswith(("workbuddy-", "local-"))
                    else _claude_source_tag(route.model)
                ),
                usage_finalizer=lambda usage, charge_key: self._attach_usage_cost(
                    request,
                    usage,
                    model_name=route.model,
                    provider=route.provider,
                    raw=route.raw,
                    charge_key=charge_key,
                ) or usage,
            )
        try:
            if as_responses:
                await state.start(response)
            async for line in _sse_lines(upstream):
                if line == "[DONE]":
                    break
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if as_responses:
                    if route.slug == 'gemini':
                        self._gemini_calls.capture(route.model, event)
                    await state.write_chat_delta(response, event)
                else:
                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        stream_usage = usage
                    await _write_sse(response, event)
            if as_responses:
                await state.finish(response)
            else:
                if isinstance(stream_usage, dict):
                    payload = {"id": f"chatcmpl_cost_{int(time.time() * 1000)}", "usage": stream_usage}
                    payload = self._attach_cost_to_chat_payload(
                        request,
                        payload,
                        model_name=route.model,
                        provider=route.provider,
                        raw=route.raw,
                    )
                    await _write_sse(
                        response,
                        {
                            "id": payload["id"],
                            "object": "chat.completion.chunk",
                            "model": route.slug,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                            "usage": payload.get("usage"),
                        },
                    )
                await _safe_write(response, b"data: [DONE]\n\n")
        except ClientDisconnected:
            pass
        finally:
            upstream.release()
        try:
            await response.write_eof()
        except Exception:
            pass
        return response

    async def _stream_openai_chat_as_anthropic(
        self, request: web.Request, upstream, route: ShimModel
    ) -> web.StreamResponse:
        response = _sse_response()
        await response.prepare(request)
        state = AnthropicMessagesStreamState(
            route.slug,
            usage_finalizer=lambda usage, charge_key: self._attach_usage_cost(
                request,
                usage,
                model_name=route.model,
                provider=route.provider,
                raw=route.raw,
                charge_key=charge_key,
            ) or usage,
        )
        try:
            await state.start(response)
            async for line in _sse_lines(upstream):
                if line == "[DONE]":
                    break
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                await state.write_chat_delta(response, event)
            await state.finish(response)
        except ClientDisconnected:
            pass
        finally:
            upstream.release()
        try:
            await response.write_eof()
        except Exception:
            pass
        return response

    async def _stream_anthropic(
        self, request: web.Request, upstream, route: ShimModel, as_responses: bool, body: dict[str, Any] | None = None
    ) -> web.StreamResponse:
        response = _sse_response()
        await response.prepare(request)
        stream_usage: dict[str, Any] | None = None
        if as_responses:
            tool_types = _build_tool_types(body) if body else {}
            state = ResponsesStreamState(
                route.slug,
                tool_types,
                usage_finalizer=lambda usage, charge_key: self._attach_usage_cost(
                    request,
                    usage,
                    model_name=route.model,
                    provider=route.provider,
                    raw=route.raw,
                    charge_key=charge_key,
                ) or usage,
            )
        try:
            if as_responses:
                await state.start(response)
            async for line in _sse_lines(upstream):
                if line == "[DONE]":
                    break
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if as_responses:
                    await state.write_anthropic_delta(response, event)
                else:
                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        if stream_usage is None:
                            stream_usage = dict(usage)
                        else:
                            stream_usage.update(usage)
                    await _write_sse(response, _anthropic_stream_to_chat_chunk(event, route.slug))
            if as_responses:
                await state.finish(response)
            else:
                if isinstance(stream_usage, dict):
                    payload = {"id": f"chatcmpl_cost_{int(time.time() * 1000)}", "usage": stream_usage}
                    payload = self._attach_cost_to_chat_payload(
                        request,
                        payload,
                        model_name=route.model,
                        provider=route.provider,
                        raw=route.raw,
                    )
                    await _write_sse(
                        response,
                        {
                            "id": payload["id"],
                            "object": "chat.completion.chunk",
                            "model": route.slug,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                            "usage": payload.get("usage"),
                        },
                    )
                await _safe_write(response, b"data: [DONE]\n\n")
        except ClientDisconnected:
            pass
        finally:
            upstream.release()
        try:
            await response.write_eof()
        except Exception:
            pass
        return response

    async def _stream_raw_sse(
        self,
        request: web.Request,
        upstream,
        model_slug: str | None = None,
        *,
        model_name: str | None = None,
        provider: str | None = None,
        raw: dict[str, Any] | None = None,
    ) -> web.StreamResponse:
        response = _sse_response()
        await response.prepare(request)
        try:
            async for line in _sse_lines(upstream):
                if model_slug and line.startswith("{"):
                    try:
                        event = json.loads(line)
                        if isinstance(event, dict) and event.get("type") == "message_start":
                            msg = event.get("message")
                            if isinstance(msg, dict):
                                msg["model"] = model_slug
                        elif (
                            isinstance(event, dict)
                            and event.get("type") == "message_delta"
                            and isinstance(event.get("usage"), dict)
                        ):
                            attached = self._attach_usage_cost(
                                request,
                                event.get("usage"),
                                model_name=model_name or model_slug or "",
                                provider=provider,
                                raw=raw,
                                charge_key=f"{model_slug or 'raw'}:{event.get('type')}",
                            )
                            if isinstance(attached, dict):
                                event["usage"] = {
                                    **dict(event.get("usage") or {}),
                                    **{
                                        key: attached[key]
                                        for key in ("request_cost_usd", "task_cost_usd", "cost_details", "total_tokens")
                                        if key in attached
                                    },
                                }
                        await _write_anthropic_sse(response, event.get("type", "message"), event)
                        continue
                    except json.JSONDecodeError:
                        pass
                await _safe_write(response, f"data: {line}\n\n".encode())
        except ClientDisconnected:
            pass
        finally:
            upstream.release()
        try:
            await response.write_eof()
        except Exception:
            pass
        return response


_DROP_ITEM = object()


def _prime_loopback_platform(request: web.Request) -> str | None:
    header_platform = str(
        request.headers.get("x-codex-shim-platform", "") or ""
    ).strip().lower()
    bearer_identity = request.headers.get("Authorization") == (
        "Bearer local-codex-shim-chatgpt"
    )
    if not header_platform and not bearer_identity:
        return None

    peername = request.transport.get_extra_info("peername") if request.transport else None
    peer_host = peername[0] if isinstance(peername, tuple) and peername else ""
    try:
        is_loopback = ipaddress.ip_address(peer_host).is_loopback
    except ValueError:
        is_loopback = peer_host == "localhost"
    if not is_loopback:
        raise web.HTTPForbidden(
            text="Prime Codex-shim routing identity is loopback-only"
        )
    if bearer_identity:
        return "chatgpt"
    return header_platform


def _check_and_strip_platform_prefix(body: dict[str, Any], *, latest_only=False) -> tuple[dict[str, Any], str | None]:
    """Use the newest platform prefix found in the replayed user prompt history.

    Returns (modified_body, platform) where platform is one of:
    - "deepseek" for [deepseek]
    - "deepseek-pro" for [deepseek-pro]
    - "deepseek-flash" for [deepseek-flash] or [deepseek-v4.1-flash]
    - "chatgpt" for [chatgpt]
    - "chatgpt-web" for [chatgpt-web]
    - "chatgpt-5.4" for [chatgpt-5.4]
    - "chatgpt-5.5" for [chatgpt-5.5]
    - "chatgpt-5.6" for [chatgpt-5.6]
    - "chatgpt-6" for [chatgpt-6]
    - "claude" for [claude], [claud], or [kiro]
    - "claude-4.5" for [claude-4.5]
    - "kimi-k2.7" for [kimi-k2.7] or [kimi-2.7]
    - "kimi-k3" for [kimi-k3] or [kimi-3]
    - "workbuddy-<slug>" for [workbuddy-<slug>] (must match a configured model slug)
    - "local-<model>" for [local-<model>] (must match a configured local model)
    - "gemini" for [gemini]
    - None if no prefix found
    """
    import re
    prefix_pattern = re.compile(
        r'\A[ \t]*\[(gpt-[a-z0-9][a-z0-9._-]*|workbuddy-[a-z0-9][a-z0-9._-]*|local-[a-z0-9][a-z0-9._:-]*|deepseek-flash|deepseek-v4\.1-flash|deepseek-pro|deepseek|chatgpt-web|chatgpt-6|chatgpt-5\.6|chatgpt-5\.5|chatgpt-5\.4|chatgpt|claude-opus-5|claude-opus-4\.8|claude-opus-4\.7|claude-opus-4\.6|claude-4\.5|claude|claud|kiro|kimi-k2\.7|kimi-2\.7|kimi-k3|kimi-3|kimi|grok-4\.6|grok-build|grok|gemini)\][ \t]*',
        re.IGNORECASE,
    )
    # Codex's editor integration wraps the real prompt in an IDE context
    # envelope. A route tag immediately after this exact marker is at the
    # beginning of the user's actual request, despite not being at offset zero
    # of the transport string. Do not search arbitrary inner lines: source
    # snippets and code blocks may legitimately contain tags like "[claude]".
    ide_request_marker = re.compile(r"(?m)^## My request:[ \t]*\r?\n")

    def normalize_platform(value: str) -> str:
        platform = value.lower()
        if platform == "deepseek-v4.1-flash":
            return "deepseek-flash"
        # keep claude-opus-X variants as-is; normalize aliases
        if platform in {"claud", "kiro"}:
            return "claude"
        if platform == "kimi-2.7":
            return "kimi-k2.7"
        if platform == "kimi-3":
            return "kimi-k3"
        return platform

    def strip_all_leading_prefixes(text: str) -> tuple[str, str | None]:
        # prefix_pattern uses \A so it only matches at the true start of the
        # string.  Looping with .match() consumes stacked leading prefixes
        # (e.g. "[deepseek][chatgpt-5.6]") while ignoring any [platform]
        # tokens that appear inside body text, quoted lines, or code blocks.
        head = ""
        remaining = text
        ide_title = "# Context from my IDE setup:"
        if remaining.startswith((ide_title + "\n", ide_title + "\r\n")):
            markers = list(ide_request_marker.finditer(remaining))
            if markers:
                request_marker = markers[-1]
                request_body = remaining[request_marker.end():]
                leading_whitespace = re.match(r"\s*", request_body)
                split_at = request_marker.end() + leading_whitespace.end()
                head = remaining[:split_at]
                remaining = remaining[split_at:]

        last_platform = None
        while True:
            gem = re.match(r'\A[ \t]*\[([a-z0-9.`_-]{1,160})\][ \t]*', remaining, re.I)
            if gem:
                candidate = gem[1].replace('`', '').lower()
                if re.fullmatch(r'(?:gemini|chatgpt-web)(?:-[a-z0-9][a-z0-9._-]{0,119})?', candidate):
                    last_platform = candidate
                    remaining = remaining[gem.end():]
                    continue
            m = prefix_pattern.match(remaining)
            if not m:
                break
            last_platform = normalize_platform(m.group(1))
            remaining = remaining[m.end():]
        if last_platform is None:
            return text.lstrip(), None
        return head + remaining, last_platform

    def strip_request_prefixes(text: str) -> tuple[str, str | None]:
        # Codex can paste the entire manual handoff as a Markdown code block.
        fenced = re.fullmatch(r'```[ \t]*\r?\n[ \t]*\[((?:gemini-web|chatgpt-web)(?:-[a-z0-9._-]+)?)\][ \t]+(.+?)\r?\n```',
                              text.strip(), re.I | re.S)
        if fenced and '```' not in fenced[2]:
            return fenced[2], fenced[1].lower()

        return strip_all_leading_prefixes(text)

    input_data = body.get("input")
    if not input_data:
        return body, None

    # Handle string input
    if isinstance(input_data, str):
        stripped, platform = strip_request_prefixes(input_data)
        if platform:
            new_body = dict(body)
            new_body["input"] = stripped
            return new_body, platform
        return body, None

    # Codex resends the conversation on every turn. Search user messages in
    # reverse order so a newer explicit prefix switches the remembered session
    # platform, even when later synthetic/unprefixed user items are appended.
    if isinstance(input_data, list):
        latest_user = None
        for i in range(len(input_data) - 1, -1, -1):
            item = input_data[i]
            if not isinstance(item, dict):
                continue
            if item.get("role") != "user":
                continue
            if latest_only and latest_user is not None:
                break
            latest_user = i
            content = item.get("content")
            # Handle string content
            if isinstance(content, str):
                stripped, platform = strip_request_prefixes(content)
                if platform:
                    new_body = dict(body)
                    new_input = list(input_data)
                    new_item = dict(item)
                    new_item["content"] = stripped
                    new_input[i] = new_item
                    new_body["input"] = new_input
                    return new_body, platform
            # Handle list content (e.g., [{"type": "input_text", "text": "..."}])
            if isinstance(content, list):
                for j in range(len(content) - 1, -1, -1):
                    part = content[j]
                    if not isinstance(part, dict):
                        continue
                    text = part.get("text") or part.get("input_text")
                    if not text:
                        continue
                    stripped, platform = strip_request_prefixes(str(text))
                    if platform:
                        new_body = dict(body)
                        new_input = list(input_data)
                        new_item = dict(item)
                        new_content = list(content)
                        new_part = dict(part)
                        text_key = "text" if "text" in part else "input_text"
                        new_part[text_key] = stripped
                        new_content[j] = new_part
                        new_item["content"] = new_content
                        new_input[i] = new_item
                        new_body["input"] = new_input
                        return new_body, platform

    return body, None


def _strip_leading_source_tags(text: str) -> str:
    """Remove stacked leading source tags like [Claude], [claude-opus-4.6], [ChatGPT gpt-5.4]."""
    if not isinstance(text, str) or not text:
        return text
    prefix_pattern = re.compile(
        r'^\s*\[(gpt-[a-z0-9][a-z0-9._-]*|workbuddy-[a-z0-9][a-z0-9._-]*|local-[a-z0-9][a-z0-9._:-]*|qwen[^\]]*|hy4[^\]]*|deepseek-flash|deepseek-v4\.1-flash|deepseek-pro|deepseek|chatgpt(?:-[^\]]+)?|chatgpt [^\]]+|claude-opus-5|claude-opus-4\.8|claude-opus-4\.7|claude-opus-4\.6|claude-4\.5|claude|claude [^\]]+|claud|kiro|kimi-k2\.7|kimi-2\.7|kimi-k3|kimi-3|kimi)\]\s*',
        re.IGNORECASE,
    )
    current = text
    while True:
        match = prefix_pattern.match(current)
        if not match:
            break
        current = current[match.end():]
    wrapped = re.compile(r'^\s*[`\s]*\[hy4[^\]]*\]\s*', re.IGNORECASE)
    while True:
        match = wrapped.match(current)
        if not match:
            return current.lstrip()
        current = current[match.end():]


def _strip_workbuddy_stream_prefix(text: str) -> tuple[bool, str]:
    current = text.lstrip()
    if not current:
        return False, ""
    while True:
        stripped = _strip_leading_source_tags(current)
        if stripped != current:
            current = stripped
            if not current:
                return False, ""
            continue
        if current.startswith("[") and "]" not in current and len(current) < 128:
            return False, ""
        return True, current


_WORKBUDDY_PSEUDO_TOOL_OPEN_RE = re.compile(
    r"<(?P<tag>tool_calls?):(?P<id>[A-Za-z0-9_.-]+)>"
)
_WORKBUDDY_DSML_MARKER = r"<｜{0,2}DSML｜{0,2}"
_WORKBUDDY_DSML_CLOSE_PREFIX = r"</｜{0,2}DSML｜{0,2}"
_WORKBUDDY_DSML_OPEN_RE = re.compile(
    rf"{_WORKBUDDY_DSML_MARKER}\s*(?P<tag>calls|invoke)\b(?P<attrs>[^>]*)>"
)
_WORKBUDDY_DSML_INVOKE_OPEN_RE = re.compile(
    rf"{_WORKBUDDY_DSML_MARKER}\s*invoke\b(?P<attrs>[^>]*)>"
)
_WORKBUDDY_DSML_INVOKE_CLOSE_RE = re.compile(
    rf"{_WORKBUDDY_DSML_CLOSE_PREFIX}\s*invoke\s*>"
)
_WORKBUDDY_DSML_PARAMETER_RE = re.compile(
    rf"{_WORKBUDDY_DSML_MARKER}\s*parameter\b(?P<attrs>[^>]*)>"
    rf"(?P<value>.*?)"
    rf"{_WORKBUDDY_DSML_CLOSE_PREFIX}\s*parameter\s*>",
    re.S,
)
_WORKBUDDY_PSEUDO_TOOL_PREFIXES = (
    "<tool_calls:",
    "<tool_call:",
)
_WORKBUDDY_DSML_PARTIAL_RE = re.compile(
    r"^｜{0,2}D?S?M?L?｜{0,2}(?:\s[^>]*)?$"
)
_WORKBUDDY_DSML_MARKER_COMPLETE_RE = re.compile(
    r"^｜{0,2}DSML｜{0,2}(?:\s|$)"
)
_WORKBUDDY_PSEUDO_TOOL_ERROR = (
    "上游模型返回了不完整或无法解析的工具调用，任务尚未完成；请发送“继续”重试。"
)


def _workbuddy_pseudo_partial_marker(text: str) -> tuple[int, bool]:
    start = text.rfind("<")
    if start < 0:
        return 0, False
    tail = text[start:]
    for prefix in _WORKBUDDY_PSEUDO_TOOL_PREFIXES:
        if tail.startswith(prefix) and ">" not in tail:
            return len(tail), True
    for prefix in _WORKBUDDY_PSEUDO_TOOL_PREFIXES:
        if prefix.startswith(tail):
            return len(tail), False
    body = tail[1:]
    if ">" not in body and _WORKBUDDY_DSML_PARTIAL_RE.match(body):
        return len(tail), bool(_WORKBUDDY_DSML_MARKER_COMPLETE_RE.match(body))
    return 0, False


def _parse_workbuddy_pseudo_tool_call(body: str) -> dict[str, Any] | None:
    name_match = re.match(r"\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*", body)
    if not name_match:
        return None
    name = name_match.group(1)
    rest = body[name_match.end() :]
    arg_re = re.compile(
        r"<arg_key:(?P<kid>[A-Za-z0-9_.-]+)>(?P<key>.*?)</arg_key:(?P=kid)>\s*"
        r"<arg_value:(?P<vid>[A-Za-z0-9_.-]+)>(?P<value>.*?)</arg_value:(?P=vid)>",
        re.S,
    )
    arguments: dict[str, str] = {}
    position = 0
    for match in arg_re.finditer(rest):
        if rest[position : match.start()].strip():
            return None
        key = match.group("key").strip()
        if not key:
            return None
        arguments[key] = match.group("value")
        position = match.end()
    if rest[position:].strip():
        return None
    return {"name": name, "arguments": arguments}


def _parse_workbuddy_pseudo_tool_block(
    tag: str, body: str
) -> list[dict[str, Any]] | None:
    if tag == "tool_call":
        call = _parse_workbuddy_pseudo_tool_call(body)
        return [call] if call is not None else None
    call_re = re.compile(
        r"<tool_call:(?P<cid>[A-Za-z0-9_.-]+)>(?P<body>.*?)</tool_call:(?P=cid)>",
        re.S,
    )
    calls: list[dict[str, Any]] = []
    position = 0
    for match in call_re.finditer(body):
        if body[position : match.start()].strip():
            return None
        call = _parse_workbuddy_pseudo_tool_call(match.group("body"))
        if call is None:
            return None
        calls.append(call)
        position = match.end()
    if not calls or body[position:].strip():
        return None
    return calls


def _workbuddy_attr(attrs: str, name: str) -> str | None:
    match = re.search(
        rf"""\b{re.escape(name)}\s*=\s*(?:"([^"]*)"|'([^']*)')""", attrs
    )
    if match is None:
        return None
    return match.group(1) if match.group(1) is not None else match.group(2)


def _parse_workbuddy_dsml_parameters(body: str) -> dict[str, Any] | None:
    arguments: dict[str, Any] = {}
    position = 0
    for match in _WORKBUDDY_DSML_PARAMETER_RE.finditer(body):
        if body[position : match.start()].strip():
            return None
        attrs = match.group("attrs")
        name = _workbuddy_attr(attrs, "name")
        if not name:
            return None
        raw = html.unescape(match.group("value")).strip()
        force_string = bool(
            re.search(r"""\bstring\s*=\s*["']true["']""", attrs, re.I)
        )
        if force_string:
            value: Any = raw
        else:
            try:
                value = json.loads(raw)
            except ValueError:
                value = raw
        arguments[name] = value
        position = match.end()
    if body[position:].strip():
        return None
    return arguments


def _parse_workbuddy_dsml_invoke(
    attrs: str, body: str
) -> dict[str, Any] | None:
    name = (_workbuddy_attr(attrs, "name") or "").strip()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", name):
        return None
    arguments = _parse_workbuddy_dsml_parameters(body)
    if arguments is None:
        return None
    return {"name": name, "arguments": arguments}


def _parse_workbuddy_dsml_block(
    tag: str, attrs: str, body: str
) -> list[dict[str, Any]] | None:
    if tag == "invoke":
        call = _parse_workbuddy_dsml_invoke(attrs, body)
        return [call] if call is not None else None
    if tag != "calls":
        return None
    calls: list[dict[str, Any]] = []
    position = 0
    for match in _WORKBUDDY_DSML_INVOKE_OPEN_RE.finditer(body):
        if body[position : match.start()].strip():
            return None
        close = _WORKBUDDY_DSML_INVOKE_CLOSE_RE.search(body, match.end())
        if close is None:
            return None
        call = _parse_workbuddy_dsml_invoke(
            match.group("attrs"), body[match.end() : close.start()]
        )
        if call is None:
            return None
        calls.append(call)
        position = close.end()
    if not calls or body[position:].strip():
        return None
    return calls


def _chatgpt_platform_upstream_model(platform: str | None) -> str | None:
    normalized = str(platform or "").strip().lower()
    if normalized == "gpt-6.1-astra":
        return "gpt-6-astra"
    if re.fullmatch(r"gpt-[a-z0-9][a-z0-9._-]*", normalized):
        return normalized
    if normalized == "chatgpt":
        return CHATGPT_MODEL_SLUG
    if normalized == "chatgpt-5.4":
        return "gpt-5.6-sol"  # gpt-5.4/5.4-mini/5.5 all removed; redirect to 5.6-sol
    if normalized == "chatgpt-5.5":
        return "gpt-5.6-sol"  # gpt-5.5 removed; redirect to 5.6-sol
    if normalized == "chatgpt-5.6":
        return "gpt-5.6-sol"
    if normalized == "chatgpt-6":
        return "gpt-6-astra"
    return None


def _chatgpt_source_tag(model: str | None) -> str:
    normalized = str(model or "").strip() or CHATGPT_MODEL_SLUG
    return f"[chatgpt-{normalized.removeprefix('gpt-')}]"


def _claude_source_tag(model: str | None) -> str:
    normalized = str(model or "").strip() or DEFAULT_CLAUDE_GATEWAY_MODEL
    return f"[{normalized}]"


def _official_model(platform: str) -> str:
    return DEEPSEEK_MODEL_FLASH if platform == "deepseek" else DEEPSEEK_ROUTES[platform]


def _deepseek_available() -> bool:
    """Check if DeepSeek Web API is available."""
    return DEEPSEEK_API_KEY_FILE.exists()


def _get_deepseek_api_key() -> str | None:
    """Read the local Web adapter secret, not an official DeepSeek key."""
    try:
        return DEEPSEEK_API_KEY_FILE.read_text().strip()
    except Exception:
        return None


def _deepseek_item_text(item: dict[str, Any]) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if isinstance(part, dict):
            text = part.get("text") or part.get("input_text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def _clip_deepseek_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = "\n...[older DeepSeek context truncated]...\n"
    remaining = max(0, limit - len(marker))
    head = remaining // 2
    return f"{text[:head]}{marker}{text[-(remaining - head):]}"


def _truncate_deepseek_message(item: dict[str, Any], limit: int) -> None:
    text = _deepseek_item_text(item)
    if not text or len(text) <= limit:
        return
    item["content"] = _clip_deepseek_text(text, limit)


def _strip_deepseek_source_tag(item: dict[str, Any]) -> None:
    """Keep replayed assistant text equal to the vendor's untagged session turn."""
    if item.get("role") != "assistant":
        return
    content = item.get("content")
    prefix = re.compile(r"^\s*\[(?:deepseek-flash|deepseek-v4\.1-flash|deepseek-pro|deepseek)\]\s*", re.IGNORECASE)
    if isinstance(content, str):
        item["content"] = prefix.sub("", content, count=1)
        return
    if not isinstance(content, list):
        return
    for part in content:
        if not isinstance(part, dict):
            continue
        for key in ("text", "input_text"):
            if isinstance(part.get(key), str):
                part[key] = prefix.sub("", part[key], count=1)
                return


def _is_deepseek_internal_result_text(text: str) -> bool:
    stripped = _strip_leading_source_tags(text).strip()
    if not stripped:
        return False
    if ShimServer._is_malformed_tool_call(stripped):
        return True
    return bool(
        re.search(
            r"(?is)"
            r"(?:^|</?function_results>\s*)<result>\s*<check>.*?</check>\s*</result>\s*(?:</function_results>)?\s*$|"
            r"^</function_results>\s*$|"
            r"^<function_results>\s*$|"
            r"^<result>\s*$|"
            r"^</result>\s*$|"
            r"<parameter\b|<invoke\b|<execute_command\b|<exec_command\b|</function_results>",
            stripped,
        )
    )


def _sanitize_deepseek_output_text(text: str, source_tag: str | None = None) -> str:
    stripped = _strip_leading_source_tags(text).strip()
    if _is_deepseek_internal_result_text(stripped):
        return ""
    if source_tag:
        return f"{source_tag} {stripped}" if stripped else source_tag
    return stripped


def _sanitize_deepseek_output_item(
    item: dict[str, Any],
    source_tag: str | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    if not isinstance(item, dict):
        return item, False
    if item.get("type") == "function_call":
        return item, False
    if item.get("type") != "message" or item.get("role") != "assistant":
        return item, False
    content = item.get("content")
    if not isinstance(content, list):
        return item, False

    patched_item = dict(item)
    patched_content: list[dict[str, Any]] = []
    visible_text = False
    for part in content:
        if not isinstance(part, dict):
            patched_content.append(part)
            continue
        if part.get("type") != "output_text":
            patched_content.append(part)
            continue
        text = part.get("text")
        if not isinstance(text, str):
            patched_content.append(part)
            continue
        cleaned_text = _sanitize_deepseek_output_text(text, source_tag)
        if not cleaned_text or cleaned_text == source_tag:
            continue
        patched_part = dict(part)
        patched_part["text"] = cleaned_text
        patched_content.append(patched_part)
        visible_text = True

    if not patched_content:
        return None, False
    patched_item["content"] = patched_content
    return patched_item, visible_text


def _sanitize_deepseek_completed_payload(
    payload: dict[str, Any],
    source_tag: str | None = None,
) -> dict[str, Any]:
    if payload.get("type") != "response.completed":
        return payload
    response_obj = payload.get("response")
    if not isinstance(response_obj, dict):
        response_obj = {}
    output = response_obj.get("output")
    patched_output = []
    usable = False
    for item in output if isinstance(output, list) else []:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "message" and item.get("role", "assistant") == "assistant":
            item, visible = _sanitize_deepseek_output_item({**item, "role": "assistant"}, source_tag)
            usable |= visible
        elif kind in ("function_call", "custom_tool_call"):
            args = item.get("arguments" if kind == "function_call" else "input")
            if not _deepseek_function_name(item) or not isinstance(args, str) or not args.strip():
                continue
            if kind == "function_call":
                try:
                    if not isinstance(json.loads(args), dict):
                        continue
                except ValueError:
                    continue
            usable = True
        if item is not None:
            patched_output.append(item)
    if not usable or response_obj.get("status", "completed") != "completed" or response_obj.get("error"):
        return {"type": "response.failed", "response": {
            "id": response_obj.get("id"), "status": "failed", "output": [],
            "error": {"code": "deepseek_web_empty", "message": ds.EMPTY_MESSAGE}}}
    patched_payload = dict(payload)
    patched_response = dict(response_obj)
    patched_response["output"] = patched_output
    patched_payload["response"] = patched_response
    return patched_payload


def _sanitize_deepseek_codeproxy_event(
    payload: dict[str, Any],
    source_tag: str | None = None,
) -> dict[str, Any] | None:
    event_type = payload.get("type")
    if event_type == "response.output_text.delta":
        delta = payload.get("delta")
        if isinstance(delta, str):
            # Deltas are fragments, not complete messages: preserve whitespace and indentation.
            cleaned = _strip_leading_source_tags(delta) if delta.lstrip().startswith("[deepseek") else delta
            if not cleaned or _is_deepseek_internal_result_text(cleaned):
                return None
            patched = dict(payload)
            patched["delta"] = cleaned
            return patched
        return payload
    if event_type in {"response.output_item.added", "response.output_item.done"}:
        item = payload.get("item")
        if isinstance(item, dict):
            cleaned_item, _ = _sanitize_deepseek_output_item(item, source_tag)
            if cleaned_item is None:
                return None
            patched = dict(payload)
            patched["item"] = cleaned_item
            return patched
        return payload
    if event_type == "response.completed":
        return _sanitize_deepseek_completed_payload(payload, source_tag)
    return payload


def _strip_deepseek_previous_calls_text(text: str) -> str:
    """Remove DeepSeek's leaked previous_calls / Ran ... transcript artifacts."""
    if not text:
        return text
    cleaned = text
    cleaned = re.sub(
        r"(?is)<previous_calls>.*?</previous_calls>",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r"(?im)^\s*\[deepseek(?:-pro|-flash|-v4\.1-flash)?\]\s*</previous_calls>\s*$",
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?im)^\s*</previous_calls>\s*$", "", cleaned)
    cleaned = re.sub(r"(?im)^\s*<previous_calls>\s*$", "", cleaned)
    cleaned = re.sub(r"(?im)^\s*Ran\s+.+$", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _sanitize_deepseek_responses_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip DeepSeek adapter transcript leakage from Responses payload text."""
    output = payload.get("output")
    if not isinstance(output, list):
        return payload
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "output_text":
                continue
            text = part.get("text")
            if isinstance(text, str):
                part["text"] = _strip_deepseek_previous_calls_text(text)
    return payload


def _compact_deepseek_value(value: Any) -> Any:
    """Reduce verbose tool documentation without changing its schema."""
    if isinstance(value, list):
        return [_compact_deepseek_value(item) for item in value]
    if not isinstance(value, dict):
        return value
    compacted: dict[str, Any] = {}
    for key, item in value.items():
        if key == "description" and isinstance(item, str) and len(item) > 240:
            compacted[key] = item[:240] + "…"
        else:
            compacted[key] = _compact_deepseek_value(item)
    return compacted


def _deepseek_codegraph_project_hint(body: dict[str, Any]) -> str | None:
    """Infer the intended indexed project from environment context and task text."""
    def nearest_indexed_project(path: Path) -> Path | None:
        candidate = path.parent if path.is_file() else path
        for directory in (candidate, *candidate.parents):
            if (directory / ".codegraph").is_dir():
                return directory
        return None

    texts = [
        _deepseek_item_text(item)
        for item in body.get("input") or []
        if isinstance(item, dict)
    ]
    joined = "\n".join(texts)
    cwd_matches = re.findall(r"<cwd>\s*([^<]+?)\s*</cwd>", joined, re.IGNORECASE)
    cwd = cwd_matches[-1].strip() if cwd_matches else ""

    absolute_candidates = re.findall(r"(?<![\w.-])(/[^\s<>'\"`]+)", joined)
    for raw_candidate in reversed(absolute_candidates):
        candidate = raw_candidate.rstrip(".,:;)]}")
        path = Path(candidate)
        if path.name == ".codegraph":
            path = path.parent
        indexed_project = nearest_indexed_project(path)
        if indexed_project is not None:
            return str(indexed_project)

    project_names: list[str] = []
    for pattern in (
        r"(?:在|in)\s*([A-Za-z0-9_.-]+)\s*(?:中|里|project|repo|\b)",
        r"\b([A-Za-z0-9_.-]+)/(?:apps|src|service|common|tests?)\b",
    ):
        project_names.extend(re.findall(pattern, joined, re.IGNORECASE))

    if cwd:
        cwd_path = Path(cwd)
        indexed_project = nearest_indexed_project(cwd_path)
        if indexed_project is not None:
            return str(indexed_project)
        for project_name in reversed(project_names):
            candidate = cwd_path / project_name
            if (candidate / ".codegraph").is_dir():
                return str(candidate)
        indexed_children = [
            marker.parent
            for marker in cwd_path.glob("*/.codegraph")
            if marker.is_dir()
        ]
        if len(indexed_children) == 1:
            return str(indexed_children[0])
    return None


def _codegraph_first_guidance(project_hint: str, provider: str) -> str:
    return (
        f"{CODEGRAPH_FIRST_RULES}\n"
        f"- Provider: {provider}.\n"
        f"- Indexed projectPath for this task: {project_hint}"
    )


def _expand_deepseek_namespace_tools(
    tools: list[dict[str, Any]],
    project_hint: str | None,
) -> list[dict[str, Any]]:
    """Expose concrete callable tools instead of opaque MCP namespaces."""
    tool_names = {
        str(
            tool.get("name")
            or (
                tool.get("function", {}).get("name")
                if isinstance(tool.get("function"), dict)
                else ""
            )
        )
        for tool in tools
    }
    if "exec_command" not in tool_names:
        return tools

    expanded: list[dict[str, Any]] = []
    has_codegraph_function = "codegraph_explore" in tool_names
    for tool in tools:
        if (
            tool.get("type") == "namespace"
            and str(tool.get("name") or "") in {"mcp__codegraph__", "mcp__codegraph"}
        ):
            if not has_codegraph_function:
                project_note = (
                    f" Default projectPath for this task: {project_hint}."
                    if project_hint
                    else ""
                )
                expanded.append(
                    {
                        "type": "function",
                        "name": "codegraph_explore",
                        "description": (
                            "Explore an indexed codebase before grep/read. Supply a focused "
                            "query naming relevant symbols or the code flow."
                            f"{project_note}"
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "projectPath": {
                                    "type": "string",
                                    "description": "Absolute indexed project directory.",
                                    **(
                                        {"default": project_hint}
                                        if project_hint
                                        else {}
                                    ),
                                },
                                "query": {
                                    "type": "string",
                                    "description": "Symbols or code-flow question to explore.",
                                },
                                "maxFiles": {
                                    "type": "integer",
                                    "description": "Maximum source files to return.",
                                },
                            },
                            "required": ["query", "projectPath"],
                            "additionalProperties": False,
                        },
                    }
                )
                has_codegraph_function = True
            continue
        expanded.append(tool)
    return expanded


def _hydrate_deepseek_namespace_tools(
    tools: list[dict[str, Any]],
    project_hint: str | None,
) -> list[dict[str, Any]]:
    """Give opaque CodeGraph namespaces concrete children for codeproxy."""
    hydrated: list[dict[str, Any]] = []
    for tool in tools:
        if (
            not isinstance(tool, dict)
            or tool.get("type") != "namespace"
            or str(tool.get("name") or "") not in {"mcp__codegraph__", "mcp__codegraph"}
        ):
            hydrated.append(tool)
            continue

        namespace = dict(tool)
        children = namespace.get("tools")
        if not isinstance(children, list) or not children:
            project_note = (
                f" Default projectPath for this task: {project_hint}."
                if project_hint
                else ""
            )
            namespace["tools"] = [
                {
                    "type": "function",
                    "name": "codegraph_explore",
                    "description": (
                        "Explore an indexed codebase before grep/read. Supply a focused "
                        "query naming relevant symbols or the code flow."
                        f"{project_note}"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "projectPath": {
                                "type": "string",
                                "description": "Absolute indexed project directory.",
                                **(
                                    {"default": project_hint}
                                    if project_hint
                                    else {}
                                ),
                            },
                            "query": {
                                "type": "string",
                                "description": "Symbols or code-flow question to explore.",
                            },
                            "maxFiles": {
                                "type": "integer",
                                "description": "Maximum source files to return.",
                            },
                        },
                        "required": ["query", "projectPath"],
                        "additionalProperties": False,
                    },
                }
            ]
        hydrated.append(namespace)
    return hydrated


def _deepseek_tool_is_relevant(tool: dict[str, Any], latest_user_text: str) -> bool:
    """Drop only very large optional namespaces that are clearly unrelated."""
    if tool.get("type") != "namespace":
        return True
    name = str(tool.get("name") or "").lower()
    text = latest_user_text.lower()
    if "pencil" in name:
        return bool(re.search(r"\b(ui|ux|design|figma|canvas)\b|设计|界面|画布|原型|\.pen", text))
    if "sites" in name:
        return bool(
            re.search(
                r"\b(site|website|deploy|domain|analytics|d1|cloudflare)\b|"
                r"网站|部署|域名|流量|数据库",
                text,
            )
        )
    return True


def _deepseek_function_name(item: dict[str, Any]) -> str:
    if not isinstance(item, dict):
        return ""
    name = item.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    function = item.get("function")
    if isinstance(function, dict):
        value = function.get("name")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _deepseek_is_progress_chatter(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    if not normalized or len(normalized) > 220:
        return False
    if re.search(r"(?:/|\\|\.(?:php|js|ts|tsx|py|go|rb|java|sql)\b|::|\bline\b|\bfield\b|=>)", normalized):
        return False
    return bool(
        re.match(
            r"^(我先|我继续|我再|我需要|继续|先|再|接着|继续看|继续查|继续追|"
            r"i(?:'ll| will)?\s+(?:check|inspect|look|trace|review|continue)|"
            r"need to|let me|continuing to|i'm checking)",
            normalized,
        )
    )


def _deepseek_tool_call_stats(items: list[Any]) -> dict[str, int]:
    tool_call_count = 0
    exploratory_calls = 0
    recent_exploratory_streak = 0
    edit_attempts = 0
    recent_activity: list[bool] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type") or "")
        if item_type not in {"function_call", "custom_tool_call"}:
            continue
        tool_call_count += 1
        name = _deepseek_function_name(item).lower()
        arguments_blob = ""
        for key in ("arguments", "input"):
            value = item.get(key)
            if isinstance(value, str):
                arguments_blob += "\n" + value
        lowered = arguments_blob.lower()
        exploratory = False
        if name in {"codegraph_explore", "find", "search_query", "open", "click", "find_empty_space_on_canvas", "batch_get"}:
            exploratory = True
        elif name == "exec_command":
            if re.search(r"\b(rg|grep|find|ls|pwd|sed|cat|head|tail|git status|which)\b", lowered):
                exploratory = True
            if re.search(r"\b(apply_patch|perl\s+-0pi|python\s+\S*open\(|node\s+\S*writefile|tee\s+\S+|cp\s+\S+|mv\s+\S+)\b", lowered):
                edit_attempts += 1
        elif name == "apply_patch":
            edit_attempts += 1
        recent_activity.append(exploratory)
        if len(recent_activity) > 6:
            recent_activity.pop(0)
        if exploratory:
            exploratory_calls += 1
    for flag in reversed(recent_activity):
        if not flag:
            break
        recent_exploratory_streak += 1
    return {
        "tool_call_count": tool_call_count,
        "exploratory_calls": exploratory_calls,
        "recent_exploratory_streak": recent_exploratory_streak,
        "edit_attempts": edit_attempts,
    }


def _deepseek_edit_task(text: str) -> bool:
    if re.search(r"只读|巡检|不要修改|不改动|read[- ]only|do not (?:edit|modify)", text, re.I):
        return False
    return bool(re.search(r"\b(fix|implement|edit|modify|patch|change|update|write|create|refactor)\b|"
                          r"修复|修改|改造|实现|补丁|更新|新增|调整|重构", text, re.I))


def _build_deepseek_finish_guidance(input_items: list[Any], latest_user_text: str) -> str | None:
    if not _deepseek_edit_task(latest_user_text):
        return None
    stats = _deepseek_tool_call_stats(input_items)
    if (stats["tool_call_count"] < 5 and stats["exploratory_calls"] < 3
            and stats["recent_exploratory_streak"] < 2 and len(input_items) < 48):
        return None
    return DEEPSEEK_FINISHING_RULES


def _deepseek_is_skill_worthy_request(latest_user_text: str) -> bool:
    text = latest_user_text.strip().lower()
    if not text:
        return False
    return bool(
        re.search(
            r"\b(fix|implement|edit|modify|patch|change|update|write|create|refactor|debug|investigate|review|check|analyze|summarize|deploy|publish|scp|sync|copy|restart|test|build)\b|"
            r"修|改|实现|补丁|更新|新增|调整|排查|检查|分析|总结|部署|发布|同步|复制|重启|测试|构建",
            text,
        )
    )


def _build_deepseek_skill_discovery_guidance(latest_user_text: str) -> str | None:
    if not _deepseek_is_skill_worthy_request(latest_user_text):
        return None
    return (
        "DeepSeek skill-discovery protocol: before broad repo exploration, first check whether this task matches "
        "an installed local skill. Inspect /config/.codex/skills, /config/.codex/skills/.system, and ~/.codex/skills; "
        "match by skill name, trigger phrases, repository/path hints, and task keywords from the user's latest request. "
        "If a matching skill exists, read that skill's SKILL.md before any wider search, resolve any relative paths from "
        "the skill directory, and prefer the skill's scripts/assets/templates over ad-hoc commands. If the skill defines "
        "a fixed secret file, auth source, helper script, browser profile, or deployment workflow, use that as the source "
        "of truth and do not wander to alternate credentials or random locations. Do not emit raw tool JSON/XML as plain text."
    )


def _build_deepseek_skill_guidance(latest_user_text: str) -> str | None:
    text = latest_user_text.lower()
    if re.search(r"scp\s*到\s*office|同步到\s*office|office.*\bscp\b|\bscp\b.*office", text):
        return (
            "DeepSeek local skill hint: this task matches the installed office-scp skill. "
            "Read /config/.codex/skills/office-scp/SKILL.md before doing anything else. "
            "Then follow it exactly: use script "
            "/config/.codex/skills/office-scp/scripts/scp-to-office.sh, "
            "local project root /opt/codes/ms/front, remote root E:\\ms\\front, "
            "and password file ~/.codex/secrets/office-ssh-password. "
            "Do not search for alternate office credentials, do not ask for auth if that file exists, "
            "and do not emit raw tool JSON/XML as plain text. After reading the skill, call exec_command "
            "to run the script with only the user-requested relative file paths."
        )
    return None


def _deepseek_should_force_execution_tools(stats: dict[str, int], latest_user_text: str) -> bool:
    implementation_task = _deepseek_edit_task(latest_user_text)
    return bool(
        implementation_task
        and stats.get("tool_call_count", 0) >= 6
        and stats.get("exploratory_calls", 0) >= 4
        and stats.get("edit_attempts", 0) == 0
    )


def _is_deepseek_continuation(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    # Continuation turns are usually short follow-ups such as "你再检查下",
    # "Ok, 直接修复", "改对没", etc.  If we miss them, the DeepSeek
    # compactor treats the turn as a brand-new task and drops the prior task
    # context, which makes DeepSeek look memoryless inside Codex.
    if len(normalized) > 140:
        return False
    normalized = re.sub(r"^(?:你|请|麻烦|帮我|再帮我|please)\s*", "", normalized)
    return bool(
        re.match(
            r"^(继续|接着|再试|重试|再检查|再看看|检查下|看下|确认下|验证下|"
            r"重新检查|继续修复|还有问题|还有没有问题|不对|这次呢|现在呢|"
            r"改对没|改对了吗|修对没|修对了吗|什么情况|为啥|为什么还是|"
            r"(?:ok|okay|go ahead|please fix|please do it|do it|directly fix|fix now|proceed)\b|"
            r"(?:ok[,， ]*)?(?:直接修复|直接修改|直接改|直接做|直接处理|修复它|改它|就按这个修|就按这个改)|"
            r"(?:好的|好|行|可以|嗯|那就|就)\s*(?:直接修复|直接修改|直接改|直接做|修复|修改|处理)|"
            r"continue\b|retry\b|try again\b|keep going\b|fix it\b)",
            normalized,
        )
    )


def _sanitize_deepseek_body(body: dict[str, Any]) -> dict[str, Any]:
    """Keep the current task/tool chain small enough for DeepSeek Web."""  # noqa: E501
    sanitized = json.loads(json.dumps(body))
    project_hint = _deepseek_codegraph_project_hint(body)
    existing_instructions = sanitized.get("instructions")
    instruction_blocks = [
        f"{existing_instructions}\n\n{DEEPSEEK_EXECUTION_RULES}"
        if isinstance(existing_instructions, str) and existing_instructions.strip()
        else DEEPSEEK_EXECUTION_RULES
    ]
    if project_hint:
        instruction_blocks.append(
            _codegraph_first_guidance(project_hint, "DeepSeek")
        )
    input_items = sanitized.get("input")
    if not isinstance(input_items, list):
        sanitized["instructions"] = "\n\n".join(instruction_blocks)
        return sanitized

    user_indices: list[int] = []
    latest_user_text = ""
    for index, item in enumerate(input_items):
        if isinstance(item, dict) and item.get("role") == "user":
            user_indices.append(index)
    latest_user_index = user_indices[-1] if user_indices else None
    current_user_index = latest_user_index
    if latest_user_index is not None:
        latest_user_item = input_items[latest_user_index]
        latest_user_text = _deepseek_item_text(latest_user_item)
    if latest_user_index is not None and _is_deepseek_continuation(latest_user_text):
        continuation_text = latest_user_text
        # A long Codex session can contain several consecutive "继续/重试"
        # messages. Walk back to the nearest concrete user task instead of
        # anchoring recovery to another context-free continuation.
        for previous_user_index in reversed(user_indices[:-1]):
            previous_text = _deepseek_item_text(input_items[previous_user_index])
            if not previous_text.strip():
                continue
            latest_user_index = previous_user_index
            latest_user_text = f"{previous_text}\n{continuation_text}"
            if not _is_deepseek_continuation(previous_text):
                break
    task_items = input_items[latest_user_index or 0:]
    deepseek_stats = _deepseek_tool_call_stats(task_items)
    skill_discovery_guidance = _build_deepseek_skill_discovery_guidance(latest_user_text)
    if skill_discovery_guidance:
        instruction_blocks.append(skill_discovery_guidance)
    skill_guidance = _build_deepseek_skill_guidance(latest_user_text)
    if skill_guidance:
        instruction_blocks.append(skill_guidance)
    finish_guidance = _build_deepseek_finish_guidance(task_items, latest_user_text)
    if finish_guidance:
        instruction_blocks.append(finish_guidance)
        print(
            "[shim] DeepSeek finish guidance injected "
            f"(items={len(input_items)} tool_calls={deepseek_stats['tool_call_count']})",
            flush=True,
        )
    # Distinct read-only checks are not a loop. Polling an existing command is exempt.
    calls = [(i.get("name"), i.get("arguments", i.get("input"))) for i in task_items
             if isinstance(i, dict) and i.get("type") in ("function_call", "custom_tool_call")]
    repeated = (len(calls) >= 5 and calls[-1][0] not in (None, "write_stdin")
                and all(call == calls[-1] for call in calls[-5:]))
    if repeated or (_deepseek_edit_task(latest_user_text) and deepseek_stats["tool_call_count"] >= 40
                    and deepseek_stats["edit_attempts"] == 0):
        sanitized.pop("tools", None)
        sanitized.pop("tool_choice", None)
        instruction_blocks.append("Tools paused. Report verified progress, remaining work and the blocker. Never claim completion without evidence.")
        sanitized["instructions"] = "\n\n".join(instruction_blocks)
        return sanitized

    force_execution_tools = _deepseek_should_force_execution_tools(deepseek_stats, latest_user_text)
    if force_execution_tools:
        instruction_blocks.append(
            "DeepSeek execution lock: you have already spent too many tool calls exploring without editing. "
            "Your next step must be one of: (1) apply_patch, (2) one focused exec_command that edits files, or "
            "(3) a final blocker message naming the exact file and missing fact. Do not do more search/read-only commands first."
        )
        print(
            "[shim] DeepSeek execution-tool lock enabled "
            f"(tool_calls={deepseek_stats['tool_call_count']} exploratory={deepseek_stats['exploratory_calls']})",
            flush=True,
        )
    sanitized["instructions"] = "\n\n".join(instruction_blocks)

    # Retain up to six dialogue turns, but only replay tools for the
    # previous and current turn (or the concrete task on continuation).
    context_start_index = latest_user_index
    tool_history_start_index = latest_user_index
    if latest_user_index is not None:
        anchor_position = max(
            index
            for index, user_index in enumerate(user_indices)
            if user_index <= latest_user_index
        )
        if current_user_index != latest_user_index:
            context_start_index = user_indices[anchor_position]
            # A continuation such as "继续修复" depends on the full tool chain
            # since the concrete task it refers to.
            tool_history_start_index = latest_user_index
        else:
            previous_position = max(0, anchor_position - 1)
            context_start_index = user_indices[max(0, anchor_position - 5)]
            tool_history_start_index = user_indices[previous_position]
        tool_history_offset = tool_history_start_index - context_start_index
        current_turn_offset = current_user_index - context_start_index
        input_items = input_items[context_start_index:]
    elif len(input_items) > 40:
        tool_history_offset = 0
        current_turn_offset = 0
        input_items = input_items[-40:]
    else:
        tool_history_offset = 0
        current_turn_offset = 0

    cleaned_items: list[Any] = []
    tool_output_indices = [
        index
        for index, item in enumerate(input_items)
        if isinstance(item, dict)
        and item.get("type") in {"function_call_output", "custom_tool_call_output"}
    ]
    recent_tool_outputs = set(tool_output_indices[-5:])
    assistant_indices = [
        index
        for index, item in enumerate(input_items)
        if isinstance(item, dict) and item.get("role") == "assistant"
    ]
    recent_assistant_indices = set(assistant_indices[-2:])
    for index, item in enumerate(input_items):
        if not isinstance(item, dict):
            cleaned_items.append(item)
            continue
        if index < tool_history_offset and item.get("type") in {
            "function_call",
            "function_call_output",
            "custom_tool_call",
            "custom_tool_call_output",
        }:
            continue
        if item.get("type") == "reasoning":
            continue
        cleaned = dict(item)
        cleaned.pop("encrypted_content", None)
        _strip_deepseek_source_tag(cleaned)
        if cleaned.get("role") == "assistant":
            assistant_text = _deepseek_item_text(cleaned)
            if (
                index not in recent_assistant_indices
                and _deepseek_is_progress_chatter(assistant_text)
            ):
                continue
        if cleaned.get("role") == "user":
            _truncate_deepseek_message(
                cleaned,
                16_000 if index >= current_turn_offset else 6_000,
            )
        elif cleaned.get("role") == "assistant":
            _truncate_deepseek_message(
                cleaned,
                6_000 if index in recent_assistant_indices else 1_200,
            )
        if cleaned.get("type") in {"function_call_output", "custom_tool_call_output"}:
            max_length = 8_000 if index in recent_tool_outputs else 1_200
            _truncate_tool_output(cleaned, max_length)
        cleaned_items.append(cleaned)
    sanitized["input"] = cleaned_items

    tools = sanitized.get("tools")
    if isinstance(tools, list):
        relevant_tools = [
            tool
            for tool in tools
            if not isinstance(tool, dict)
            or _deepseek_tool_is_relevant(tool, latest_user_text)
        ]
        if force_execution_tools:
            execution_tool_names = {
                "exec_command",
                "write_stdin",
                "apply_patch",
                "update_plan",
                "request_user_input",
            }
            narrowed_tools = []
            for tool in relevant_tools:
                if not isinstance(tool, dict):
                    narrowed_tools.append(tool)
                    continue
                tool_name = str(
                    tool.get("name")
                    or (tool.get("function") or {}).get("name")
                    or tool.get("type")
                    or ""
                )
                if tool_name in execution_tool_names:
                    narrowed_tools.append(tool)
            if narrowed_tools:
                relevant_tools = narrowed_tools
        # Keep native namespace tools intact. The vendored @codeproxy/core
        # adapter now owns namespace flattening, upstream-safe name
        # sanitization, and restoration in Responses events.
        hydrated_tools = _hydrate_deepseek_namespace_tools(
            relevant_tools,
            project_hint,
        )
        sanitized["tools"] = _compact_deepseek_value(hydrated_tools)

    before_size = len(json.dumps(body, ensure_ascii=False))
    after_size = len(json.dumps(sanitized, ensure_ascii=False))
    if after_size < before_size:
        print(
            f"[shim] DeepSeek context reduced {before_size} -> {after_size} chars; "
            f"input {len(body.get('input') or [])} -> {len(cleaned_items)}, "
            f"tools {len(body.get('tools') or [])} -> {len(sanitized.get('tools') or [])}",
            flush=True,
        )
    return sanitized


def _clip_text_middle(text: str, limit: int) -> str:
    """Clip text to limit chars, keeping head and tail with a marker in the middle."""
    if len(text) <= limit:
        return text
    marker = "\n...[context truncated]...\n"
    remaining = max(0, limit - len(marker))
    head = remaining // 2
    return f"{text[:head]}{marker}{text[-(remaining - head):]}"


# shortcut: character counts approximate tokens; use model tokenizers for exact budgets.
def _compact_responses_tool_outputs(body: dict[str, Any]) -> dict[str, Any]:
    """Bound old Responses tool output while preserving every call/result item."""
    input_items = body.get("input")
    if not isinstance(input_items, list):
        return body

    output_fields = []
    for item in input_items:
        if not isinstance(item, dict) or item.get("type") not in {
            "function_call_output",
            "custom_tool_call_output",
        }:
            continue
        if isinstance(item.get("output"), str):
            field = "output"
        elif isinstance(item.get("text"), str):
            field = "text"
        else:
            continue
        output_fields.append((item, field, item[field]))

    if not output_fields:
        return body

    before_chars = sum(len(text) for _item, _field, text in output_fields)
    changed = 0
    recent_outputs = output_fields[-5:]
    old_outputs = output_fields[:-5]
    compacted_prefix = "[codex-shim compacted tool output; original_chars="

    for item, field, text in recent_outputs:
        if len(text) > 8_000:
            item[field] = _clip_text_middle(text, 8_000)
            changed += 1

    # Keep the most recent older results first; placeholders preserve the
    # Responses call_id pairing without replaying unbounded command output.
    old_budget = 12_000
    for item, field, text in reversed(old_outputs):
        if len(text) <= 1_200 and len(text) <= old_budget:
            old_budget -= len(text)
            continue

        keep_limit = min(1_200, old_budget)
        if keep_limit >= 32:
            item[field] = _clip_text_middle(text, keep_limit)
        else:
            marker = f"{compacted_prefix}{len(text)}]"
            item[field] = marker if len(marker) <= old_budget else ""
        old_budget -= len(item[field])
        changed += 1

    if changed:
        after_chars = sum(len(item[field]) for item, field, _text in output_fields)
        print(
            "[shim] Responses tool-output context compacted "
            f"outputs={changed}/{len(output_fields)} chars={before_chars}->{after_chars}",
            flush=True,
        )
    return body


def _optimize_input_context(body: dict[str, Any]) -> dict[str, Any]:
    """Optimize input context to reduce token count without losing conversation structure.  # noqa
    Strategies:
    1. Strip reasoning content from older messages (keep only recent 6 reasoning blocks)
    2. Tiered tool output truncation: recent 5 keep 8000, older ones keep 1200
    3. Truncate old message text: old user msgs at 6000, old assistant msgs at 1200
    """
    import os

    input_items = body.get("input")
    if not isinstance(input_items, list):
        return body

    effort_env = os.environ.get("CODEX_SHIM_REASONING_EFFORT", "").strip()
    if effort_env in {"low", "medium", "high"}:
        reasoning = body.get("reasoning")
        if not isinstance(reasoning, dict):
            body["reasoning"] = {"effort": effort_env}
        elif not reasoning.get("effort"):
            reasoning["effort"] = effort_env

    def text_message_key(item: Any) -> tuple[Any, ...] | None:
        if not isinstance(item, dict):
            return None
        role = item.get("role")
        if role not in {"system", "developer", "user"}:
            return None
        if item.get("type", "message") != "message":
            return None
        content = item.get("content")
        if isinstance(content, str) and content:
            return role, ("text", content)
        if isinstance(content, list) and content and all(
            isinstance(part, dict)
            and part.get("type") == "input_text"
            and isinstance(part.get("text"), str)
            and set(part).issubset({"type", "text"})
            for part in content
        ):
            texts = tuple(part["text"] for part in content)
            if any(texts):
                return role, ("blocks", texts)
        return None

    seen_messages = set()
    unique_reversed = []
    for item in reversed(input_items):
        message_key = text_message_key(item)
        if message_key is not None:
            if message_key in seen_messages:
                continue
            seen_messages.add(message_key)
        unique_reversed.append(item)
    input_items[:] = reversed(unique_reversed)

    item_count = len(input_items)

    # ChatGPT Responses API requires ALL reasoning items to have content=[],
    # regardless of age. Strip old ones' summaries too to save tokens.
    reasoning_indices = []
    for i, item in enumerate(input_items):
        if isinstance(item, dict) and item.get("type") == "reasoning":
            reasoning_indices.append(i)

    for i, idx in enumerate(reasoning_indices):
        item = input_items[idx]
        # ALL reasoning items must have content=[] — ChatGPT 400s if length > 0
        item["content"] = []
        # Also clear summary for older ones to save tokens (keep last 6)
        if i < len(reasoning_indices) - 6:
            if "summary" in item:
                item["summary"] = []

    # Strip content from function_call / computer_call / custom_tool_call items
    # — ChatGPT Responses API requires content=[] (max length 0) for these types.
    for item in input_items:
        if isinstance(item, dict) and item.get("type") in (
            "function_call", "computer_call", "custom_tool_call"
        ):
            if item.get("content"):
                item["content"] = []

    # --- Tiered compression (mirrors DeepSeek's proven strategy) ---
    # Identify recent tool output indices (last 5 keep more context)
    tool_output_indices = [
        i for i, item in enumerate(input_items)
        if isinstance(item, dict)
        and item.get("type") in {"function_call_output", "custom_tool_call_output"}
    ]
    recent_tool_output_set = set(tool_output_indices[-5:])

    # Identify recent message indices (last 10 are "current turn")
    recent_offset = max(0, item_count - 10)

    for idx, item in enumerate(input_items):
        if not isinstance(item, dict):
            continue
        is_recent = idx >= recent_offset

        # Tiered tool output truncation
        if item.get("type") in {"function_call_output", "custom_tool_call_output"}:
            max_len = 8_000 if idx in recent_tool_output_set else 1_200
            _truncate_tool_output(item, max_len)
            content = item.get("content")
            if isinstance(content, list):
                for sub in content:
                    if isinstance(sub, dict):
                        _truncate_tool_output(sub, max_len)
            continue

        # Truncate old message text to keep context window lean
        if not is_recent:
            role = item.get("role") or ""
            content = item.get("content")
            if isinstance(content, str) and content:
                if role == "user" and len(content) > 6_000:
                    item["content"] = _clip_text_middle(content, 6_000)
                elif role == "assistant" and len(content) > 1_200:
                    item["content"] = _clip_text_middle(content, 1_200)
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    for key in ("text", "input_text"):
                        val = part.get(key)
                        if isinstance(val, str) and val:
                            limit = 6_000 if role == "user" else 1_200
                            if len(val) > limit:
                                part[key] = _clip_text_middle(val, limit)

    return body

    # function_call items must have content=[] (max length 0).
    # Strip any non-empty content array from function_call items to avoid
    # ChatGPT 400: "array too long. Expected max length 0, but got length N"
    for item in input_items:
        if isinstance(item, dict) and item.get("type") == "function_call":
            if item.get("content"):
                item["content"] = []


def _truncate_tool_output(item: dict[str, Any], max_len: int) -> None:
    """Truncate tool output text if too long."""
    if item.get("type") in ("function_call_output", "custom_tool_call_output"):
        output = item.get("output") or item.get("text") or ""
        if isinstance(output, str) and len(output) > max_len:
            half = max_len // 2
            truncated = output[:half] + f"\n\n... [{len(output) - max_len} chars truncated] ...\n\n" + output[-half:]
            if "output" in item:
                item["output"] = truncated
            elif "text" in item:
                item["text"] = truncated


_CHATGPT_MESSAGE_ROLES = frozenset({'user', 'assistant', 'system', 'developer'})


def _sanitize_chatgpt_passthrough_body(body: dict[str, Any]) -> dict[str, Any]:
    sanitized = _sanitize_chatgpt_passthrough_value(body)
    if not isinstance(sanitized, dict):
        sanitized = {}
    sanitized["store"] = False
    sanitized["stream"] = True
    # Optimize context before sending
    sanitized = _optimize_input_context(sanitized)
    # Final safety pass: strip any remaining 'content' on non-message items.
    # This runs after both _sanitize_chatgpt_passthrough_value and _optimize_input_context
    # to catch anything either step may have left behind.
    input_items = sanitized.get("input")
    if isinstance(input_items, list):
        for idx, item in enumerate(input_items):
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "")
            has_content = "content" in item
            content_val = item.get("content")
            item_role = str(item.get("role") or "")
            # Treat items with a message role and no explicit type
            # as message items — some Codex/Claude histories omit type="message".
            _is_message_item = item_type == "message" or (
                not item_type and item_role in _CHATGPT_MESSAGE_ROLES
            )
            if _is_message_item:
                # Responses API requires message.content to exist. Some
                # Codex/Claude histories contain assistant/tool-only message
                # shells with no content, which caused ChatGPT 400:
                # "Missing required parameter: input[0].content".
                if not has_content or content_val is None:
                    item["content"] = []
                continue  # message items legitimately carry content
            if has_content:
                if item_type == "reasoning":
                    # reasoning: content must be exactly [] (empty array present)
                    item["content"] = []
                else:
                    # All non-message, non-reasoning types: remove content entirely
                    # (function_call, custom_tool_call, computer_call, web_search_call, etc.)
                    del item["content"]
    return sanitized


def _sanitize_chatgpt_passthrough_value(value: Any) -> Any:
    if isinstance(value, list):
        output = []
        for item in value:
            sanitized = _sanitize_chatgpt_passthrough_value(item)
            if sanitized is not _DROP_ITEM:
                output.append(sanitized)
        return output
    if isinstance(value, dict):
        # ChatGPT Responses API requires message IDs to start with "msg_" and
        # tool-call IDs to start with "fc_". Mixed-provider Hermes histories
        # may contain the opposite prefix after a Claude/Kimi turn.
        if "id" in value and isinstance(value.get("id"), str):
            _item_id = value["id"]
            _item_type = str(value.get("type") or "")
            _item_role = str(value.get("role") or "")
            _is_message = _item_type == "message" or (
                not _item_type and _item_role in _CHATGPT_MESSAGE_ROLES
            )
            if _is_message and not _item_id.startswith("msg_"):
                suffix = _item_id[3:] if _item_id.startswith("fc_") else _item_id
                value["id"] = "msg_" + suffix
            elif _item_type == "custom_tool_call":
                if not _item_id.startswith("ctc_"):
                    suffix = _item_id[3:] if _item_id.startswith("fc_") else _item_id
                    value["id"] = suffix if suffix.startswith("ctc_") else "ctc_" + suffix
            elif _item_type == "custom_tool_call_output":
                if not _item_id.startswith("ctco_"):
                    suffix = _item_id[3:] if _item_id.startswith("fc_") else _item_id
                    value["id"] = suffix if suffix.startswith("ctco_") else "ctco_" + suffix
            elif not _is_message and _item_id.startswith("tooluse_"):
                value["id"] = "fc_" + _item_id
            elif not _is_message and _item_id.startswith("msg_"):
                value["id"] = "fc_" + _item_id[4:]
            elif not _is_message and not _item_id.startswith("fc_") and _item_type in {
                "function_call", "function_call_output",
                "computer_call", "computer_call_output",
                "custom_tool_call", "custom_tool_call_output",
            }:
                value["id"] = "fc_" + _item_id
        if value.get("type") == "reasoning" and _has_shim_encrypted_content(value):
            return _DROP_ITEM
        output = {}
        for key, item in value.items():
            if key == "encrypted_content" and isinstance(item, str) and item.startswith(SHIM_ENCRYPTED_CONTENT_PREFIX):
                continue
            sanitized = _sanitize_chatgpt_passthrough_value(item)
            if sanitized is not _DROP_ITEM:
                if (
                    isinstance(sanitized, str)
                    and key in {"content", "text", "input_text", "output_text"}
                ):
                    sanitized = _strip_leading_source_tags(sanitized)
                output[key] = sanitized
        item_type = str(output.get("type") or "")
        item_role = str(output.get("role") or "")
        # ChatGPT Responses API content rules (inverted logic — safer):
        # Only "message" items legitimately carry a content array.
        # Items with role=user/assistant/system (but no explicit type) are also
        # message items — some Codex/Claude histories omit the "type" field.
        _is_message_item = item_type == "message" or (
            not item_type and item_role in _CHATGPT_MESSAGE_ROLES
        )
        if _is_message_item:
            # message items: keep content as-is (user/assistant text lives here)
            pass
        elif item_type == "reasoning":
            # reasoning items require content=[] exactly (empty array must exist)
            output["content"] = []
            if "summary" in output:
                if not isinstance(output.get("summary"), list):
                    output["summary"] = []
        elif "content" in output:
            # function_call, custom_tool_call, computer_call, web_search_call,
            # function_call_output, and any other non-message type:
            # 'content' field must be completely absent (not even content=[])
            output.pop("content", None)
        return output
    return value


def _recover_encrypted_history(body, error_text, *, repeated=False):
    """Retry only an explicit decryption rejection, never discard compaction."""
    try:
        payload = json.loads(error_text)
    except ValueError:
        return None
    error = payload.get('error') if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return None
    message = str(error.get('message', ''))
    if (error.get('code') != 'invalid_encrypted_content' and
            'encrypted content could not be decrypted or parsed' not in message.lower()):
        return None
    items = body.get('input')
    if not isinstance(items, list):
        return None
    hint = re.search(r'encrypted content (\S+?)\.\.\.(\S+) could not', message, re.I)
    def rejected(item):
        if not isinstance(item, dict) or item.get('type') != 'reasoning':
            return False
        data = item.get('encrypted_content')
        return isinstance(data, str) and bool(data) and (
            not hint or (data.startswith(hint[1]) and data.endswith(hint[2])))
    kept = [item for item in items if not rejected(item)]
    # Upstream reports only the first bad item. If a second *matching*
    # rejection follows, drop remaining opaque reasoning in one bounded pass.
    if repeated and len(kept) < len(items):
        kept = [item for item in kept if not (
            isinstance(item, dict) and item.get('type') == 'reasoning'
            and isinstance(item.get('encrypted_content'), str) and item['encrypted_content'])]
    if kept and len(kept) < len(items):
        return dict(body, input=kept)
    return None


def _recover_missing_input_content(body, error_text):
    """Repair a compacted item whose ``content`` field was dropped."""
    try:
        payload = json.loads(error_text)
    except ValueError:
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    message = str(error.get("message", "")) if isinstance(error, dict) else ""
    match = re.search(r"input\[(\d+)\]\.content", message, re.I)
    items = body.get("input")
    if not match or not isinstance(items, list):
        return None
    index = int(match.group(1))
    if index >= len(items) or not isinstance(items[index], dict):
        return None
    item = dict(items[index])
    if item.get("content") is not None and not isinstance(item.get("content"), str):
        return None
    item["content"] = []
    repaired = list(items)
    repaired[index] = item
    return dict(body, input=repaired)


def _has_shim_encrypted_content(value: dict[str, Any]) -> bool:
    encrypted_content = value.get("encrypted_content")
    return isinstance(encrypted_content, str) and encrypted_content.startswith(SHIM_ENCRYPTED_CONTENT_PREFIX)


def _rewrite_response_model(payload: Any, model: str | None) -> None:
    if not model:
        return
    if isinstance(payload, dict):
        if payload.get("model") == CHATGPT_MODEL_SLUG:
            payload["model"] = model
        for value in payload.values():
            _rewrite_response_model(value, model)
    elif isinstance(payload, list):
        for item in payload:
            _rewrite_response_model(item, model)


def _ensure_source_tag_on_response_completed(payload: dict[str, Any], source_tag: str | None) -> dict[str, Any]:
    """Ensure the final Responses payload exposes the actual source/model tag.

    For ChatGPT passthrough, some turns begin with tool calls and may never
    receive the early text-delta tag injection. Patch the final
    `response.completed` payload so the reconciled assistant message always
    shows the source tag. If the response has no assistant message at all,
    synthesize a minimal one containing just the tag.
    """
    if not source_tag or payload.get("type") != "response.completed":
        return payload
    response_obj = payload.get("response")
    if not isinstance(response_obj, dict):
        return payload
    output = response_obj.get("output")
    if not isinstance(output, list):
        return payload

    patched_payload = dict(payload)
    patched_response = dict(response_obj)
    patched_output = list(output)

    for idx, item in enumerate(patched_output):
        if not isinstance(item, dict):
            continue
        if item.get("type") != "message" or item.get("role") != "assistant":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for cidx, part in enumerate(content):
            if not isinstance(part, dict) or part.get("type") != "output_text":
                continue
            text = part.get("text")
            if not isinstance(text, str):
                continue
            stripped = _strip_leading_source_tags(text)
            patched_item = dict(item)
            patched_content = list(content)
            patched_part = dict(part)
            patched_part["text"] = f"{source_tag} {stripped}" if stripped else source_tag
            patched_content[cidx] = patched_part
            patched_item["content"] = patched_content
            patched_output[idx] = patched_item
            patched_response["output"] = patched_output
            patched_payload["response"] = patched_response
            return patched_payload

    synthetic_item = {
        "id": f"msg_src_{int(time.time() * 1000)}",
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": source_tag, "annotations": []}],
    }
    patched_output.insert(0, synthetic_item)
    patched_response["output"] = patched_output
    patched_payload["response"] = patched_response
    return patched_payload


class ChatGPTPassthroughTerminalGuard:
    """Reconcile passthrough SSE streams that end without response.completed.

    Codex treats a closed stream without a terminal Responses event as a
    transport failure and automatically replays the whole request. Some
    ChatGPT web streams occasionally emit [DONE] or EOF before
    response.completed. Preserve completed output items and synthesize one
    terminal event so a transient upstream disconnect cannot become a retry
    storm.
    """

    def __init__(self, model: str, source_tag: str | None = None):
        self.model = model
        self.source_tag = source_tag
        self.response_template: dict[str, Any] | None = None
        self.done_items: dict[int, dict[str, Any]] = {}
        self.text_deltas: dict[int, list[str]] = {}
        self.usage: dict[str, Any] | None = None
        self.saw_completed = False

    def observe(self, payload: dict[str, Any]) -> None:
        event_type = payload.get("type")
        response_obj = payload.get("response")
        if isinstance(response_obj, dict):
            if event_type in {"response.created", "response.in_progress"}:
                self.response_template = dict(response_obj)
            normalized_usage = normalize_responses_usage(response_obj.get("usage"))
            if normalized_usage is not None:
                self.usage = normalized_usage
        if event_type == "response.completed":
            self.saw_completed = True
            return
        if event_type == "response.output_item.done":
            item = payload.get("item")
            index = payload.get("output_index")
            if isinstance(item, dict) and isinstance(index, int):
                self.done_items[index] = dict(item)
            return
        if event_type == "response.output_text.delta":
            delta = payload.get("delta")
            index = payload.get("output_index")
            if isinstance(delta, str) and isinstance(index, int):
                self.text_deltas.setdefault(index, []).append(delta)
            return
        if event_type == "response.output_text.done":
            text = payload.get("text")
            index = payload.get("output_index")
            if isinstance(text, str) and isinstance(index, int):
                self.text_deltas[index] = [text]

    def synthetic_completed(self) -> dict[str, Any]:
        response_obj = dict(self.response_template or {})
        response_obj.setdefault("id", f"resp_shim_{uuid.uuid4().hex[:24]}")
        response_obj.setdefault("object", "response")
        response_obj.setdefault("created_at", int(time.time()))
        response_obj["status"] = "completed"
        response_obj["error"] = None
        response_obj["incomplete_details"] = None
        response_obj["model"] = self.model

        output = [self.done_items[index] for index in sorted(self.done_items)]
        has_assistant_message = any(
            item.get("type") == "message" and item.get("role") == "assistant"
            for item in output
        )
        has_function_call = any(
            item.get("type") in {"function_call", "local_shell_call", "custom_tool_call"}
            for item in output
        )
        if not has_assistant_message and not has_function_call:
            partial_text = "".join(
                "".join(self.text_deltas[index])
                for index in sorted(self.text_deltas)
            ).strip()
            interruption = "上游流提前结束；已停止本轮，未自动重试。"
            text = f"{partial_text}\n\n{interruption}" if partial_text else interruption
            output.append(
                {
                    "id": f"msg_shim_{uuid.uuid4().hex[:24]}",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": text,
                            "annotations": [],
                        }
                    ],
                }
            )
        response_obj["output"] = output
        response_obj["usage"] = self.usage or normalize_responses_usage(
            {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        )
        payload = {"type": "response.completed", "response": response_obj}
        return _ensure_source_tag_on_response_completed(payload, self.source_tag)


class AnthropicMessagesStreamState:
    """Translates OpenAI chat-completions chunks into Anthropic Messages SSE."""

    def __init__(self, model: str, usage_finalizer: Any = None):
        self.message_id = f"msg_{uuid.uuid4().hex[:24]}"
        self.model = model
        self.next_index = 0
        self.text_index: int | None = None
        self.reasoning_index: int | None = None
        self.text_open = False
        self.reasoning_open = False
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.usage: dict[str, Any] | None = None
        self.stop_reason = "end_turn"
        self.usage_finalizer = usage_finalizer
        self._usage_finalized = False

    async def start(self, response: web.StreamResponse) -> None:
        await _write_anthropic_sse(
            response,
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": self.message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        )

    async def write_chat_delta(self, response: web.StreamResponse, chunk: dict[str, Any]) -> None:
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self.usage = normalize_responses_usage(usage)
        choice = (chunk.get("choices") or [{}])[0]
        finish_reason = choice.get("finish_reason")
        if finish_reason:
            self.stop_reason = _chat_finish_to_anthropic_stop(finish_reason)
        delta = choice.get("delta") or {}
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if reasoning:
            await self._reasoning_delta(response, str(reasoning))
        content = delta.get("content")
        if content:
            if self.reasoning_open:
                await self._close_reasoning(response)
            await self._text_delta(response, str(content))
        for call in delta.get("tool_calls") or []:
            await self._tool_delta(response, call)

    async def finish(self, response: web.StreamResponse) -> None:
        if self.reasoning_open:
            await self._close_reasoning(response)
        if self.text_open:
            await self._close_text(response)
        for index in sorted(self.tool_calls):
            state = self.tool_calls[index]
            if not state.get("closed"):
                await self._close_tool(response, index, state)
        if not self._usage_finalized:
            if self.usage is None:
                self.usage = {"input_tokens": 0, "output_tokens": 0}
            if callable(self.usage_finalizer):
                finalized = self.usage_finalizer(self.usage, self.message_id)
                if isinstance(finalized, dict):
                    self.usage = finalized
            self._usage_finalized = True
        delta_usage = _responses_usage_to_anthropic_usage(self.usage) or {"output_tokens": 0}
        if isinstance(self.usage, dict):
            for key in ("request_cost_usd", "task_cost_usd", "cost_details", "total_tokens"):
                if key in self.usage:
                    delta_usage[key] = self.usage[key]
        await _write_anthropic_sse(
            response,
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": self.stop_reason, "stop_sequence": None},
                "usage": delta_usage,
            },
        )
        await _write_anthropic_sse(response, "message_stop", {"type": "message_stop"})

    async def _text_delta(self, response: web.StreamResponse, text: str) -> None:
        if self.text_index is None:
            self.text_index = self.next_index
            self.next_index += 1
            self.text_open = True
            await _write_anthropic_sse(
                response,
                "content_block_start",
                {"type": "content_block_start", "index": self.text_index, "content_block": {"type": "text", "text": ""}},
            )
        await _write_anthropic_sse(
            response,
            "content_block_delta",
            {"type": "content_block_delta", "index": self.text_index, "delta": {"type": "text_delta", "text": text}},
        )

    async def _close_text(self, response: web.StreamResponse) -> None:
        if self.text_index is None:
            return
        await _write_anthropic_sse(response, "content_block_stop", {"type": "content_block_stop", "index": self.text_index})
        self.text_index = None
        self.text_open = False

    async def _reasoning_delta(self, response: web.StreamResponse, text: str) -> None:
        if self.reasoning_index is None:
            self.reasoning_index = self.next_index
            self.next_index += 1
            self.reasoning_open = True
            await _write_anthropic_sse(
                response,
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": self.reasoning_index,
                    "content_block": {"type": "thinking", "thinking": ""},
                },
            )
        await _write_anthropic_sse(
            response,
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": self.reasoning_index,
                "delta": {"type": "thinking_delta", "thinking": text},
            },
        )

    async def _close_reasoning(self, response: web.StreamResponse) -> None:
        if self.reasoning_index is None:
            return
        await _write_anthropic_sse(
            response,
            "content_block_stop",
            {"type": "content_block_stop", "index": self.reasoning_index},
        )
        self.reasoning_index = None
        self.reasoning_open = False

    async def _tool_delta(self, response: web.StreamResponse, call: dict[str, Any]) -> None:
        index = int(call.get("index", 0))
        fn = call.get("function") or {}
        state = self.tool_calls.setdefault(
            index,
            {
                "id": "",
                "name": "",
                "arguments": "",
                "emitted": 0,
                "block_index": None,
                "open": False,
                "closed": False,
            },
        )
        if call.get("id"):
            state["id"] = call["id"]
        if fn.get("name"):
            state["name"] += fn["name"]
        if fn.get("arguments"):
            state["arguments"] += fn["arguments"]
        if not state["open"] and state["name"]:
            if self.reasoning_open:
                await self._close_reasoning(response)
            if self.text_open:
                await self._close_text(response)
            await self._open_tool(response, index, state)
        if state["open"] and len(state["arguments"]) > state["emitted"]:
            delta = state["arguments"][state["emitted"] :]
            state["emitted"] = len(state["arguments"])
            await _write_anthropic_sse(
                response,
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": state["block_index"],
                    "delta": {"type": "input_json_delta", "partial_json": delta},
                },
            )

    async def _open_tool(self, response: web.StreamResponse, index: int, state: dict[str, Any]) -> None:
        state["block_index"] = self.next_index
        self.next_index += 1
        state["open"] = True
        if not state["id"]:
            state["id"] = f"call_{index}"
        await _write_anthropic_sse(
            response,
            "content_block_start",
            {
                "type": "content_block_start",
                "index": state["block_index"],
                "content_block": {
                    "type": "tool_use",
                    "id": state["id"],
                    "name": state["name"] or "tool",
                    "input": {},
                },
            },
        )

    async def _close_tool(self, response: web.StreamResponse, index: int, state: dict[str, Any]) -> None:
        if not state["open"]:
            await self._open_tool(response, index, state)
            if len(state["arguments"]) > state["emitted"]:
                delta = state["arguments"][state["emitted"] :]
                state["emitted"] = len(state["arguments"])
                await _write_anthropic_sse(
                    response,
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": state["block_index"],
                        "delta": {"type": "input_json_delta", "partial_json": delta},
                    },
                )
        await _write_anthropic_sse(
            response,
            "content_block_stop",
            {"type": "content_block_stop", "index": state["block_index"]},
        )
        state["open"] = False
        state["closed"] = True


class ResponsesStreamState:
    """Translates upstream chat-completions / anthropic stream events into the
    Codex Desktop Responses-API event sequence. Keeps the message item and
    each tool call as separate output items with stable indices, and emits
    proper .added / .delta / .done / .completed events plus a final
    `response.completed` with the full reconciled `output` array."""

    def __init__(
        self,
        model: str,
        tool_types: dict[str, str] | None = None,
        usage_finalizer: Any = None,
        source_tag: str | None = None,
        block_tool_calls: bool = False,
        blocked_tool_name: str = "",
    ):
        self.response_id = f"resp_{int(time.time() * 1000)}"
        self.message_item_id = f"msg_{int(time.time() * 1000)}"
        self.model = model
        self.message_index: int | None = None
        self.message_text = ""
        self.message_opened = False
        self.message_closed = False
        self.usage: dict[str, Any] | None = None
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.tool_namespace: str | None = None
        self.reasoning_blocks: dict[Any, dict[str, Any]] = {}
        self.next_output_index = 0
        # Map sanitized tool name -> original Responses tool type so we can
        # emit the correct output item type (e.g. custom_tool_call for freeform
        # apply_patch instead of generic function_call).
        self.tool_types = tool_types or {}
        self.usage_finalizer = usage_finalizer
        self._usage_finalized = False
        self.source_tag = source_tag
        self._source_tag_injected = False
        self._pending_source_text = ""
        self._workbuddy_pseudo_calls: list[dict[str, Any]] = []
        self._workbuddy_parse_error = ""
        self.block_tool_calls = block_tool_calls
        self.blocked_tool_name = blocked_tool_name
        self._blocked_tool_notice_emitted = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    async def start(self, response: web.StreamResponse) -> None:
        await _write_sse(response, {"type": "response.created", "response": self._response("in_progress")})

    async def finish(self, response: web.StreamResponse) -> None:
        for state in sorted(self.reasoning_blocks.values(), key=lambda s: s["output_index"]):
            if not state.get("closed"):
                await self._close_reasoning(response, state)
        if not self._usage_finalized:
            if self.usage is None:
                self.usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            if callable(self.usage_finalizer):
                finalized = self.usage_finalizer(self.usage, self.response_id)
                if isinstance(finalized, dict):
                    self.usage = finalized
            self._usage_finalized = True
        if self.model.startswith(("workbuddy-", "local-")):
            await self._drain_workbuddy_text(response, final=True)
            self._source_tag_injected = True
        if self._workbuddy_parse_error:
            failed = self._response("failed", final=True)
            failed["error"] = {
                "code": "invalid_pseudo_tool_call",
                "message": self._workbuddy_parse_error,
            }
            await _write_sse(response, {"type": "response.failed", "response": failed})
            return
        if (
            self.model.startswith("workbuddy-")
            and not self.message_text.strip()
            and not self.tool_calls
            and not self._workbuddy_pseudo_calls
        ):
            await self._text_delta(
                response,
                "上游模型本轮返回了空响应或仅模型标签，任务尚未完成；请发送“继续”重试。",
            )
        summary = self._format_cost_summary_text()
        if not self.message_opened and (self.source_tag or summary):
            await self._open_message(response)
            bootstrap_parts: list[str] = []
            if self.source_tag:
                bootstrap_parts.append(self.source_tag)
                self._source_tag_injected = True
            if summary:
                bootstrap_parts.append(summary)
            bootstrap_text = "\n\n".join(part for part in bootstrap_parts if part)
            if bootstrap_text:
                self.message_text += bootstrap_text
                await _write_sse(
                    response,
                    {
                        "type": "response.output_text.delta",
                        "item_id": self.message_item_id,
                        "output_index": self.message_index,
                        "content_index": 0,
                        "delta": bootstrap_text,
                    },
                )
        if summary and self.message_opened and summary not in self.message_text:
            if not self.message_closed:
                delta = ("\n\n" if self.message_text.rstrip() else "") + summary
                self.message_text += delta
                await _write_sse(
                    response,
                    {
                        "type": "response.output_text.delta",
                        "item_id": self.message_item_id,
                        "output_index": self.message_index,
                        "content_index": 0,
                        "delta": delta,
                    },
                )
            else:
                self.message_text = (
                    self.message_text.rstrip() + "\n\n" + summary
                    if self.message_text.rstrip()
                    else summary
                )
        if self.message_opened and not self.message_closed:
            await self._close_message(response)
        if self._workbuddy_pseudo_calls:
            first_index = max(self.tool_calls, default=-1) + 1
            call_prefix = f"call_workbuddy_{uuid.uuid4().hex[:12]}"
            for offset, call in enumerate(self._workbuddy_pseudo_calls):
                index = first_index + offset
                await self._chat_tool_delta(
                    response,
                    {
                        "index": index,
                        "id": f"{call_prefix}_{index}",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(
                                call["arguments"],
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                        },
                    },
                )
        for state in sorted(self.tool_calls.values(), key=lambda s: s["output_index"]):
            if not state.get("closed"):
                await self._close_tool(response, state)
        await _write_sse(response, {"type": "response.completed", "response": self._response("completed", final=True)})
        await response.write(b"data: [DONE]\n\n")

    # ------------------------------------------------------------------
    # Chat-completions (OpenAI-style) deltas
    # ------------------------------------------------------------------
    async def write_chat_delta(self, response: web.StreamResponse, chunk: dict[str, Any]) -> None:
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self.usage = normalize_responses_usage(usage)
        choice = (chunk.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if reasoning:
            await self._chat_reasoning_delta(response, reasoning)
        content = delta.get("content")
        if content:
            for state in list(self.reasoning_blocks.values()):
                if not state.get("closed"):
                    await self._close_reasoning(response, state)
            await self._text_delta(response, content)
        tool_calls = delta.get("tool_calls") or []
        if tool_calls and self.block_tool_calls:
            if not self._blocked_tool_notice_emitted:
                self._blocked_tool_notice_emitted = True
                tool_name = self.blocked_tool_name or "the same tool"
                await self._text_delta(
                    response,
                    "\n\nStopped a repeated Claude tool loop: "
                    f"`{tool_name}` had already been attempted multiple times "
                    "with the same input. No additional tool call was executed. "
                    "Use the existing results or report the blocker instead.",
                )
            return
        for call in tool_calls:
            await self._chat_tool_delta(response, call)

    async def _chat_reasoning_delta(self, response: web.StreamResponse, text: str) -> None:
        state = self.reasoning_blocks.get(("chat",))
        if state is None:
            state = await self._open_reasoning(response, key=("chat",))
        state["text"] += text
        await _write_sse(
            response,
            {
                "type": "response.reasoning_summary_text.delta",
                "item_id": state["id"],
                "output_index": state["output_index"],
                "summary_index": 0,
                "delta": text,
            },
        )

    async def _chat_tool_delta(self, response: web.StreamResponse, call: dict[str, Any]) -> None:
        index = int(call.get("index", 0))
        fn = call.get("function") or {}
        state = self.tool_calls.get(index)
        if state is None:
            call_id = call.get("id") or f"call_{index}"
            state = await self._open_tool(response, key=index, call_id=call_id, name=fn.get("name") or "")
        else:
            if fn.get("name"):
                state["name"] += fn["name"]
        arg_delta = fn.get("arguments") or ""
        if arg_delta:
            state["arguments"] += arg_delta
            if state.get("output_type") != "custom_tool_call":
                await _write_sse(
                    response,
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": state["id"],
                        "output_index": state["output_index"],
                        "delta": arg_delta,
                    },
                )

    # ------------------------------------------------------------------
    # Anthropic deltas
    # ------------------------------------------------------------------
    async def write_anthropic_delta(self, response: web.StreamResponse, event: dict[str, Any]) -> None:
        event_type = event.get("type")
        if event_type == "message_start":
            message = event.get("message") or {}
            usage = message.get("usage")
            if isinstance(usage, dict):
                self.usage = normalize_responses_usage(usage)
        if event_type == "content_block_start":
            block = event.get("content_block") or {}
            idx = int(event.get("index", 0))
            btype = block.get("type")
            if btype == "text":
                seed = block.get("text") or ""
                if seed:
                    await self._text_delta(response, seed)
            elif btype == "tool_use":
                await self._open_tool(
                    response,
                    key=("anthropic", idx),
                    call_id=block.get("id") or f"call_{idx}",
                    name=block.get("name") or "",
                )
            elif btype in {"thinking", "redacted_thinking"}:
                await self._open_reasoning(
                    response,
                    key=("anthropic_thinking", idx),
                    initial_text=block.get("thinking") or "",
                    initial_signature=block.get("signature") or "",
                    redacted=(btype == "redacted_thinking"),
                    redacted_data=block.get("data") or "",
                )
        elif event_type == "content_block_delta":
            idx = int(event.get("index", 0))
            delta = event.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta":
                await self._text_delta(response, delta.get("text", ""))
            elif dtype == "input_json_delta":
                state = self.tool_calls.get(("anthropic", idx))
                if state is not None:
                    arg_delta = delta.get("partial_json") or ""
                    if arg_delta:
                        state["arguments"] += arg_delta
                        await _write_sse(
                            response,
                            {
                                "type": "response.function_call_arguments.delta",
                                "item_id": state["id"],
                                "output_index": state["output_index"],
                                "delta": arg_delta,
                            },
                        )
            elif dtype == "thinking_delta":
                state = self.reasoning_blocks.get(("anthropic_thinking", idx))
                if state is None:
                    state = await self._open_reasoning(response, key=("anthropic_thinking", idx))
                txt = delta.get("thinking") or ""
                if txt:
                    state["text"] += txt
                    await _write_sse(
                        response,
                        {
                            "type": "response.reasoning_summary_text.delta",
                            "item_id": state["id"],
                            "output_index": state["output_index"],
                            "summary_index": 0,
                            "delta": txt,
                        },
                    )
            elif dtype == "signature_delta":
                state = self.reasoning_blocks.get(("anthropic_thinking", idx))
                if state is None:
                    state = await self._open_reasoning(response, key=("anthropic_thinking", idx))
                state["signature"] += delta.get("signature") or ""
        elif event_type == "message_delta":
            usage = event.get("usage")
            if isinstance(usage, dict):
                if self.usage is None or any(
                    key in usage for key in ("input_tokens", "prompt_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
                ):
                    normalized = normalize_responses_usage(usage)
                    if normalized is not None:
                        self.usage = normalized if self.usage is None else {**self.usage, **normalized}
                output_tokens = usage.get("output_tokens")
                if isinstance(output_tokens, int) and not isinstance(output_tokens, bool):
                    if self.usage is None:
                        self.usage = normalize_responses_usage(usage)
                    else:
                        self.usage["output_tokens"] = output_tokens
                        self.usage["total_tokens"] = int(self.usage.get("input_tokens") or 0) + output_tokens
        elif event_type == "content_block_stop":
            idx = int(event.get("index", 0))
            tool_state = self.tool_calls.get(("anthropic", idx))
            if tool_state is not None and not tool_state.get("closed"):
                await self._close_tool(response, tool_state)
            r_state = self.reasoning_blocks.get(("anthropic_thinking", idx))
            if r_state is not None and not r_state.get("closed"):
                await self._close_reasoning(response, r_state)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    async def _open_message(self, response: web.StreamResponse) -> None:
        self.message_index = self.next_output_index
        self.next_output_index += 1
        self.message_opened = True
        await _write_sse(
            response,
            {
                "type": "response.output_item.added",
                "output_index": self.message_index,
                "item": {
                    "id": self.message_item_id,
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                },
            },
        )
        await _write_sse(
            response,
            {
                "type": "response.content_part.added",
                "item_id": self.message_item_id,
                "output_index": self.message_index,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
        )

    async def _close_message(self, response: web.StreamResponse) -> None:
        if not self.message_opened or self.message_closed:
            return
        self.message_closed = True
        await _write_sse(
            response,
            {
                "type": "response.output_text.done",
                "item_id": self.message_item_id,
                "output_index": self.message_index,
                "content_index": 0,
                "text": self.message_text,
            },
        )
        await _write_sse(
            response,
            {
                "type": "response.content_part.done",
                "item_id": self.message_item_id,
                "output_index": self.message_index,
                "content_index": 0,
                "part": {"type": "output_text", "text": self.message_text, "annotations": []},
            },
        )
        await _write_sse(
            response,
            {
                "type": "response.output_item.done",
                "output_index": self.message_index,
                "item": self._message_item("completed"),
            },
        )

    async def _emit_message_text(self, response: web.StreamResponse, text: str) -> None:
        if not text:
            return
        if not self.message_opened:
            await self._open_message(response)
        self.message_text += text
        await _write_sse(
            response,
            {
                "type": "response.output_text.delta",
                "item_id": self.message_item_id,
                "output_index": self.message_index,
                "content_index": 0,
                "delta": text,
            },
        )

    def _normalize_pseudo_tool_call(self, call: dict[str, Any]) -> dict[str, Any]:
        if (
            call["name"] == "functions.exec"
            and "functions.exec" not in self.tool_types
            and "exec_command" in self.tool_types
            and isinstance(call["arguments"], dict)
            and "command" in call["arguments"]
            and "cmd" not in call["arguments"]
        ):
            arguments = dict(call["arguments"])
            arguments["cmd"] = arguments.pop("command")
            return {**call, "name": "exec_command", "arguments": arguments}
        return call

    async def _drain_workbuddy_text(
        self, response: web.StreamResponse, *, final: bool = False
    ) -> None:
        if not self._source_tag_injected:
            if final:
                self._pending_source_text = _strip_leading_source_tags(
                    self._pending_source_text
                )
                self._source_tag_injected = True
            else:
                ready, stripped = _strip_workbuddy_stream_prefix(
                    self._pending_source_text
                )
                if not ready:
                    return
                self._pending_source_text = stripped
                self._source_tag_injected = True
        while self._pending_source_text and not self._workbuddy_parse_error:
            text = self._pending_source_text
            xml_marker = _WORKBUDDY_PSEUDO_TOOL_OPEN_RE.search(text)
            dsml_marker = _WORKBUDDY_DSML_OPEN_RE.search(text)
            marker = xml_marker
            if dsml_marker is not None and (
                marker is None or dsml_marker.start() < marker.start()
            ):
                marker = dsml_marker
            if marker is None:
                hold, confirmed = _workbuddy_pseudo_partial_marker(text)
                if final and confirmed:
                    self._workbuddy_parse_error = _WORKBUDDY_PSEUDO_TOOL_ERROR
                    self._pending_source_text = ""
                    return
                if hold:
                    if final:
                        await self._emit_message_text(response, text)
                        self._pending_source_text = ""
                        return
                    cut = len(text) - hold
                    if cut:
                        await self._emit_message_text(response, text[:cut])
                        self._pending_source_text = text[cut:]
                    return
                await self._emit_message_text(response, text)
                self._pending_source_text = ""
                return
            if marker.start():
                await self._emit_message_text(response, text[:marker.start()])
            calls = None
            if marker is dsml_marker:
                close = re.search(
                    rf"{_WORKBUDDY_DSML_CLOSE_PREFIX}\s*{re.escape(marker.group('tag'))}\s*>",
                    text[marker.end() :],
                )
                if close is not None:
                    close_end = marker.end() + close.end()
                    calls = _parse_workbuddy_dsml_block(
                        marker.group("tag"),
                        marker.group("attrs"),
                        text[marker.end() : marker.end() + close.start()],
                    )
                else:
                    close_end = -1
            else:
                close_tag = f"</{marker.group('tag')}:{marker.group('id')}>"
                close_at = text.find(close_tag, marker.end())
                if close_at >= 0:
                    close_end = close_at + len(close_tag)
                    calls = _parse_workbuddy_pseudo_tool_block(
                        marker.group("tag"), text[marker.end() : close_at]
                    )
                else:
                    close_end = -1
            if close_end < 0:
                if final:
                    self._workbuddy_parse_error = _WORKBUDDY_PSEUDO_TOOL_ERROR
                    self._pending_source_text = ""
                    return
                self._pending_source_text = text[marker.start():]
                return
            if calls is None:
                self._workbuddy_parse_error = _WORKBUDDY_PSEUDO_TOOL_ERROR
                self._pending_source_text = ""
                return
            calls = [self._normalize_pseudo_tool_call(call) for call in calls]
            self._workbuddy_pseudo_calls.extend(
                self._normalize_pseudo_tool_call(call) for call in calls
            )
            self._pending_source_text = text[close_end:]

    def _normalize_pseudo_tool_call(self, call: dict[str, Any]) -> dict[str, Any]:
        args = call.get("arguments")
        if (
            call.get("name") == "functions.exec"
            and "functions.exec" not in self.tool_types
            and "exec_command" in self.tool_types
            and isinstance(args, dict)
            and set(args) == {"command"}
        ):
            return {
                **call,
                "name": "exec_command",
                "arguments": {"cmd": args["command"]},
            }
        return call

    async def _text_delta(self, response: web.StreamResponse, text: str) -> None:
        if not text:
            return
        if self.model.startswith(("workbuddy-", "local-")):
            self._pending_source_text += text
            await self._drain_workbuddy_text(response)
            return
        if self.source_tag and not self._source_tag_injected:
            stripped = _strip_leading_source_tags(text)
            text = f"{self.source_tag} {stripped}" if stripped else self.source_tag
            self._source_tag_injected = True
        await self._emit_message_text(response, text)

    async def _open_tool(self, response: web.StreamResponse, *, key: Any, call_id: str, name: str) -> dict[str, Any]:
        # Close the assistant message before opening tool items, matching the
        # OpenAI Responses-API ordering Codex expects.
        if self.message_opened and not self.message_closed:
            await self._close_message(response)
        output_index = self.next_output_index
        self.next_output_index += 1
        # Determine output item type based on original tool type.
        # Freeform tools (apply_patch with no schema) emit custom_tool_call
        # so Codex Desktop knows not to validate against a fixed enum.
        original_type = self.tool_types.get(name, "")
        output_type = "function_call"
        if original_type in {"apply_patch", "custom"} or name == "apply_patch":
            output_type = "custom_tool_call"
        elif original_type.startswith("web_search"):
            output_type = "web_search_call"
        state: dict[str, Any] = {
            "id": call_id,
            "call_id": call_id,
            "name": name,
            "arguments": "",
            "output_index": output_index,
            "closed": False,
            "output_type": output_type,
        }
        self.tool_calls[key] = state
        item = {
            "id": call_id,
            "type": output_type,
            "status": "in_progress",
            "call_id": call_id,
            "name": name,
        }
        if self.tool_namespace:
            item['namespace'] = self.tool_namespace
        item["input" if output_type == "custom_tool_call" else "arguments"] = ""
        await _write_sse(
            response,
            {
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": item,
            },
        )
        return state

    async def _close_tool(self, response: web.StreamResponse, state: dict[str, Any]) -> None:
        state["closed"] = True
        if state.get("output_type") == "custom_tool_call":
            custom_input = _custom_tool_input(state["arguments"])
            if state.get("name") == "apply_patch":
                custom_input = _normalize_apply_patch_input(custom_input)
            state["input"] = custom_input
            await _write_sse(
                response,
                {
                    "type": "response.custom_tool_call_input.delta",
                    "item_id": state["id"],
                    "output_index": state["output_index"],
                    "delta": custom_input,
                },
            )
            await _write_sse(
                response,
                {
                    "type": "response.custom_tool_call_input.done",
                    "item_id": state["id"],
                    "output_index": state["output_index"],
                    "input": custom_input,
                },
            )
        else:
            await _write_sse(
                response,
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": state["id"],
                    "output_index": state["output_index"],
                    "arguments": state["arguments"],
                },
            )
        await _write_sse(
            response,
            {
                "type": "response.output_item.done",
                "output_index": state["output_index"],
                "item": self._tool_item(state, "completed"),
            },
        )

    async def _open_reasoning(
        self,
        response: web.StreamResponse,
        *,
        key: Any,
        initial_text: str = "",
        initial_signature: str = "",
        redacted: bool = False,
        redacted_data: str = "",
    ) -> dict[str, Any]:
        # Reasoning items are emitted before the assistant message/tool calls
        # so we open them eagerly. If a message/tool was already opened we
        # still slot them in at the next available output_index; Codex orders
        # by output_index when reconciling.
        output_index = self.next_output_index
        self.next_output_index += 1
        item_id = f"rs_{int(time.time() * 1000)}_{output_index}"
        state: dict[str, Any] = {
            "id": item_id,
            "output_index": output_index,
            "text": initial_text,
            "signature": initial_signature,
            "redacted": redacted,
            "redacted_data": redacted_data,
            "closed": False,
        }
        self.reasoning_blocks[key] = state
        await _write_sse(
            response,
            {
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": {
                    "id": item_id,
                    "type": "reasoning",
                    "status": "in_progress",
                    "summary": [],
                    "encrypted_content": None,
                },
            },
        )
        if initial_text:
            await _write_sse(
                response,
                {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": item_id,
                    "output_index": output_index,
                    "summary_index": 0,
                    "delta": initial_text,
                },
            )
        return state

    async def _close_reasoning(self, response: web.StreamResponse, state: dict[str, Any]) -> None:
        state["closed"] = True
        # Emit summary_text.done so renderers can finalize the reasoning bubble.
        await _write_sse(
            response,
            {
                "type": "response.reasoning_summary_text.done",
                "item_id": state["id"],
                "output_index": state["output_index"],
                "summary_index": 0,
                "text": state["text"],
            },
        )
        await _write_sse(
            response,
            {
                "type": "response.output_item.done",
                "output_index": state["output_index"],
                "item": self._reasoning_item(state, "completed"),
            },
        )

    def _reasoning_item(self, state: dict[str, Any], status: str) -> dict[str, Any]:
        # Encode the original Anthropic thinking block in encrypted_content so
        # we can roundtrip it back on the next turn. Codex preserves this
        # field verbatim across turns.
        if state.get("redacted"):
            payload = {"type": "redacted_thinking", "data": state.get("redacted_data", "")}
        else:
            payload = {
                "type": "thinking",
                "thinking": state.get("text", ""),
                "signature": state.get("signature", ""),
            }
        encrypted = _encode_thinking_payload(payload)
        return {
            "id": state["id"],
            "type": "reasoning",
            "status": status,
            "summary": (
                [{"type": "summary_text", "text": state.get("text", "")}]
                if state.get("text") and not state.get("redacted")
                else []
            ),
            "encrypted_content": encrypted,
        }

    def _message_item(self, status: str) -> dict[str, Any]:
        return {
            "id": self.message_item_id,
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": self.message_text, "annotations": []}
            ] if self.message_text else [],
        }

    def _format_cost_summary_text(self) -> str | None:
        if not isinstance(self.usage, dict):
            return None
        request_cost = self.usage.get("request_cost_usd")
        task_cost = self.usage.get("task_cost_usd")
        # Only emit cost summary when at least one real value exists
        if request_cost is None and task_cost is None:
            return None

        def _fmt(value: Any) -> str:
            if value is None:
                return "N/A"
            try:
                return f"${float(value):.6f}"
            except (TypeError, ValueError):
                return "N/A"

        return f"[Cost] Request: {_fmt(request_cost)} | Task total: {_fmt(task_cost)}"

    def _tool_item(self, state: dict[str, Any], status: str) -> dict[str, Any]:
        item = {
            "id": state["id"],
            "type": state.get("output_type", "function_call"),
            "status": status,
            "call_id": state["call_id"],
            "name": state["name"],
        }
        if self.tool_namespace:
            item['namespace'] = self.tool_namespace
        if item["type"] == "custom_tool_call":
            item["input"] = state.get("input") or _custom_tool_input(state["arguments"])
        else:
            item["arguments"] = state["arguments"]
        return item

    def _response(self, status: str, *, final: bool = False) -> dict[str, Any]:
        output: list[dict[str, Any]] = []
        if final:
            collected: list[tuple[int, dict[str, Any]]] = []
            for state in self.reasoning_blocks.values():
                collected.append((state["output_index"], self._reasoning_item(state, "completed")))
            if self.message_opened and self.message_text and self.message_index is not None:
                collected.append((self.message_index, self._message_item("completed")))
            for state in self.tool_calls.values():
                collected.append((state["output_index"], self._tool_item(state, "completed")))
            collected.sort(key=lambda pair: pair[0])
            output = [item for _, item in collected]
        payload = {
            "id": self.response_id,
            "object": "response",
            "created_at": int(time.time()),
            "status": status,
            "error": None,
            "incomplete_details": None,
            "model": self.model,
            "output": output,
        }
        if self.usage is not None:
            payload["usage"] = normalize_responses_usage(self.usage) or self.usage
        elif final:
            payload["usage"] = normalize_responses_usage(
                {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            )
        return payload

    # NOTE: keep the method above this comment; _response() patch ends here.


_THINKING_MAGIC = "anthropic-thinking-v1:"


def _encode_thinking_payload(payload: dict[str, Any]) -> str:
    import base64

    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return _THINKING_MAGIC + base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_thinking_payload(encoded: str) -> dict[str, Any] | None:
    import base64

    if not isinstance(encoded, str) or not encoded.startswith(_THINKING_MAGIC):
        return None
    blob = encoded[len(_THINKING_MAGIC) :]
    try:
        raw = base64.urlsafe_b64decode(blob.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _custom_tool_input(arguments: str) -> str:
    """Unwrap the chat-compatible JSON envelope for a freeform custom tool."""
    try:
        parsed = json.loads(arguments)
    except (TypeError, json.JSONDecodeError):
        return arguments
    if isinstance(parsed, dict):
        for key in ("input", "patch"):
            value = parsed.get(key)
            if isinstance(value, str):
                return value
    return arguments


def _normalize_apply_patch_input(arguments: str) -> str:
    """Normalize common Claude patch dialects into Codex apply_patch grammar."""
    patch = _custom_tool_input(arguments).strip()
    fenced = re.fullmatch(
        r"```(?:diff|patch)?\s*\n([\s\S]*?)\n```",
        patch,
        re.IGNORECASE,
    )
    if fenced:
        patch = fenced.group(1).strip()

    begin = patch.find("*** Begin Patch")
    end = patch.rfind("*** End Patch")
    if begin >= 0:
        patch = patch[begin:]
    if end >= 0:
        patch = patch[: end + len("*** End Patch")]

    lines = patch.splitlines()
    normalized: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if re.match(
            r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@(?:\s+.*)?$",
            line,
        ):
            normalized.append("@@")
            index += 1
            continue
        update_match = re.match(
            r"^\*\*\* Update(?:\s+\d+)?(?: File)?:\s*(.+)$",
            line,
        )
        if update_match:
            normalized.append(f"*** Update File: {update_match.group(1).strip()}")
            index += 1
            continue
        if re.match(
            r"^\*\*\* Update(?:\s+\d+|\s+Hunk(?::.*)?)?\s*$",
            line,
        ):
            index += 1
            old_lines: list[str] = []
            while index < len(lines) and lines[index] != "---":
                if lines[index].startswith("*** ") or lines[index].startswith("@@"):
                    break
                old_lines.append(lines[index])
                index += 1
            if index < len(lines) and lines[index] == "---":
                index += 1
                new_lines: list[str] = []
                while index < len(lines) and not (
                    lines[index].startswith("*** ")
                    or lines[index].startswith("@@")
                ):
                    new_lines.append(lines[index])
                    index += 1
                normalized.append("@@")
                normalized.extend(f"-{value}" for value in old_lines)
                normalized.extend(f"+{value}" for value in new_lines)
            else:
                normalized.append("@@")
                normalized.extend(old_lines)
            continue
        if re.match(r"^\*\*\* Hunk(?:\s+\d+)?(?::.*)?$", line):
            normalized.append("@@")
            index += 1
            continue
        if re.match(r"^\*\*\* Find:?\s*$", line):
            old_lines: list[str] = []
            index += 1
            while index < len(lines) and not re.match(
                r"^\*\*\* Replace:?\s*$",
                lines[index],
            ):
                old_lines.append(lines[index])
                index += 1
            if index >= len(lines):
                normalized.append(line)
                normalized.extend(old_lines)
                break
            index += 1
            new_lines: list[str] = []
            while index < len(lines) and not (
                lines[index].startswith("*** ")
                or lines[index].startswith("@@")
            ):
                new_lines.append(lines[index])
                index += 1
            normalized.append("@@")
            normalized.extend(f"-{value}" for value in old_lines)
            normalized.extend(f"+{value}" for value in new_lines)
            continue
        normalized.append(line)
        index += 1

    return "\n".join(normalized)


def _build_tool_types(body: dict[str, Any]) -> dict[str, str]:
    """Build a map sanitized tool name -> original tool type from the request tools array.

    Codex Desktop emits native tools like `{"type": "apply_patch"}` and MCP tools
    like `{"type": "mcp__node_repl", "function": {"name": "js"}}`. When we translate
    those into chat-completions `function` tools, the original type is lost. We
    preserve it here so the Responses streaming translator can emit the correct
    output item type (e.g. `custom_tool_call` for freeform apply_patch instead of
    generic `function_call`).
    """
    tool_types: dict[str, str] = {}
    for tool in body.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        tool_type = str(tool.get("type") or "").strip().lower()
        fn = tool.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            name = str(fn["name"]).strip()
        elif tool.get("name"):
            name = str(tool["name"]).strip()
        else:
            name = tool_type
        clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip())[:64].strip("_")
        if clean:
            tool_types[clean] = tool_type
    return tool_types

async def _perform_web_search(query: str) -> str:
    """Execute a web search via DuckDuckGo and return text results.

    This is a server-side fallback for custom models whose provider does not
    have a native web-search capability.  Codex Desktop expects the shim to
    return results as a `function_call_output` (or `web_search_call`) item;
    when the model is BYOK, the Desktop app does not execute the search itself,
    so the shim must do it and feed the results back into the conversation.
    """
    import urllib.parse
    import urllib.request

    if not query or not query.strip():
        return "No search query provided."

    # DuckDuckGo lite HTML endpoint (no API key required)
    url = (
        "https://html.duckduckgo.com/html/"
        + "?q="
        + urllib.parse.quote_plus(query.strip())
    )
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return f"Web search failed: {exc}"

    # Extract title + snippet from result links
    results: list[str] = []
    # Each result is in a `.result` div with `.result__a` (title/link) and `.result__snippet`
    from html.parser import HTMLParser

    class _ResultParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.in_result = False
            self.in_a = False
            self.in_snippet = False
            self.current_title = ""
            self.current_snippet = ""
            self.results: list[dict[str, str]] = []
            self._tag_stack: list[str] = []
            self._class_stack: list[str] = []

        def _current_class(self) -> str:
            return self._class_stack[-1] if self._class_stack else ""

        def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
            attrs = dict(attrs_list)
            cls = (attrs.get("class") or "").lower()
            self._tag_stack.append(tag)
            self._class_stack.append(cls)
            if "result" in cls and tag == "div":
                self.in_result = True
                self.current_title = ""
                self.current_snippet = ""
            if self.in_result and tag == "a" and "result__a" in cls:
                self.in_a = True
            if self.in_result and ("result__snippet" in cls or "result__body" in cls):
                self.in_snippet = True

        def handle_endtag(self, tag: str) -> None:
            if self._tag_stack and self._tag_stack[-1] == tag:
                self._tag_stack.pop()
                self._class_stack.pop()
            if tag == "div" and self.in_result:
                if self.current_title or self.current_snippet:
                    self.results.append(
                        {
                            "title": self.current_title.strip(),
                            "snippet": self.current_snippet.strip(),
                        }
                    )
                self.in_result = False
            if tag == "a":
                self.in_a = False
            if tag in {"div", "span", "p"}:
                self.in_snippet = False

        def handle_data(self, data: str) -> None:
            if self.in_a:
                self.current_title += data
            if self.in_snippet:
                self.current_snippet += data

    parser = _ResultParser()
    parser.feed(html)
    for r in parser.results[:5]:
        title = r["title"].replace("\n", " ")
        snippet = r["snippet"].replace("\n", " ")
        if title and snippet:
            results.append(f"{title}\n{snippet}")
        elif title:
            results.append(title)
        elif snippet:
            results.append(snippet)

    if not results:
        return "No web search results found."
    return "\n\n".join(results)

def _maybe_intercept_web_search(payload: dict[str, Any]) -> dict[str, Any] | None:
    """If the response payload contains a web_search_call, execute it server-side
    and return a new payload with the results embedded as a function_call_output.

    Returns None if no web_search_call is present (pass through unchanged).
    """
    output = payload.get("output") or []
    if not isinstance(output, list):
        return None
    search_calls: list[tuple[int, dict[str, Any]]] = []
    for i, item in enumerate(output):
        if isinstance(item, dict) and item.get("type") == "web_search_call":
            search_calls.append((i, item))
    if not search_calls:
        return None

    # Build synthetic search results
    results: list[dict[str, Any]] = []
    for idx, call in search_calls:
        try:
            args = json.loads(call.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        query = args.get("query") or ""
        # Run the search synchronously (non-streaming path only)
        import asyncio
        try:
            loop = asyncio.get_running_loop()
            result_text = loop.run_until_complete(_perform_web_search(query))
        except RuntimeError:
            result_text = "Web search unavailable in this context."
        results.append({
            "id": f"wso_{call.get('call_id', '0')}",
            "type": "function_call_output",
            "status": "completed",
            "call_id": call.get("call_id"),
            "output": result_text,
        })

    # Replace web_search_call items with their results
    new_output: list[dict[str, Any]] = []
    for i, item in enumerate(output):
        if isinstance(item, dict) and item.get("type") == "web_search_call":
            # Find matching result
            for r in results:
                if r.get("call_id") == item.get("call_id"):
                    new_output.append(r)
                    break
            else:
                new_output.append(item)
        else:
            new_output.append(item)

    new_payload = dict(payload)
    new_payload["output"] = new_output
    return new_payload


_VERSIONED_BASE_RE = re.compile(r"(?:^|/)v\d+$")


def _join_url(base_url: str, endpoint: str) -> str:
    base = base_url.rstrip("/")
    if _VERSIONED_BASE_RE.search(base):
        # Already ends with /v<n> (e.g. /v1, /api/coding/v3) — append
        # the endpoint as-is rather than injecting another /v1/.
        return base + endpoint
    if endpoint == "/messages":
        return base + "/v1/messages"
    return urljoin(base + "/", "v1" + endpoint)


def _openai_headers(route: ShimModel) -> dict[str, str]:
    headers = {"Content-Type": "application/json", **route.extra_headers}
    realm = _workbuddy_realm(route)
    if realm:
        headers.setdefault("X-Realm", realm)
    if route.api_key:
        headers.setdefault("Authorization", f"Bearer {route.api_key}")
    return headers


def _workbuddy_realm(route: ShimModel) -> str:
    if not route.slug.startswith("workbuddy-"):
        return ""
    model = route.model.lower()
    if model == "grok-4.7" or model.startswith(("gpt-", "gemini-")):
        return "intl"
    if model == "deepseek-v4-pro" or model in {
        "glm-5.1",
        "glm-5v-turbo",
        "kimi-k3-1",
        "kimi-k2.7",
        "minimax-m3",
        "hy3-x",
        "hy4-preview-dev",
        "hy4-preview-x",
    }:
        return "cn"
    return ""


def _anthropic_headers(route: ShimModel) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
        **route.extra_headers,
    }
    if route.api_key:
        headers.setdefault("x-api-key", route.api_key)
    return headers


def _anthropic_text(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    parts = [
        str(block.get("text") or "")
        for block in (payload.get("content") or [])
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    return "".join(parts)


def _sse_response() -> web.StreamResponse:
    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
    return response


async def _safe_write(response: web.StreamResponse, data: bytes) -> None:
    try:
        await response.write(data)
    except (ConnectionResetError, ConnectionError):
        raise ClientDisconnected()
    except Exception as exc:
        if exc.__class__.__name__ in {
            "ClientConnectionResetError",
            "ClientConnectionError",
            "ClientPayloadError",
        }:
            raise ClientDisconnected() from exc
        raise


async def _gemini_request(session, url, headers, body):
    # Never replay an accepted request, a partial stream or an ambiguous timeout.
    upstream = await session.post(url, json=body, headers=headers, allow_redirects=False)
    if upstream.status == 503:
        delay = upstream.headers.get('Retry-After', '1')
        if delay.isdecimal() and len(delay) <= 2 and int(delay) <= 10:
            upstream.close()
            await asyncio.sleep(int(delay))
            upstream = await session.post(url, json=body, headers=headers, allow_redirects=False)
    return upstream


async def _await_with_sse_heartbeats(
    awaitable: Any,
    response: web.StreamResponse,
    *,
    timeout: float,
    interval: float = 1.0,
) -> Any:
    """Keep Codex connected while a slow upstream request returns headers."""
    import asyncio

    task = asyncio.ensure_future(awaitable)
    deadline = time.monotonic() + timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError
            try:
                return await asyncio.wait_for(
                    asyncio.shield(task),
                    timeout=min(interval, remaining),
                )
            except asyncio.TimeoutError:
                if task.done():
                    return task.result()
                # SSE comments are ignored by Codex's event parser but count
                # as response activity, preventing Reconnect 1..3 loops.
                await _safe_write(response, b": codex-shim keep-alive\n\n")
    except BaseException:
        if not task.done():
            task.cancel()
        raise


async def _write_sse(response: web.StreamResponse, payload: dict[str, Any]) -> None:
    try:
        await response.write(f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode())
    except (ConnectionResetError, ConnectionError) as exc:
        raise ClientDisconnected() from exc
    except Exception as exc:
        # aiohttp raises ClientConnectionResetError (an OSError subclass on
        # some versions, a ClientConnectionError on others). Trap both.
        if exc.__class__.__name__ in {
            "ClientConnectionResetError",
            "ClientConnectionError",
            "ClientPayloadError",
        }:
            raise ClientDisconnected() from exc
        raise


async def _write_anthropic_sse(response: web.StreamResponse, event: str, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, separators=(",", ":"))
    try:
        await response.write(f"event: {event}\ndata: {data}\n\n".encode())
    except (ConnectionResetError, ConnectionError) as exc:
        raise ClientDisconnected() from exc
    except Exception as exc:
        if exc.__class__.__name__ in {
            "ClientConnectionResetError",
            "ClientConnectionError",
            "ClientPayloadError",
        }:
            raise ClientDisconnected() from exc
        raise


class ClientDisconnected(Exception):
    """Raised when the downstream Codex client closes the SSE connection."""


def _log_incoming_request(endpoint: str, body: dict[str, Any]) -> None:
    try:
        tools = body.get("tools") or []
        names = []
        for t in tools[:80]:
            if isinstance(t, dict):
                name = t.get("name") or (t.get("function") or {}).get("name") or t.get("type")
                if name:
                    names.append(str(name))
        input_items = body.get("input") or []
        input_summary = []
        if isinstance(input_items, list):
            for item in input_items[-6:]:
                if isinstance(item, dict):
                    t = item.get("type") or item.get("role") or "?"
                    extra = ""
                    if t == "function_call":
                        extra = f"({item.get('name', '?')})"
                    elif t == "function_call_output":
                        extra = f"(call_id={str(item.get('call_id', ''))[:24]})"
                    input_summary.append(f"{t}{extra}")
        print(
            f"[req] {endpoint} model={body.get('model')!r} stream={body.get('stream')!r} "
            f"tools={len(tools)} ({names[:8]}) "
            f"input={len(input_items)} ({input_summary})",
            flush=True,
        )
    except Exception as exc:
        print(f"[req] failed to log: {exc}", flush=True)


def _log_chatgpt_usage(endpoint: str, model: str, stream: bool, usage: Any) -> None:
    """Log only allowlisted ChatGPT token counts, never raw usage objects."""
    def token_count(value: Any) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int) and value >= 0:
            return value
        if isinstance(value, float) and value.is_integer() and value >= 0:
            return int(value)
        return None

    usage_dict = usage if isinstance(usage, dict) else {}
    detail_fields = {
        "input_tokens_details": ("cached_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"),
        "prompt_tokens_details": ("cached_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"),
        "output_tokens_details": ("reasoning_tokens",),
        "completion_tokens_details": ("reasoning_tokens",),
    }
    has_counts = any(
        token_count(usage_dict.get(key)) is not None
        for key in (
            "input_tokens", "prompt_tokens", "output_tokens", "completion_tokens",
            "total_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
        )
    ) or any(
        isinstance(usage_dict.get(detail), dict)
        and any(token_count(usage_dict[detail].get(key)) is not None for key in keys)
        for detail, keys in detail_fields.items()
    )
    normalized = normalize_responses_usage(usage_dict) if has_counts else None
    input_details = normalized.get("input_tokens_details", {}) if normalized else {}
    output_details = normalized.get("output_tokens_details", {}) if normalized else {}
    record = {
        "timestamp": int(time.time()),
        "model": str(model),
        "endpoint": endpoint if endpoint in {"/v1/responses", "/v1/responses/compact"} else "/v1/responses",
        "stream": bool(stream),
        "usage_available": normalized is not None,
        "input_tokens": token_count(normalized.get("input_tokens")) if normalized else None,
        "output_tokens": token_count(normalized.get("output_tokens")) if normalized else None,
        "total_tokens": token_count(normalized.get("total_tokens")) if normalized else None,
        "cached_tokens": token_count(input_details.get("cached_tokens")) if normalized else None,
        "cache_creation_input_tokens": token_count(input_details.get("cache_creation_input_tokens")) if normalized else None,
        "reasoning_tokens": token_count(output_details.get("reasoning_tokens")) if normalized else None,
    }
    print(json.dumps(record, separators=(",", ":")), flush=True)


async def _sse_lines(upstream) -> Any:
    buffer = b""
    async for chunk in upstream.content.iter_chunked(4096):
        buffer += chunk
        while b"\n" in buffer:
            raw, buffer = buffer.split(b"\n", 1)
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("data:"):
                yield line[5:].strip()
    tail = buffer.decode("utf-8", errors="replace").strip()
    if tail.startswith("data:"):
        yield tail[5:].strip()


def _deepseek_stream_failure(line: str) -> str | None:
    """Detect a DeepSeek failure before committing the downstream SSE response."""
    if line == "[DONE]":
        return "DeepSeek Web returned no stream events"
    try:
        chunk = json.loads(line)
    except json.JSONDecodeError:
        return None
    error = chunk.get("error")
    if isinstance(error, dict):
        return str(error.get("message") or "DeepSeek Web returned an empty error")
    choices = chunk.get("choices") or []
    if not choices:
        return None
    delta = choices[0].get("delta") or {}
    content = str(delta.get("content") or "")
    legacy_empty = (
        "DeepSeek Web did not produce a usable tool call or final answer "
        "after two automatic retries"
    )
    if legacy_empty in content:
        return "DeepSeek Web returned an empty response after automatic retries"
    return None


def _anthropic_stream_to_chat_chunk(event: dict[str, Any], model: str) -> dict[str, Any]:
    content = ""
    if event.get("type") == "content_block_delta":
        delta = event.get("delta") or {}
        if delta.get("type") == "text_delta":
            content = delta.get("text", "")
    return {"object": "chat.completion.chunk", "model": model, "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]}


def _compact_request_body(body: dict[str, Any], upstream_model: str) -> dict[str, Any]:
    instructions = body.get("instructions") or _default_compact_instructions()
    return {
        "model": upstream_model,
        "instructions": instructions,
        "input": body.get("input") or [],
        "max_output_tokens": body.get("max_output_tokens") or body.get("max_tokens") or 4096,
        "stream": False,
    }


def _default_compact_instructions() -> str:
    return (
        "Compact the conversation into a concise state handoff for the next Codex turn. "
        "Preserve the active task, user requirements, important file paths, commands already run, "
        "tool results, decisions, blockers, and the latest state. Omit filler and repeated text."
    )


async def _as_compact_response(
    response: web.StreamResponse,
    model: str,
    usage_transform: Any = None,
) -> web.Response:
    if not isinstance(response, web.Response) or response.status >= 400:
        return response
    try:
        payload = json.loads(response.text or "{}")
    except json.JSONDecodeError:
        return response
    output = payload.get("output") if isinstance(payload, dict) else None
    usage = payload.get("usage") if isinstance(payload, dict) else None
    charge_key = str(payload.get("id") or "") if isinstance(payload, dict) else ""
    if isinstance(usage, dict) and callable(usage_transform):
        usage = usage_transform(usage, charge_key)
    summary = _compact_summary_from_output(output)
    compacted = _compact_response_payload(model, summary, usage)
    return web.json_response(compacted)


def _compact_summary_from_output(output: Any) -> str:
    parts: list[str] = []
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "message":
                content = item.get("content") or []
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("text"):
                            parts.append(str(part["text"]))
            elif item.get("type") == "output_text" and item.get("text"):
                parts.append(str(item["text"]))
    return "\n".join(part for part in parts if part).strip()


def _compact_response_payload(model: str, summary: str, usage: Any = None) -> dict[str, Any]:
    now = int(time.time())
    response_id = f"resp_compact_{now}"
    text = summary or "No prior conversation state was available to compact."
    payload = {
        "id": response_id,
        "object": "response",
        "created_at": now,
        "status": "completed",
        "model": model,
        "output": [
            {
                "id": f"msg_compact_{now}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


async def _error_response(upstream, *, slug: str | None = None) -> web.Response:
    text = await upstream.text()
    if slug:
        print(
            f"[err] upstream {slug} returned {upstream.status}: {text[:500]}",
            flush=True,
        )
    return web.Response(status=upstream.status, text=text, content_type=upstream.content_type or "text/plain")


async def _anthropic_error_response(upstream) -> web.Response:
    text = await upstream.text()
    message = text
    error_type = "api_error"
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            message = str(err.get("message") or message)
            error_type = str(err.get("type") or error_type)
        elif payload.get("message"):
            message = str(payload["message"])
    status_type = {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        413: "request_too_large",
        429: "rate_limit_error",
    }.get(upstream.status)
    if status_type:
        error_type = status_type
    body = {
        "type": "error",
        "error": {"type": error_type, "message": message},
    }
    request_id = upstream.headers.get("request-id") or upstream.headers.get("x-request-id")
    if request_id:
        body["request_id"] = request_id
    return web.json_response(body, status=upstream.status)


def _missing_api_key_message(route: ShimModel) -> str:
    env_name = route.raw.get("api_key_env") or route.raw.get("apiKeyEnv")
    if env_name:
        return f"Model {route.slug} has no API key. Set {env_name} or add api_key/apiKey for this model."
    return f"Model {route.slug} has no API key. Add api_key/apiKey or api_key_env/apiKeyEnv for this model."


def _normalize_roles(messages: list[dict]) -> list[dict]:
    result = []
    for message in messages:
        if isinstance(message, dict):
            message = dict(message)
            if message.get("role") == "developer":
                message["role"] = "system"
        result.append(message)
    return result


def _dump_debug_request(slug: str, url: str, body: dict[str, Any]) -> None:
    """Best-effort dump of the last forwarded request body for debugging.

    Writes ``.codex-shim/last_request.json`` next to the rest of the runtime
    state (catalog, pid, log). Failures are silently swallowed — this is a
    debug aid, not a code path the request should depend on.
    """
    try:
        dump_path = DEBUG_DIR / "last_request.json"
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"slug": slug, "url": url, "body": body}
        full = json.dumps(payload, indent=2, default=str)
        if len(full) > 2_000_000:
            messages = body.get("messages") or []
            summary = {
                "slug": slug,
                "url": url,
                "_truncated": True,
                "_full_size": len(full),
                "message_count": len(messages),
                "tool_count": len(body.get("tools") or []),
                "last_3_messages": messages[-3:],
            }
            dump_path.write_text(json.dumps(summary, indent=2, default=str))
        else:
            dump_path.write_text(full)
    except OSError as exc:
        print(f"[debug] dump failed: {exc}", flush=True)


def _current_managed_model() -> str | None:
    """Return the first ``model = "..."`` value from ~/.codex/config.toml."""
    if not CODEX_CONFIG_PATH.exists():
        return None
    try:
        text = CODEX_CONFIG_PATH.read_text()
    except OSError:
        return None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("model = "):
            return stripped.split("=", 1)[1].strip().strip('"')
    return None


_MODEL_LINE_RE = re.compile(r'(?m)^(\s*model\s*=\s*")[^"]*(")')
_PROVIDER_NAME_RE = re.compile(
    r'(\[model_providers\.' + re.escape(PROVIDER_NAME) + r'\][^\[]*?\n\s*name\s*=\s*")[^"]*(")',
    re.DOTALL,
)


def _set_active_model(slug: str, display_name: str | None = None) -> None:
    """Rewrite the active model + provider label in ~/.codex/config.toml."""
    if not CODEX_CONFIG_PATH.exists():
        return
    try:
        text = CODEX_CONFIG_PATH.read_text()
    except OSError:
        return
    text = _MODEL_LINE_RE.sub(rf'\g<1>{slug}\g<2>', text, count=1)
    if display_name:
        text = _PROVIDER_NAME_RE.sub(rf'\g<1>{display_name}\g<2>', text, count=1)
    try:
        CODEX_CONFIG_PATH.write_text(text)
    except OSError as exc:
        print(f"[switch] failed to write {CODEX_CONFIG_PATH}: {exc}", flush=True)
        return
    print(f"[switch] set active model to {slug} ({display_name})", flush=True)


def _restart_codex_app() -> None:
    """Quit and relaunch Codex Desktop in a background thread (non-blocking).

    Cross-platform: ``taskkill`` + ``Codex.exe`` on Windows, ``osascript`` +
    ``open -a Codex`` on macOS. Linux has no Codex Desktop build today, so
    the branch is a no-op there.
    """
    import os as _os
    import subprocess as _subprocess
    import threading as _threading
    import time as _time

    def _do_restart() -> None:
        try:
            if _os.name == "nt":
                _subprocess.run(
                    ["taskkill", "/IM", "Codex.exe", "/F"],
                    check=False,
                    stdout=_subprocess.DEVNULL,
                    stderr=_subprocess.DEVNULL,
                )
                _time.sleep(1.5)
                local_appdata = _os.environ.get("LOCALAPPDATA", "")
                codex_exe = Path(local_appdata) / "Programs" / "Codex" / "Codex.exe"
                if codex_exe.exists():
                    _subprocess.Popen([str(codex_exe)])
                else:
                    _subprocess.Popen(["Codex.exe"], shell=True)
            elif sys.platform == "darwin":
                quit_script = 'tell application "Codex" to if it is running then quit'
                _subprocess.run(
                    ["osascript", "-e", quit_script],
                    check=False,
                    stdout=_subprocess.DEVNULL,
                    stderr=_subprocess.DEVNULL,
                )
                _time.sleep(1.5)
                _subprocess.Popen(["open", "-a", "Codex"])
        except OSError:
            pass

    _threading.Thread(target=_do_restart, daemon=True).start()


def _picker_html(picker_token: str) -> str:
    token_json = json.dumps(picker_token).replace("<", "\\u003c")
    html = '''<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Codex Shim - Model Picker</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #0d1117; color: #c9d1d9;
    display: flex; justify-content: center; align-items: center;
    min-height: 100vh; padding: 20px;
  }
  .container { max-width: 500px; width: 100%; }
  h1 { font-size: 24px; margin-bottom: 8px; color: #f0f6fc; }
  .subtitle { color: #8b949e; margin-bottom: 24px; font-size: 14px; }
  .model-card {
    background: #161b22; border: 1px solid #30363d; border-radius: 8px;
    padding: 16px; margin-bottom: 12px; cursor: pointer;
    transition: all 0.15s ease; display: flex; align-items: center;
    justify-content: space-between;
  }
  .model-card:hover { border-color: #58a6ff; background: #1c2333; }
  .model-card.active { border-color: #3fb950; background: #1a2e1a; }
  .model-info { flex: 1; }
  .model-name { font-size: 16px; font-weight: 600; color: #f0f6fc; }
  .model-provider { font-size: 12px; color: #8b949e; margin-top: 4px; }
  .model-badge {
    font-size: 11px; padding: 2px 8px; border-radius: 12px;
    font-weight: 600; text-transform: uppercase;
  }
  .badge-active { background: #1a4d2e; color: #3fb950; }
  .badge-switch { background: #1c2333; color: #58a6ff; }
  .status { text-align: center; margin-top: 16px; font-size: 14px; min-height: 20px; }
  .status.ok { color: #3fb950; }
  .status.err { color: #f85149; }
  .status.loading { color: #d29922; }
  .restart-note { color: #8b949e; font-size: 12px; text-align: center; margin-top: 8px; }
  .opt { display: flex; align-items: center; justify-content: center; gap: 8px; margin-top: 12px; }
  .opt label { font-size: 13px; color: #8b949e; cursor: pointer; }
  .opt input { cursor: pointer; }
</style>
</head>
<body>
<div class="container">
  <h1>Model Picker</h1>
  <p class="subtitle">Choose the active model for Codex Desktop</p>
  <div id="models"><div class="status loading">Loading models...</div></div>
  <div class="opt">
    <input type="checkbox" id="autoRestart" checked>
    <label for="autoRestart">Auto-restart Codex after switching</label>
  </div>
  <div id="status" class="status"></div>
  <p class="restart-note">Codex needs to restart to use the new model</p>
</div>
<script>
const PICKER_TOKEN = @@TOKEN_JSON@@;
async function loadModels() {
  const res = await fetch('/api/models');
  const models = await res.json();
  const container = document.getElementById('models');
  container.innerHTML = '';
  models.forEach(m => {
    const card = document.createElement('div');
    card.className = 'model-card' + (m.active ? ' active' : '');
    const info = document.createElement('div');
    info.className = 'model-info';
    const name = document.createElement('div');
    name.className = 'model-name';
    name.textContent = m.display_name;
    const prov = document.createElement('div');
    prov.className = 'model-provider';
    prov.textContent = m.provider + ' \u00b7 ' + m.slug;
    info.appendChild(name);
    info.appendChild(prov);
    const badge = document.createElement('span');
    badge.className = 'model-badge ' + (m.active ? 'badge-active' : 'badge-switch');
    badge.textContent = m.active ? 'Active' : 'Switch';
    card.appendChild(info);
    card.appendChild(badge);
    if (!m.active) {
      card.onclick = () => switchModel(m.slug);
    }
    container.appendChild(card);
  });
}
async function switchModel(slug) {
  const status = document.getElementById('status');
  const restart = document.getElementById('autoRestart').checked;
  status.className = 'status loading';
  status.textContent = 'Switching to ' + slug + '...';
  try {
    const res = await fetch('/api/switch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json', '@@PICKER_HEADER@@': PICKER_TOKEN},
      body: JSON.stringify({slug, restart_codex: restart})
    });
    const data = await res.json();
    if (data.ok) {
      status.className = 'status ok';
      status.textContent = 'Switched to ' + slug + (restart ? ' \u2014 Codex restarting...' : '');
      setTimeout(loadModels, 1000);
    } else {
      status.className = 'status err';
      status.textContent = data.error || 'Failed';
    }
  } catch(e) {
    status.className = 'status err';
    status.textContent = 'Error: ' + e.message;
  }
}
loadModels();
</script>
</body>
</html>'''
    return (
        html.replace("@@TOKEN_JSON@@", token_json, 1).replace("@@PICKER_HEADER@@", PICKER_TOKEN_HEADER, 1)
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)

    transport = LocalResponses.configured(os.environ.get("SHIM_DS_RESPONSES_PORT"),
                                          DEEPSEEK_API_KEY_FILE.parent)
    if transport and (not _deepseek_available() or URL(transport.origin).port == args.port):
        parser.error("A separate local adapter port and local status key are required")
    proxy_ip = None
    if key_path := os.environ.get("SHIM_DS_API_KEY_FILE"):
        if proxy := os.environ.get("SHIM_DS_TRUSTED_PROXY_IP"):
            addr = ipaddress.ip_address(proxy)
            if not addr.is_private or addr.is_unspecified or addr.is_multicast:
                parser.error("DeepSeek requires a private proxy address")
            proxy_ip = str(addr)
        if transport or (args.host != "127.0.0.1" and not proxy_ip):
            parser.error("DeepSeek API requires loopback or a trusted proxy and no local adapter")
        transport = OfficialResponses(Path(key_path))
    shim = ShimServer(args.settings, host=args.host, responses_transport=transport)
    shim._ds_proxy_ip = proxy_ip
    app = shim.app()
    home = os.environ.get("SHIM_DS_FIREFOX_HOME", "/config/.local/share/codex-shim-v2")
    if not isinstance(transport, OfficialResponses):
        shim._firefox = FirefoxHeartbeat(Path(home))
    if shim._firefox and _deepseek_available():
        shim._ds = ds.DeepSeekStatus(DEEPSEEK_RUN_SCRIPT.with_name("account-restricted"))
        configure_heartbeat_log()
        app.cleanup_ctx.append(shim._monitor_deepseek)
    web.run_app(app, host=args.host, port=args.port, handle_signals=True)


if __name__ == "__main__":
    main()
