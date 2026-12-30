import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from codex_shim import server as srv


def _settings_path(tmp_path):
    models = [
        ("workbuddy-cheap", "gpt-6-luna"),
        ("workbuddy-glm-flash", "glm-5.3-flash"),
        ("workbuddy-deepseek-flash", "deepseek-v4.1-flash"),
        ("workbuddy-hy4-flash", "hy4flash-free"),
        ("workbuddy-sol", "gpt-6.1-sol"),
    ]
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "customModels": [
                    {
                        "slug": slug,
                        "model": model,
                        "provider": "generic-chat-completion-api",
                        "base_url": "http://127.0.0.1:8788/v1",
                        "api_key": "test-key",
                    }
                    for slug, model in models
                ]
            }
        )
    )
    return settings


def _response_json():
    return web.json_response(
        {
            "id": "resp_test",
            "object": "response",
            "status": "completed",
            "model": "deepseek-v4.1-flash",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                }
            ],
        }
    )


def test_workbuddy_headers_select_exclusive_realm(tmp_path):
    shim = srv.ShimServer(_settings_path(tmp_path))

    cheap = shim.settings.by_slug_or_model("workbuddy-cheap")
    assert srv._openai_headers(cheap)["X-Realm"] == "intl"

    deepseek = shim.settings.by_slug_or_model("workbuddy-deepseek-flash")
    assert "X-Realm" not in srv._openai_headers(deepseek)


@pytest.mark.parametrize(
    ("text", "expected_text", "expected_platform"),
    [
        ("[workbuddy-deepseek-flash] hello", "hello", "workbuddy-deepseek-flash"),
        ("[workbuddy-hy4-flash] hello", "hello", "workbuddy-hy4-flash"),
        ("[WORKBUDDY-GLM-FLASH] hello", "hello", "workbuddy-glm-flash"),
        (
            "# Context from my IDE setup:\n"
            "## My request:\n"
            "[workbuddy-deepseek-flash] 你继续研发",
            "# Context from my IDE setup:\n## My request:\n你继续研发",
            "workbuddy-deepseek-flash",
        ),
    ],
)
def test_workbuddy_prefix_is_recognized_and_stripped(
    text, expected_text, expected_platform
):
    body, platform = srv._check_and_strip_platform_prefix({"input": text})

    assert platform == expected_platform
    assert body["input"] == expected_text


@pytest.mark.parametrize("prefix", ["workbuddy-", "workbuddy-bad/name"])
def test_invalid_workbuddy_prefix_is_not_recognized(prefix):
    original = {"input": f"[{prefix}] hello"}

    body, platform = srv._check_and_strip_platform_prefix(original)

    assert platform is None
    assert body == original


@pytest.mark.parametrize(
    ("prefix", "expected_slug", "expected_model"),
    [
        ("workbuddy-hy4-flash", "workbuddy-hy4-flash", "hy4flash-free"),
        (
            "workbuddy-kimi-k3.2-flash",
            "workbuddy-kimi-k3.2-flash",
            "kimi-k3.2-flash",
        ),
    ],
)
async def test_responses_routes_workbuddy_prefix_to_configured_model(
    monkeypatch, tmp_path, prefix, expected_slug, expected_model
):
    captured = {}

    async def post_openai_chat(self, request, route, body, as_responses):
        captured["route"] = route
        captured["body"] = body
        captured["as_responses"] = as_responses
        return _response_json()

    async def chatgpt_passthrough(*args, **kwargs):
        pytest.fail("ChatGPT passthrough must not be called for a WorkBuddy prefix")

    async def claude_fallback(*args, **kwargs):
        pytest.fail("Claude fallback must not be called for a WorkBuddy prefix")

    monkeypatch.setattr(srv, "chatgpt_passthrough_available", lambda: True)
    monkeypatch.setattr(srv.ShimServer, "_post_openai_chat", post_openai_chat)
    monkeypatch.setattr(srv.ShimServer, "_chatgpt_passthrough", chatgpt_passthrough)
    monkeypatch.setattr(srv.ShimServer, "_claude_gateway_fallback", claude_fallback)

    shim = srv.ShimServer(_settings_path(tmp_path))
    async with TestClient(TestServer(shim.app())) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "us-anthropic-claude-opus-5",
                "first_platform": "workbuddy-cheap",
                "input": f"[{prefix}] hello",
                "stream": False,
            },
        )
        assert response.status == 200, await response.text()

    assert captured["route"].slug == expected_slug
    assert captured["route"].model == expected_model
    assert captured["as_responses"] is True
    assert captured["body"]["model"] == expected_model
    assert captured["body"]["messages"] == [
        {"role": "user", "content": "hello"}
    ]
    assert "[workbuddy-hy4-flash]" not in json.dumps(
        captured["body"], ensure_ascii=False
    )


async def test_workbuddy_repeated_tool_call_disables_tools(monkeypatch, tmp_path):
    captured = {}

    async def post_openai_chat(self, request, route, body, as_responses):
        captured["body"] = body
        return _response_json()

    monkeypatch.setattr(srv.ShimServer, "_post_openai_chat", post_openai_chat)

    repeated = {
        "type": "custom_tool_call",
        "name": "apply_patch",
        "call_id": "call_1",
        "input": "*** Begin Patch\n*** End Patch",
    }
    inputs = [
        {"type": "message", "role": "user", "content": "fix it"},
        repeated,
        dict(repeated, call_id="call_2"),
        dict(repeated, call_id="call_3"),
    ]

    shim = srv.ShimServer(_settings_path(tmp_path))
    async with TestClient(TestServer(shim.app())) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "us-anthropic-claude-opus-5",
                "first_platform": "workbuddy-hy4-flash",
                "input": inputs,
                "tools": [
                    {
                        "type": "custom",
                        "name": "apply_patch",
                        "description": "patch files",
                    }
                ],
            },
        )
        assert response.status == 200, await response.text()

    assert captured["body"]["tools"] == []
    guidance = captured["body"]["messages"][0]["content"]
    assert "apply_patch" in guidance
    assert "3 times" in guidance


async def test_workbuddy_repairs_duplicate_and_orphan_tool_records(
    monkeypatch, tmp_path
):
    captured = {}

    async def post_openai_chat(self, request, route, body, as_responses):
        captured["body"] = body
        return _response_json()

    monkeypatch.setattr(srv.ShimServer, "_post_openai_chat", post_openai_chat)

    def call(call_id, command):
        return {
            "type": "function_call",
            "call_id": call_id,
            "name": "exec_command",
            "arguments": json.dumps({"cmd": command}),
        }

    def output(call_id, text):
        return {
            "type": "function_call_output",
            "call_id": call_id,
            "output": text,
        }

    inputs = [
        {"type": "message", "role": "user", "content": "run checks"},
        call("call_workbuddy_0", "first"),
        output("call_workbuddy_0", "first result"),
        call("call_workbuddy_0", "second"),
        output("call_workbuddy_0", "second result"),
        {
            "type": "function_call_output",
            "name": "ide_context",
            "output": "orphan context",
        },
    ]

    shim = srv.ShimServer(_settings_path(tmp_path))
    async with TestClient(TestServer(shim.app())) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "us-anthropic-claude-opus-5",
                "first_platform": "workbuddy-deepseek-flash",
                "input": inputs,
            },
        )
        assert response.status == 200, await response.text()

    messages = captured["body"]["messages"]
    calls = [
        tool_call["id"]
        for message in messages
        if message.get("role") == "assistant"
        for tool_call in message.get("tool_calls", [])
    ]
    results = [
        message.get("tool_call_id")
        for message in messages
        if message.get("role") == "tool"
    ]
    assert len(calls) == 2
    assert len(set(calls)) == 2
    assert calls == results
    assert "orphan context" not in json.dumps(captured["body"], ensure_ascii=False)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (["[hy4", "flash-free] ", "[hy4flash-free] ", "done"], "done"),
        (["[hy4", "flash-free] ", "[hy4", "flash-free] "], "任务尚未完成"),
        (["[note", "] done"], "[note] done"),
    ],
)
async def test_workbuddy_stream_omits_model_header(tmp_path, content, expected):
    async def chat(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for fragment in content:
            payload = {"choices": [{"delta": {"content": fragment}}]}
            await response.write(
                f"data: {json.dumps(payload)}\n\n".encode()
            )
        await response.write(
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)

    async with TestClient(TestServer(upstream)) as upstream_client:
        settings = tmp_path / "settings.json"
        settings.write_text(
            json.dumps(
                {
                    "customModels": [
                        {
                            "slug": "workbuddy-hy4-flash",
                            "model": "hy4flash-free",
                            "provider": "generic-chat-completion-api",
                            "base_url": str(upstream_client.make_url("/v1")),
                            "api_key": "test-key",
                        }
                    ]
                }
            )
        )
        shim = srv.ShimServer(settings)
        async with TestClient(TestServer(shim.app())) as client:
            response = await client.post(
                "/v1/responses",
                json={
                    "model": "us-anthropic-claude-opus-5",
                    "first_platform": "workbuddy-hy4-flash",
                    "input": "[workbuddy-hy4-flash] finish",
                    "stream": True,
                },
            )
            assert response.status == 200, await response.text()
            text = await response.text()
    deltas = "".join(
        event["delta"]
        for line in text.splitlines()
        if line.startswith("data: ") and line[6:].strip() != "[DONE]"
        for raw in [line[6:].strip()]
        if raw != "[DONE]"
        for event in [json.loads(raw)]
        if event.get("type") == "response.output_text.delta"
    )

    assert expected in deltas
    assert "[hy4flash-free]" not in deltas


async def _post_workbuddy_stream_events(tmp_path, fragments, *, tools=None):
    async def chat(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for fragment in fragments:
            payload = {"choices": [{"delta": {"content": fragment}}]}
            await response.write(f"data: {json.dumps(payload)}\n\n".encode())
        await response.write(
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    async with TestClient(TestServer(upstream)) as upstream_client:
        settings = tmp_path / "settings.json"
        settings.write_text(
            json.dumps(
                {
                    "customModels": [
                        {
                            "slug": "workbuddy-hy4-flash",
                            "model": "hy4flash-free",
                            "provider": "generic-chat-completion-api",
                            "base_url": str(upstream_client.make_url("/v1")),
                            "api_key": "test-key",
                        }
                    ]
                }
            )
        )
        shim = srv.ShimServer(settings)
        async with TestClient(TestServer(shim.app())) as client:
            response = await client.post(
                "/v1/responses",
                json={
                    "model": "us-anthropic-claude-opus-5",
                    "first_platform": "workbuddy-hy4-flash",
                    "input": "[workbuddy-hy4-flash] finish",
                    "stream": True,
                    **({"tools": tools} if tools else {}),
                },
            )
            assert response.status == 200, await response.text()
            text = await response.text()
    return [
        json.loads(line[6:].strip())
        for line in text.splitlines()
        if line.startswith("data: ") and line[6:].strip() != "[DONE]"
    ]


def _response_function_calls(events):
    completed = next(event for event in events if event["type"] == "response.completed")
    return [
        item
        for item in completed["response"]["output"]
        if item["type"] == "function_call"
    ]


async def test_workbuddy_pseudo_tool_call_recovers_across_stream_chunks(tmp_path):
    events = await _post_workbuddy_stream_events(
        tmp_path,
        [
            "准备\n<tool_ca",
            "lls:6124c78e><tool_call:6124c78e>exec_command",
            "<arg_key:6124c78e>cmd</arg_key:6124c78e>",
            "<arg_value:6124c78e>python3 - <<'PY'\nprint(1)\nPY</arg_value:6124c78e>",
            "<arg_key:6124c78e>workdir</arg_key:6124c78e>",
            "<arg_value:6124c78e>/opt/codes</arg_value:6124c78e>",
            "</tool_call:6124c78e></tool_calls:6124c78e>\n完成",
        ],
    )
    deltas = "".join(
        event["delta"]
        for event in events
        if event["type"] == "response.output_text.delta"
    )
    calls = _response_function_calls(events)

    assert deltas == "准备\n\n完成"
    assert "tool_calls" not in deltas
    assert len(calls) == 1
    assert calls[0]["name"] == "exec_command"
    assert json.loads(calls[0]["arguments"]) == {
        "cmd": "python3 - <<'PY'\nprint(1)\nPY",
        "workdir": "/opt/codes",
    }


async def test_workbuddy_pseudo_tool_call_normalizes_legacy_exec_name(tmp_path):
    events = await _post_workbuddy_stream_events(
        tmp_path,
        [
            '<tool_calls:6124c78e><tool_call:6124c78e>functions.exec'
            '<arg_key:6124c78e>command</arg_key:6124c78e>'
            '<arg_value:6124c78e>ssh backup</arg_value:6124c78e>'
            '</tool_call:6124c78e></tool_calls:6124c78e>'
        ],
        tools=[{"type": "function", "name": "exec_command", "parameters": {}}],
    )

    calls = _response_function_calls(events)

    assert len(calls) == 1
    assert calls[0]["name"] == "exec_command"
    assert json.loads(calls[0]["arguments"]) == {"cmd": "ssh backup"}


async def test_workbuddy_pseudo_tool_call_recovers_multiple_calls(tmp_path):
    events = await _post_workbuddy_stream_events(
        tmp_path,
        [
            "<tool_calls:42><tool_call:42>exec_command"
            "<arg_key:42>cmd</arg_key:42><arg_value:42>pwd</arg_value:42>"
            "</tool_call:42><tool_call:42>exec_command"
            "<arg_key:42>cmd</arg_key:42><arg_value:42>ls</arg_value:42>"
            "</tool_call:42></tool_calls:42>"
        ],
    )
    calls = _response_function_calls(events)

    assert [call["name"] for call in calls] == ["exec_command", "exec_command"]
    assert [json.loads(call["arguments"]) for call in calls] == [
        {"cmd": "pwd"},
        {"cmd": "ls"},
    ]


async def test_workbuddy_pseudo_tool_call_ids_are_unique_across_turns(tmp_path):
    fragments = [
        "<tool_calls:42><tool_call:42>exec_command"
        "<arg_key:42>cmd</arg_key:42><arg_value:42>pwd</arg_value:42>"
        "</tool_call:42></tool_calls:42>"
    ]
    first = _response_function_calls(
        await _post_workbuddy_stream_events(tmp_path, fragments)
    )
    second = _response_function_calls(
        await _post_workbuddy_stream_events(tmp_path, fragments)
    )

    assert first[0]["call_id"] != second[0]["call_id"]


def test_responses_to_chat_remaps_duplicate_tool_call_ids():
    forwarded = srv.responses_to_chat(
        {
            "input": [
                {
                    "type": "function_call",
                    "call_id": "call_workbuddy_0",
                    "name": "exec_command",
                    "arguments": '{"cmd":"pwd"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_workbuddy_0",
                    "output": "/opt/codes",
                },
                {
                    "type": "function_call",
                    "call_id": "call_workbuddy_0",
                    "name": "exec_command",
                    "arguments": '{"cmd":"ls"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_workbuddy_0",
                    "output": "README.md",
                },
            ]
        },
        "deepseek-v4.1-flash",
    )

    assistant_ids = [
        call["id"]
        for message in forwarded["messages"]
        for call in message.get("tool_calls", [])
    ]
    tool_ids = [
        message["tool_call_id"]
        for message in forwarded["messages"]
        if message.get("role") == "tool"
    ]
    assert len(set(assistant_ids)) == 2
    assert tool_ids == assistant_ids


async def test_workbuddy_plain_tool_tags_are_not_parsed(tmp_path):
    content = ["普通 <tool_call> 标签", "和 [note] 不变"]
    events = await _post_workbuddy_stream_events(tmp_path, content)
    deltas = "".join(
        event["delta"]
        for event in events
        if event["type"] == "response.output_text.delta"
    )

    assert deltas == "".join(content)
    assert _response_function_calls(events) == []


async def test_workbuddy_incomplete_pseudo_tool_call_fails_response(tmp_path):
    events = await _post_workbuddy_stream_events(
        tmp_path,
        [
            "<tool_calls:6124c78e><tool_call:6124c78e>exec_command"
            "<arg_key:6124c78e>cmd</arg_key:6124c78e>"
            "<arg_value:6124c78e>pwd</arg_value:6124c78e>"
            "</tool_call:6124c78e>"
        ],
    )
    deltas = "".join(
        event.get("delta", "")
        for event in events
        if event["type"] == "response.output_text.delta"
    )

    assert "tool_calls" not in deltas
    assert not any(event["type"] == "response.completed" for event in events)
    failed = next(event for event in events if event["type"] == "response.failed")
    assert failed["response"]["error"]["code"] == "invalid_pseudo_tool_call"
    assert "任务尚未完成" in failed["response"]["error"]["message"]


async def test_workbuddy_dsml_tool_call_recovers_across_stream_chunks(tmp_path):
    events = await _post_workbuddy_stream_events(
        tmp_path,
        [
            "<｜｜DS",
            "ML｜｜ calls>\n<｜｜DSML｜｜ invoke name=\"exec_command\">\n",
            "<｜｜DSML｜｜ parameter name=\"cmd\" string=\"true\">"
            "python3 - <<'PY'\nprint(1)\nPY</｜｜DSML｜｜ parameter>\n",
            "<｜｜DSML｜｜ parameter name=\"max_output_tokens\" string=\"true\">"
            "30000</｜｜DSML｜｜ parameter>\n",
            "<｜｜DSML｜｜ parameter name=\"workdir\" string=\"true\">"
            "/opt/codes</｜｜DSML｜｜ parameter>\n",
            "<｜｜DSML｜｜ parameter name=\"yield_time_ms\" string=\"true\">"
            "30000</｜｜DSML｜｜ parameter>\n",
            "</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>",
        ],
    )
    deltas = "".join(
        event["delta"]
        for event in events
        if event["type"] == "response.output_text.delta"
    )
    calls = _response_function_calls(events)

    assert deltas == ""
    assert "DSML" not in deltas
    assert len(calls) == 1
    assert calls[0]["name"] == "exec_command"
    assert json.loads(calls[0]["arguments"]) == {
        "cmd": "python3 - <<'PY'\nprint(1)\nPY",
        "max_output_tokens": "30000",
        "workdir": "/opt/codes",
        "yield_time_ms": "30000",
    }


async def test_workbuddy_dsml_multiple_invokes_recover(tmp_path):
    events = await _post_workbuddy_stream_events(
        tmp_path,
        [
            "<｜｜DSML｜｜ calls>\n"
            "<｜｜DSML｜｜ invoke name=\"exec_command\">"
            "<｜｜DSML｜｜ parameter name=\"cmd\" string=\"true\">pwd</｜｜DSML｜｜ parameter>"
            "</｜｜DSML｜｜ invoke>\n"
            "<｜｜DSML｜｜ invoke name=\"exec_command\">"
            "<｜｜DSML｜｜ parameter name=\"cmd\" string=\"true\">ls</｜｜DSML｜｜ parameter>"
            "</｜｜DSML｜｜ invoke>\n"
            "</｜｜DSML｜｜ calls>"
        ],
    )
    calls = _response_function_calls(events)

    assert [call["name"] for call in calls] == ["exec_command", "exec_command"]
    assert [json.loads(call["arguments"]) for call in calls] == [
        {"cmd": "pwd"},
        {"cmd": "ls"},
    ]


async def test_workbuddy_single_bar_dsml_tool_call_recovers(tmp_path):
    events = await _post_workbuddy_stream_events(
        tmp_path,
        [
            "<\uff5cDS",
            "ML\uff5c calls>\n<\uff5cDSML\uff5c invoke name=\"exec_command\">\n",
            "<\uff5cDSML\uff5c parameter name=\"cmd\" string=\"true\">"
            "python3 - <<'PY'\nprint(1)\nPY"
            "</\uff5cDSML\uff5c parameter>\n",
            "<\uff5cDSML\uff5c parameter name=\"workdir\" string=\"true\">"
            "/opt/codes/honeygift"
            "</\uff5cDSML\uff5c parameter>\n",
            "<\uff5cDSML\uff5c parameter name=\"justification\" string=\"true\">"
            "</\uff5cDSML\uff5c parameter>\n",
            "</\uff5cDSML\uff5c invoke>\n",
            "</\uff5cDSML\uff5c calls>",
        ],
    )
    calls = _response_function_calls(events)

    assert [call["name"] for call in calls] == ["exec_command"]
    assert json.loads(calls[0]["arguments"]) == {
        "cmd": "python3 - <<'PY'\nprint(1)\nPY",
        "workdir": "/opt/codes/honeygift",
        "justification": "",
    }


async def test_workbuddy_incomplete_dsml_tool_call_fails_response(tmp_path):
    events = await _post_workbuddy_stream_events(
        tmp_path,
        [
            "<｜｜DSML｜｜ calls>\n"
            "<｜｜DSML｜｜ invoke name=\"exec_command\">"
            "<｜｜DSML｜｜ parameter name=\"cmd\" string=\"true\">pwd</｜｜DSML｜｜ parameter>"
            "</｜｜DSML｜｜ invoke>"
        ],
    )
    deltas = "".join(
        event.get("delta", "")
        for event in events
        if event["type"] == "response.output_text.delta"
    )

    assert "DSML" not in deltas
    assert not any(event["type"] == "response.completed" for event in events)
    failed = next(event for event in events if event["type"] == "response.failed")
    assert failed["response"]["error"]["code"] == "invalid_pseudo_tool_call"
    assert "任务尚未完成" in failed["response"]["error"]["message"]


async def test_workbuddy_prefix_overrides_sticky_chatgpt_session(
    monkeypatch, tmp_path
):
    chatgpt_calls = []
    workbuddy_routes = []

    async def chatgpt_passthrough(
        self, request, body, response_model_override=None, upstream_model=None
    ):
        chatgpt_calls.append(upstream_model)
        return web.json_response({"platform": "chatgpt"})

    async def post_openai_chat(self, request, route, body, as_responses):
        workbuddy_routes.append(route)
        return _response_json()

    async def unexpected_fallback(*args, **kwargs):
        pytest.fail("ChatGPT/Claude fallback must not be called after WorkBuddy switch")

    monkeypatch.setattr(srv, "chatgpt_passthrough_available", lambda: True)
    monkeypatch.setattr(srv.ShimServer, "_chatgpt_passthrough", chatgpt_passthrough)
    monkeypatch.setattr(srv.ShimServer, "_post_openai_chat", post_openai_chat)
    monkeypatch.setattr(
        srv.ShimServer, "_claude_gateway_fallback", unexpected_fallback
    )

    shim = srv.ShimServer(_settings_path(tmp_path))
    prompt_cache_key = "workbuddy-override-session"
    async with TestClient(TestServer(shim.app())) as client:
        first = await client.post(
            "/v1/responses",
            json={
                "model": "us-anthropic-claude-opus-5",
                "prompt_cache_key": prompt_cache_key,
                "input": "[chatgpt-5.6] first",
            },
        )
        assert first.status == 200, await first.text()

        second = await client.post(
            "/v1/responses",
            json={
                "model": "us-anthropic-claude-opus-5",
                "prompt_cache_key": prompt_cache_key,
                "input": "[workbuddy-deepseek-flash] 你继续研发",
            },
        )
        assert second.status == 200, await second.text()

    assert len(chatgpt_calls) == 1
    assert [(route.slug, route.model) for route in workbuddy_routes] == [
        ("workbuddy-deepseek-flash", "deepseek-v4.1-flash")
    ]
    assert shim._session_platforms[prompt_cache_key] == "workbuddy-deepseek-flash"


@pytest.mark.parametrize(
    ("prefix", "expected_slug", "expected_model"),
    [
        (
            "workbuddy-deepseek-flash",
            "workbuddy-deepseek-flash",
            "deepseek-v4.1-flash",
        ),
        (
            "workbuddy-kimi-k3.2-flash",
            "workbuddy-kimi-k3.2-flash",
            "kimi-k3.2-flash",
        ),
    ],
)
async def test_workbuddy_session_keeps_route_for_compact(
    monkeypatch, tmp_path, prefix, expected_slug, expected_model
):
    routes = []

    async def post_openai_chat(self, request, route, body, as_responses):
        routes.append((route.slug, route.model, body))
        return _response_json()

    async def unexpected_fallback(*args, **kwargs):
        pytest.fail("Compact must keep the WorkBuddy route")

    monkeypatch.setattr(srv.ShimServer, "_post_openai_chat", post_openai_chat)
    monkeypatch.setattr(
        srv.ShimServer, "_chatgpt_passthrough", unexpected_fallback
    )
    monkeypatch.setattr(
        srv.ShimServer, "_chatgpt_compact_passthrough", unexpected_fallback
    )
    monkeypatch.setattr(
        srv.ShimServer, "_claude_gateway_fallback", unexpected_fallback
    )
    monkeypatch.setattr(
        srv.ShimServer, "_claude_gateway_compact", unexpected_fallback
    )

    shim = srv.ShimServer(_settings_path(tmp_path))
    prompt_cache_key = "workbuddy-compact-session"
    async with TestClient(TestServer(shim.app())) as client:
        first = await client.post(
            "/v1/responses",
            json={
                "model": "us-anthropic-claude-opus-5",
                "prompt_cache_key": prompt_cache_key,
                "input": f"[{prefix}] 你继续研发",
                "stream": False,
            },
        )
        assert first.status == 200, await first.text()

        compacted = await client.post(
            "/v1/responses/compact",
            json={
                "model": "us-anthropic-claude-opus-5",
                "prompt_cache_key": prompt_cache_key,
                "input": [{"role": "user", "content": "你继续研发"}],
            },
        )
        assert compacted.status == 200, await compacted.text()

    assert [(slug, model) for slug, model, _ in routes] == [
        (expected_slug, expected_model),
        (expected_slug, expected_model),
    ]
    assert "[workbuddy-deepseek-flash]" not in json.dumps(
        routes[1][2], ensure_ascii=False
    )


async def test_ambiguous_workbuddy_connection_returns_404_without_polluting_session(
    tmp_path,
):
    settings_path = _settings_path(tmp_path)
    settings = json.loads(settings_path.read_text())
    settings["customModels"][-1]["base_url"] = "http://127.0.0.1:8789/v1"
    settings_path.write_text(json.dumps(settings))
    shim = srv.ShimServer(settings_path)
    prompt_cache_key = "workbuddy-unknown-session"
    async with TestClient(TestServer(shim.app())) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "us-anthropic-claude-opus-5",
                "prompt_cache_key": prompt_cache_key,
                "input": "[workbuddy-kimi-k3.2-flash] hello",
            },
        )
        assert response.status == 404
        assert "workbuddy-kimi-k3.2-flash" in await response.text()

    assert prompt_cache_key not in shim._session_platforms
