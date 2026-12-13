import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from codex_shim import server as srv


def _wrapped(model: str, newline: str) -> tuple[str, str]:
    head = (
        f"# Context from my IDE setup:{newline}"
        f"[gpt-6-astra] context-only label{newline}"
        f"editor: Honey.Gift{newline}"
        f"## My request:{newline}"
        f"{newline}\t "
    )
    return head + f"[{model}] fix the prefix bug", head + "fix the prefix bug"


def _body_for_shape(shape: str, text: str) -> dict:
    if shape == "input_string":
        return {"input": text}
    if shape == "user_content_string":
        return {"input": [{"role": "user", "content": text}]}
    return {
        "input": [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            }
        ]
    }


def _text_for_shape(shape: str, body: dict) -> str:
    if shape == "input_string":
        return body["input"]
    content = body["input"][0]["content"]
    if shape == "user_content_string":
        return content
    return content[0]["text"]


@pytest.mark.parametrize("model", ["gpt-6-astra", "gpt-6.1-sol"])
@pytest.mark.parametrize("shape", ["input_string", "user_content_string", "content_list"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_ide_wrapped_prefix_is_stripped_at_request_start(model, shape, newline):
    text, expected = _wrapped(model, newline)

    body, platform = srv._check_and_strip_platform_prefix(_body_for_shape(shape, text))

    assert platform == model
    assert _text_for_shape(shape, body) == expected


def test_newer_wrapped_prefix_overrides_older_plain_prefix():
    wrapped, expected = _wrapped("gpt-6.1-sol", "\n")
    original = {
        "input": [
            {"role": "user", "content": "[gpt-6-astra] old request"},
            {"role": "assistant", "content": "old response"},
            {"role": "user", "content": wrapped},
        ]
    }

    body, platform = srv._check_and_strip_platform_prefix(original)

    assert platform == "gpt-6.1-sol"
    assert body["input"][0]["content"] == "[gpt-6-astra] old request"
    assert body["input"][2]["content"] == expected


def test_ide_context_label_does_not_trigger_without_request_prefix():
    text = (
        "# Context from my IDE setup:\n"
        "[gpt-6-astra] appears in IDE context\n"
        "## My request:\n"
        "fix the prefix bug"
    )
    original = {"input": text}

    body, platform = srv._check_and_strip_platform_prefix(original)

    assert platform is None
    assert body is original


@pytest.mark.parametrize(
    "text",
    [
        "ordinary text\n## My request:\n[gpt-6.1-sol] do not route",
        "ordinary text\n```\n## My request:\n[gpt-6.1-sol] code sample\n```",
    ],
)
def test_non_ide_request_marker_or_code_label_does_not_trigger(text):
    original = {"input": text}

    body, platform = srv._check_and_strip_platform_prefix(original)

    assert platform is None
    assert body is original


def test_ide_wrapped_nonleading_request_label_does_not_trigger():
    text = (
        "# Context from my IDE setup:\r\n"
        "editor: Honey.Gift\r\n"
        "## My request:\r\n"
        "please inspect this quoted label\r\n"
        "[gpt-6.1-sol] not a routing prefix"
    )
    original = {"input": text}

    body, platform = srv._check_and_strip_platform_prefix(original)

    assert platform is None
    assert body is original


@pytest.mark.parametrize("endpoint", ["/v1/responses", "/v1/responses/compact"])
@pytest.mark.parametrize("model", ["gpt-6-astra", "gpt-6.1-sol"])
async def test_ide_wrapped_prefix_routes_endpoint_to_exact_chatgpt_model(
    monkeypatch, tmp_path, endpoint, model
):
    captured = {}

    async def passthrough(self, request, body, **kwargs):
        captured["body"] = body
        captured.update(kwargs)
        return web.json_response({"ok": True})

    async def unexpected_bedrock(*args, **kwargs):
        pytest.fail("IDE-wrapped GPT prefix must not enter Bedrock")

    monkeypatch.setattr(srv, "chatgpt_passthrough_available", lambda: True)
    monkeypatch.setattr(srv.ShimServer, "_chatgpt_passthrough", passthrough)
    monkeypatch.setattr(srv.ShimServer, "_chatgpt_compact_passthrough", passthrough)
    monkeypatch.setattr(srv.ShimServer, "_post_bedrock", unexpected_bedrock)

    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"customModels": []}))
    text, expected = _wrapped(model, "\r\n")

    async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
        response = await client.post(
            endpoint,
            json={
                "model": "us-anthropic-claude-opus-5",
                "input": text,
                "stream": True,
            },
        )
        assert response.status == 200, await response.text()

    assert captured["upstream_model"] == model
    assert captured["body"]["model"] == model
    assert captured["body"]["input"] == expected
