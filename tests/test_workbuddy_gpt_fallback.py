"""WorkBuddy GPT prefix routes strictly to the requested model."""
from __future__ import annotations

import json

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from codex_shim import server as srv

MODELS = web.AppKey("models", list)
DENIAL = (
    'upstream 400: {"code":11158,"msg":"model [gpt-6.2-sol] '
    'is not allowed for user type [personal_free_user]"}'
)


async def _upstream(req: web.Request) -> web.Response:
    body = await req.json()
    req.app[MODELS].append(body["model"])
    if body["model"] == "gpt-6.2-sol":
        return web.json_response({"error": {"message": DENIAL}}, status=400)
    return web.json_response({"error": {"message": "unexpected fallback"}}, status=400)


async def test_workbuddy_gpt_denial_is_returned_without_fallback(tmp_path):
    app = web.Application()
    app[MODELS] = []
    app.router.add_post("/v1/chat/completions", _upstream)

    async with TestServer(app) as upstream:
        settings = tmp_path / "settings.json"
        settings.write_text(
            json.dumps(
                {
                    "customModels": [
                        {
                            "slug": "workbuddy-hy4-flash",
                            "model": "hy4flash-free",
                            "provider": "generic-chat-completion-api",
                            "base_url": f"http://127.0.0.1:{upstream.port}/v1",
                            "api_key": "test-key",
                        }
                    ]
                }
            )
        )

        async with TestClient(TestServer(srv.ShimServer(settings).app())) as client:
            request = {
                "model": "workbuddy-cheap",
                "input": "[workbuddy-gpt-6.2-sol] say pong",
                "stream": True,
            }
            for _ in range(2):
                response = await client.post("/v1/responses", json=request)
                assert response.status == 400
                assert "11158" in await response.text()

    assert app[MODELS] == ["gpt-6.2-sol", "gpt-6.2-sol"]
