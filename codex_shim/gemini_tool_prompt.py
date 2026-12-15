# Adapted from Avasz/gemini-web-to-openai-proxy app/tools.py @ 9e20a7679d0ade86175aa093b45cb1f6ddcd0ad8
# MIT License
#
# Copyright (c) 2026 avasz
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from __future__ import annotations
import json
from dataclasses import dataclass, field
from typing import Any

_FENCE_TAG = "tool_call"


@dataclass
class ToolSpec:
    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)


def build_tool_instructions(tools: list[ToolSpec]) -> str:
    """Required, single-call subset; the Firefox UI may strip code fences."""
    lines = [
        "## Tool-calling protocol",
        "You are running inside an application that connects you to the caller's "
        "own tools. The caller executes them and sends you the result.",
        f"Return exactly one {_FENCE_TAG} object, no markdown or prose:",
        '{"name": "<tool name>", "arguments": {<args matching that tool\'s schema>}}',
        "Use the exact argument names from the tool's JSON Schema below.",
        "If blocked, use finish to explain. Never guess tool results.",
        "Tools:",
    ]
    for t in tools:
        params = json.dumps(t.parameters, ensure_ascii=False) if t.parameters else "{}"
        desc = f" — {t.description}" if t.description else ""
        lines.append(f"- `{t.name}`{desc}\n  arguments JSON Schema: {params}")

    return "\n".join(lines)
