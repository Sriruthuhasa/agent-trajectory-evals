"""Extract the tool-call trajectory and the final answer from an agent transcript.

Supported transcript shapes (they can be mixed in one list):

* OpenAI Chat Completions: assistant messages with ``tool_calls``
* Anthropic Messages: assistant ``content`` blocks of ``type: "tool_use"``
* OpenAI Responses API: top-level items of ``type: "function_call"``
* Plain records: ``{"name": "search", "args": {...}}`` (no ``role`` / ``type``)

>>> msgs = [
...     {"role": "user", "content": "Weather in Paris?"},
...     {"role": "assistant", "content": None, "tool_calls": [
...         {"id": "c1", "type": "function",
...          "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
...     {"role": "tool", "tool_call_id": "c1", "content": "18C"},
...     {"role": "assistant", "content": "It is 18C in Paris."},
... ]
>>> [(c.name, c.args) for c in extract_calls(msgs)]
[('get_weather', {'city': 'Paris'})]
>>> final_answer(msgs)
'It is 18C in Paris.'
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional

__all__ = ["ToolCall", "extract_calls", "final_answer"]

_ARG_KEYS = ("args", "arguments", "input")


@dataclass
class ToolCall:
    """One tool call made by the agent.

    ``parse_error`` is True when the arguments were a JSON string that could not be
    decoded; ``raw_args`` then keeps the original string and ``args`` is ``{}``.
    """

    name: str
    args: dict = field(default_factory=dict)
    id: Optional[str] = None
    raw_args: Optional[str] = None
    parse_error: bool = False

    def key(self) -> str:
        """Stable identity of (name, args), used to find duplicate calls."""
        return self.name + "\x00" + json.dumps(self.args, sort_keys=True, default=str)

    def __str__(self) -> str:
        inner = ", ".join(f"{k}={v!r}" for k, v in self.args.items())
        return f"{self.name}({inner})"


def _make_call(name: Any, args: Any, call_id: Any = None) -> ToolCall:
    raw = None
    parse_error = False
    if isinstance(args, str):
        raw = args
        if args.strip() == "":
            args = {}
        else:
            try:
                args = json.loads(args)
            except ValueError:
                args, parse_error = {}, True
    if args is None:
        args = {}
    if not isinstance(args, dict):
        # e.g. a JSON list or scalar: keep it, but under a fixed key
        args = {"__value__": args}
    return ToolCall(str(name), args, None if call_id is None else str(call_id), raw, parse_error)


def _calls_in(item: Any) -> Iterable[ToolCall]:
    if not isinstance(item, dict):
        return
    # OpenAI Responses API item
    if item.get("type") == "function_call" and "name" in item:
        yield _make_call(item["name"], item.get("arguments"), item.get("call_id") or item.get("id"))
        return
    role = item.get("role")
    if role is None and "type" not in item and "name" in item and any(k in item for k in _ARG_KEYS):
        args = next(item[k] for k in _ARG_KEYS if k in item)
        yield _make_call(item["name"], args, item.get("id"))
        return
    if role != "assistant":
        return
    # OpenAI Chat Completions
    for tc in item.get("tool_calls") or []:
        fn = tc.get("function") or {}
        if "name" in fn:
            yield _make_call(fn["name"], fn.get("arguments"), tc.get("id"))
    # Anthropic content blocks
    content = item.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                yield _make_call(block.get("name", ""), block.get("input"), block.get("id"))


def extract_calls(messages: Iterable[Any]) -> List[ToolCall]:
    """Return every tool call in ``messages``, in the order the agent made them."""
    calls: List[ToolCall] = []
    for item in messages or []:
        if isinstance(item, ToolCall):
            calls.append(item)
        else:
            calls.extend(_calls_in(item))
    return calls


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in ("text", "output_text"):
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p)
    return ""


def final_answer(messages: Iterable[Any]) -> str:
    """Text of the last assistant message that has any text ("" if none)."""
    for item in reversed(list(messages or [])):
        if isinstance(item, dict) and item.get("role") == "assistant":
            text = _text_of(item.get("content"))
            if text.strip():
                return text
    return ""
