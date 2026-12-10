"""Translate streamed OpenAI chat-completion chunks into Anthropic SSE events."""

from __future__ import annotations

from typing import Any, Dict, List

# ── Streaming SSE event translation ────────────────────────────────────────────


class StreamingToolCallAccumulator:
    """Accumulate fragmented OpenAI tool_call deltas into complete calls.

    OpenAI streams tool calls as fragments:
        delta.tool_calls[0].id = "call_abc"
        delta.tool_calls[0].function.name = "read_file"
        delta.tool_calls[0].function.arguments = "{\"pa"   (partial JSON)
        delta.tool_calls[0].function.arguments = "th\":\"x\"}"

    This accumulator reconstructs the full tool calls for re-emission as
    Anthropic ``input_json_delta`` events.
    """

    def __init__(self):
        self._slots: Dict[int, Dict[str, Any]] = {}
        self._block_indexes: Dict[int, int] = {}
        self._open_blocks: Dict[int, bool] = {}
        self._next_block_index = 0
        self._text_block_index = None
        self._thinking_block_index = None
        self._finished = False

    def feed(self, delta_tool_calls: List[Dict]) -> None:
        for tc in delta_tool_calls:
            idx = tc.get("index", 0)
            slot = self._slots.setdefault(idx, {"id": "", "name": "", "args": ""})
            if tc.get("id"):
                slot["id"] = tc["id"]
            fn = tc.get("function", {})
            if fn.get("name"):
                slot["name"] += fn["name"]
            if fn.get("arguments"):
                slot["args"] += fn["arguments"]

    @property
    def tool_calls(self) -> List[Dict]:
        return [
            {"id": s["id"] or f"call_{i}", "name": s["name"], "arguments": s["args"]}
            for i, s in sorted(self._slots.items())
        ]

    @property
    def open_block_indexes(self) -> List[int]:
        return sorted(self._open_blocks)

    @property
    def finished(self) -> bool:
        return self._finished


def openai_chunk_to_anthropic_events(
    chunk: Dict,
    msg_id: str,
    model: str,
    accumulator: StreamingToolCallAccumulator,
    started: bool,
) -> tuple:
    """Translate one OpenAI streaming chunk into Anthropic SSE events.

    Returns (events_list, started_flag). The caller emits these as SSE
    ``event: ...\\ndata: ...`` pairs.
    """
    events: List[Dict] = []
    new_started = started

    def _start_message():
        return {
            "event": "message_start",
            "data": {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        }

    if not started:
        events.append(_start_message())
        new_started = True

    choices = chunk.get("choices", [])
    if not choices:
        usage = chunk.get("usage")
        if usage:
            events.append(
                {
                    "event": "message_delta",
                    "data": {
                        "type": "message_delta",
                        "delta": {},
                        "usage": {"output_tokens": usage.get("completion_tokens", 0)},
                    },
                }
            )
        return events, new_started

    choice = choices[0]
    delta = choice.get("delta", {})

    def _start_block(block_type: str, **content_block):
        index = accumulator._next_block_index
        accumulator._next_block_index += 1
        accumulator._open_blocks[index] = True
        events.append(
            {
                "event": "content_block_start",
                "data": {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": block_type, **content_block},
                },
            }
        )
        return index

    content = delta.get("content")
    if content:
        if accumulator._text_block_index is None:
            accumulator._text_block_index = _start_block("text", text="")
        events.append(
            {
                "event": "content_block_delta",
                "data": {
                    "type": "content_block_delta",
                    "index": accumulator._text_block_index,
                    "delta": {"type": "text_delta", "text": content},
                },
            }
        )

    reasoning = delta.get("reasoning_content") or delta.get("thinking")
    if reasoning:
        if accumulator._thinking_block_index is None:
            accumulator._thinking_block_index = _start_block("thinking", thinking="")
        events.append(
            {
                "event": "content_block_delta",
                "data": {
                    "type": "content_block_delta",
                    "index": accumulator._thinking_block_index,
                    "delta": {"type": "thinking_delta", "thinking": reasoning},
                },
            }
        )

    delta_tool_calls = delta.get("tool_calls") or []
    if delta_tool_calls:
        accumulator.feed(delta_tool_calls)
        for tool_call in delta_tool_calls:
            source_index = tool_call.get("index", 0)
            function = tool_call.get("function", {})
            slot = accumulator._slots[source_index]
            block_index = accumulator._block_indexes.get(source_index)
            if block_index is None and slot["name"] and slot["args"]:
                block_index = _start_block(
                    "tool_use",
                    id=slot["id"] or f"call_{source_index}",
                    name=slot["name"],
                    input={},
                )
                accumulator._block_indexes[source_index] = block_index
            if block_index is not None and function.get("arguments"):
                events.append(
                    {
                        "event": "content_block_delta",
                        "data": {
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": function["arguments"],
                            },
                        },
                    }
                )

    finish_reason = choice.get("finish_reason")
    if finish_reason:
        if finish_reason == "stop" and accumulator._slots:
            finish_reason = "tool_calls"
        for source_index, slot in accumulator._slots.items():
            if slot["name"] and source_index not in accumulator._block_indexes:
                block_index = _start_block(
                    "tool_use",
                    id=slot["id"] or f"call_{source_index}",
                    name=slot["name"],
                    input={},
                )
                accumulator._block_indexes[source_index] = block_index
        for index in sorted(accumulator._open_blocks):
            events.append(
                {
                    "event": "content_block_stop",
                    "data": {"type": "content_block_stop", "index": index},
                }
            )
        accumulator._open_blocks.clear()
        stop_reason = {
            "tool_calls": "tool_use",
            "length": "max_tokens",
        }.get(finish_reason, "end_turn")
        delta_body = {"stop_reason": stop_reason}
        events.append(
            {
                "event": "message_delta",
                "data": {"type": "message_delta", "delta": delta_body},
            }
        )
        accumulator._finished = True

    return events, new_started
