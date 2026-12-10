"""Translate Anthropic ↔ OpenAI message, tool, and request formats.

Converts messages and tool schemas between the two API shapes so that:
- The **recorder** can capture a real Anthropic-agent session and store it
  in OpenAI chat-completions format (replayable against any endpoint).
- The **player** can replay OpenAI-format recordings against an Anthropic
  endpoint, or vice versa, by translating on the fly.

Streaming SSE event translation lives in :mod:`echobench.streaming_translators`.

This is NOT a full API reimplementation — it covers the message/tool shapes
that coding agents actually use (text, tool_use, tool_result, thinking).

Inspired by agentic-swarm-bench's ``proxy/translators.py``.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List

from echobench.streaming_translators import (
    StreamingToolCallAccumulator as StreamingToolCallAccumulator,
)
from echobench.streaming_translators import (
    openai_chunk_to_anthropic_events as openai_chunk_to_anthropic_events,
)

# ── Message translation: Anthropic → OpenAI ────────────────────────────────────


def anthropic_to_openai_message(msg: Dict) -> Dict:
    """Convert one Anthropic message to OpenAI chat-completions shape.

    Anthropic message structure:
        {"role": "user"|"assistant", "content": str | [content_block, ...]}
    Content block types: {"type": "text", "text": "..."},
                         {"type": "tool_use", "id", "name", "input"},
                         {"type": "tool_result", "tool_use_id", "content"},
                         {"type": "thinking", "thinking": "..."}

    OpenAI structure:
        {"role": "user"|"assistant"|"tool",
         "content": str | None,
         "tool_calls": [{"id", "type": "function",
                         "function": {"name", "arguments": json_str}}],
         "tool_call_id": str}
    """
    role = msg.get("role", "user")
    content = msg.get("content")

    # Simple string content — direct mapping.
    if isinstance(content, str):
        return {"role": role, "content": content}

    if not isinstance(content, list):
        return {"role": role, "content": str(content) if content else ""}

    # Composite content — preserve multimodal parts and extract tool calls.
    text_parts: List[str] = []
    image_parts: List[Dict] = []
    tool_calls: List[Dict] = []
    tool_results: List[Dict] = []
    thinking_parts: List[str] = []

    for block in content:
        btype = block.get("type", "text")
        if btype == "text":
            text_parts.append(block.get("text", ""))
        elif btype == "image":
            source = block.get("source", {})
            if source.get("type") == "base64":
                media_type = source.get("media_type", "application/octet-stream")
                image_url = f"data:{media_type};base64,{source.get('data', '')}"
            elif source.get("type") == "url":
                image_url = source.get("url", "")
            else:
                continue
            image_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": image_url},
                }
            )
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input", {})),
                    },
                }
            )
        elif btype == "tool_result":
            # Anthropic nests tool_result inside a user message; OpenAI uses
            # a separate "tool" role message with tool_call_id.
            result_content = block.get("content", "")
            if isinstance(result_content, list):
                result_parts = []
                for result_block in result_content:
                    if result_block.get("type") == "text":
                        result_parts.append(result_block.get("text", ""))
                    elif result_block.get("type") == "image":
                        source = result_block.get("source", {})
                        if source.get("type") == "base64":
                            media_type = source.get("media_type", "application/octet-stream")
                            image_url = f"data:{media_type};base64,{source.get('data', '')}"
                        elif source.get("type") == "url":
                            image_url = source.get("url", "")
                        else:
                            continue
                        result_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": image_url},
                            }
                        )
                if any(isinstance(part, dict) for part in result_parts):
                    result_content = [
                        {"type": "text", "text": part} if isinstance(part, str) else part for part in result_parts
                    ]
                else:
                    result_content = " ".join(result_parts)
            tool_results.append(
                {
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id", ""),
                    "content": result_content,
                }
            )
        elif btype == "thinking":
            thinking_parts.append(block.get("thinking", ""))

    result: Dict[str, Any] = {"role": role}

    # Assistant turns may carry both text and tool_calls.
    if role == "assistant":
        result["content"] = "\n".join(text_parts) if text_parts else (None if tool_calls else "")
        if tool_calls:
            result["tool_calls"] = tool_calls
        if thinking_parts:
            result["reasoning_content"] = "\n".join(thinking_parts)
    # User turns with tool_results become separate "tool" messages.
    elif tool_results:
        # If there's also text, keep it as a user message; tool results go
        # to separate messages (caller handles splitting).
        if text_parts or image_parts:
            result["content"] = (
                [
                    *({"type": "text", "text": text} for text in text_parts),
                    *image_parts,
                ]
                if image_parts
                else "\n".join(text_parts)
            )
            result["_tool_results"] = tool_results  # caller extracts these
        else:
            # Pure tool result — return the first one; caller handles multiple.
            return tool_results[0] if len(tool_results) == 1 else {"_tool_results": tool_results}
    else:
        if image_parts:
            result["content"] = [
                *({"type": "text", "text": text} for text in text_parts),
                *image_parts,
            ]
        else:
            result["content"] = "\n".join(text_parts) if text_parts else ""

    return result


def anthropic_messages_to_openai(messages: List[Dict]) -> List[Dict]:
    """Convert a full Anthropic message list to OpenAI format."""
    out: List[Dict] = []
    for msg in messages:
        converted = anthropic_to_openai_message(msg)
        if "_tool_results" in converted:
            # Split: keep the user text message, then append tool result messages.
            tool_results = converted.pop("_tool_results")
            if converted.get("content"):
                out.append(converted)
            out.extend(tool_results)
        elif isinstance(converted, list):
            out.extend(converted)
        else:
            out.append(converted)
    return out


def anthropic_request_to_openai(body: Dict) -> Dict:
    """Convert the request-level Anthropic fields used by Messages API."""
    messages = anthropic_messages_to_openai(body.get("messages", []))
    system = body.get("system")
    if isinstance(system, str) and system:
        messages.insert(0, {"role": "system", "content": system})
    elif isinstance(system, list):
        system_text = "\n".join(block.get("text", "") for block in system if block.get("type") == "text")
        if system_text:
            messages.insert(0, {"role": "system", "content": system_text})

    converted = {"messages": messages}
    if body.get("tools"):
        converted["tools"] = anthropic_tools_to_openai(body["tools"])
    if body.get("max_tokens") is not None:
        converted["max_tokens"] = body["max_tokens"]
    for name in ("temperature", "top_p", "top_k", "stop_sequences"):
        if name in body:
            target = "stop" if name == "stop_sequences" else name
            converted[target] = body[name]
    tool_choice = body.get("tool_choice")
    if isinstance(tool_choice, dict):
        choice_type = tool_choice.get("type")
        if choice_type in ("auto", "none"):
            converted["tool_choice"] = choice_type
        elif choice_type == "any":
            converted["tool_choice"] = "required"
        elif choice_type == "tool":
            converted["tool_choice"] = {
                "type": "function",
                "function": {"name": tool_choice.get("name", "")},
            }
    return converted


# ── Tool schema translation ───────────────────────────────────────────────────


def anthropic_tools_to_openai(tools: List[Dict]) -> List[Dict]:
    """Convert Anthropic tool definitions to OpenAI function-calling shape.

    Anthropic: {"name", "description", "input_schema": {...}}
    OpenAI:    {"type": "function", "function": {"name", "description", "parameters": {...}}}
    """
    out = []
    for t in tools:
        out.append(
            {
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                },
            }
        )
    return out


def openai_response_to_anthropic(response: Dict) -> Dict:
    """Convert a non-streaming chat completion to an Anthropic message."""
    choice = response["choices"][0]
    message = choice["message"]
    content = []
    reasoning = message.get("reasoning_content") or message.get("thinking")
    if reasoning:
        content.append({"type": "thinking", "thinking": reasoning})
    if message.get("content"):
        content.append({"type": "text", "text": message["content"]})
    for tool_call in message.get("tool_calls") or []:
        function = tool_call["function"]
        content.append(
            {
                "type": "tool_use",
                "id": tool_call["id"],
                "name": function["name"],
                "input": json.loads(function.get("arguments") or "{}"),
            }
        )
    usage = response.get("usage") or {}
    finish_reason = choice.get("finish_reason")
    if finish_reason == "stop" and message.get("tool_calls"):
        finish_reason = "tool_calls"
    return {
        "id": response["id"],
        "type": "message",
        "role": "assistant",
        "model": response["model"],
        "content": content,
        "stop_reason": {
            "tool_calls": "tool_use",
            "length": "max_tokens",
        }.get(finish_reason, "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


# ── Endpoint/URL helpers ──────────────────────────────────────────────────────


def detect_api_type(endpoint: str) -> str:
    """Auto-detect whether an endpoint is OpenAI or Anthropic based on URL."""
    url = endpoint.lower()
    if "anthropic.com" in url or "/v1/messages" in url:
        return "anthropic"
    return "openai"


def normalize_endpoint(endpoint: str, api_type: str = "openai") -> str:
    """Ensure the endpoint URL has the right path suffix.

    OpenAI:    .../v1/chat/completions
    Anthropic: .../v1/messages
    """
    endpoint = endpoint.rstrip("/")
    if api_type == "anthropic":
        if not endpoint.endswith("/v1/messages"):
            if endpoint.endswith("/v1"):
                endpoint += "/messages"
            elif "/v1/messages" not in endpoint:
                endpoint += "/v1/messages"
    else:
        if not endpoint.endswith("/chat/completions"):
            if endpoint.endswith("/v1"):
                endpoint += "/chat/completions"
            elif "/chat/completions" not in endpoint:
                endpoint += "/v1/chat/completions"
    return endpoint
