"""Anthropic->OpenAI translation used by the recording proxy + trace converter."""

from __future__ import annotations

import json


class TestTranslators:
    def test_nonstreaming_response_preserves_reasoning_and_tools(self):
        from echobench.translators import openai_response_to_anthropic

        message = openai_response_to_anthropic({
            "id": "chat_1", "model": "m",
            "choices": [{"message": {
                "role": "assistant", "reasoning_content": "inspect first",
                "content": "Reading the file.",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {
                    "name": "read_file", "arguments": '{"path":"main.py"}',
                }}],
            }, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })
        assert message["content"] == [
            {"type": "thinking", "thinking": "inspect first"},
            {"type": "text", "text": "Reading the file."},
            {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "main.py"}},
        ]
        assert message["stop_reason"] == "tool_use"
        assert message["usage"] == {"input_tokens": 10, "output_tokens": 5}

    def test_anthropic_any_tool_choice_requires_a_tool(self):
        from echobench.translators import anthropic_request_to_openai

        converted = anthropic_request_to_openai({
            "messages": [], "tool_choice": {"type": "any"},
        })
        assert converted["tool_choice"] == "required"

    def test_anthropic_text_to_openai(self):
        from echobench.translators import anthropic_to_openai_message
        msg = {"role": "user", "content": [{"type": "text", "text": "hello"}]}
        oai = anthropic_to_openai_message(msg)
        assert oai["role"] == "user"
        assert oai["content"] == "hello"

    def test_anthropic_string_to_openai(self):
        from echobench.translators import anthropic_to_openai_message
        msg = {"role": "user", "content": "hello world"}
        oai = anthropic_to_openai_message(msg)
        assert oai["content"] == "hello world"

    def test_anthropic_tool_use_to_openai(self):
        from echobench.translators import anthropic_to_openai_message
        msg = {"role": "assistant", "content": [
            {"type": "text", "text": "Let me read that file."},
            {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "main.py"}},
        ]}
        oai = anthropic_to_openai_message(msg)
        assert oai["role"] == "assistant"
        assert "tool_calls" in oai
        assert oai["tool_calls"][0]["function"]["name"] == "read_file"
        assert json.loads(oai["tool_calls"][0]["function"]["arguments"]) == {"path": "main.py"}

    def test_anthropic_tool_result_to_openai(self):
        from echobench.translators import anthropic_to_openai_message
        msg = {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_1", "content": "file contents here"},
        ]}
        oai = anthropic_to_openai_message(msg)
        assert oai["role"] == "tool"
        assert oai["tool_call_id"] == "call_1"
        assert oai["content"] == "file contents here"

    def test_detect_api_type(self):
        from echobench.translators import detect_api_type
        assert detect_api_type("https://api.anthropic.com/v1/messages") == "anthropic"
        assert detect_api_type("http://localhost:8000/v1/chat/completions") == "openai"
        assert detect_api_type("https://api.openai.com/v1") == "openai"

    def test_normalize_endpoint_openai(self):
        from echobench.translators import normalize_endpoint
        assert normalize_endpoint("http://localhost:8000", "openai") == "http://localhost:8000/v1/chat/completions"
        assert normalize_endpoint("http://localhost:8000/v1", "openai") == "http://localhost:8000/v1/chat/completions"
        assert normalize_endpoint("http://localhost:8000/v1/chat/completions", "openai") == "http://localhost:8000/v1/chat/completions"

    def test_normalize_endpoint_anthropic(self):
        from echobench.translators import normalize_endpoint
        assert normalize_endpoint("https://api.anthropic.com", "anthropic") == "https://api.anthropic.com/v1/messages"
        assert normalize_endpoint("https://api.anthropic.com/v1/messages", "anthropic") == "https://api.anthropic.com/v1/messages"

    def test_tool_schema_translation(self):
        from echobench.translators import anthropic_tools_to_openai
        anthropic_tools = [{"name": "read_file", "description": "Read a file",
                             "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]
        oai_tools = anthropic_tools_to_openai(anthropic_tools)
        assert oai_tools[0]["type"] == "function"
        assert oai_tools[0]["function"]["name"] == "read_file"

    def test_streaming_accumulator(self):
        from echobench.translators import StreamingToolCallAccumulator
        acc = StreamingToolCallAccumulator()
        acc.feed([{"index": 0, "id": "call_1", "function": {"name": "read_file"}}])
        acc.feed([{"index": 0, "function": {"arguments": '{"path":'}}])
        acc.feed([{"index": 0, "function": {"arguments": '"main.py"}'}}])
        tc = acc.tool_calls
        assert len(tc) == 1
        assert tc[0]["id"] == "call_1"
        assert tc[0]["name"] == "read_file"
        assert json.loads(tc[0]["arguments"]) == {"path": "main.py"}

    def test_anthropic_messages_to_openai_list(self):
        from echobench.translators import anthropic_messages_to_openai
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "hi"},
                {"type": "tool_use", "id": "c1", "name": "ls", "input": {}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "file1.py\nfile2.py"},
            ]},
        ]
        oai = anthropic_messages_to_openai(messages)
        assert len(oai) == 3
        assert oai[0]["role"] == "user"
        assert oai[1]["role"] == "assistant"
        assert "tool_calls" in oai[1]
        assert oai[2]["role"] == "tool"
        assert oai[2]["tool_call_id"] == "c1"

    def test_anthropic_request_preserves_system_images_and_multiple_tool_results(self):
        from echobench.translators import anthropic_request_to_openai

        request = anthropic_request_to_openai({
            "system": [{"type": "text", "text": "Follow these rules."}],
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "Describe this."},
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png", "data": "abc"
                    }},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "call_a", "content": "one"},
                    {"type": "tool_result", "tool_use_id": "call_b", "content": "two"},
                ]},
            ],
            "max_tokens": 50,
            "temperature": 0.2,
            "stop_sequences": ["done"],
            "tool_choice": {"type": "tool", "name": "read"},
            "tools": [{"name": "read", "input_schema": {"type": "object"}}],
        })

        assert request["messages"][0] == {
            "role": "system", "content": "Follow these rules."
        }
        user_content = request["messages"][1]["content"]
        assert user_content[0] == {"type": "text", "text": "Describe this."}
        assert user_content[1]["image_url"]["url"] == "data:image/png;base64,abc"
        assert [message["tool_call_id"] for message in request["messages"][2:]] == [
            "call_a", "call_b"
        ]
        assert request["max_tokens"] == 50
        assert request["temperature"] == 0.2
        assert request["stop"] == ["done"]
        assert request["tools"][0]["function"]["name"] == "read"
        assert request["tool_choice"] == {
            "type": "function", "function": {"name": "read"}
        }

    def test_tool_result_keeps_multimodal_content(self):
        from echobench.translators import anthropic_to_openai_message
        message = anthropic_to_openai_message({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "call_1",
                "content": [
                    {"type": "text", "text": "screenshot"},
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/jpeg", "data": "xyz"
                    }},
                ],
            }],
        })
        assert message["role"] == "tool"
        assert message["content"][0] == {"type": "text", "text": "screenshot"}
        assert message["content"][1]["image_url"]["url"] == "data:image/jpeg;base64,xyz"

    def test_anthropic_thinking_block_is_preserved(self):
        from echobench.translators import anthropic_to_openai_message
        message = anthropic_to_openai_message({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "reasoning"},
                {"type": "text", "text": "answer"},
            ],
        })
        assert message["reasoning_content"] == "reasoning"
        assert message["content"] == "answer"

    def test_anthropic_stream_events_close_blocks_before_message_delta(self):
        from echobench.translators import (
            StreamingToolCallAccumulator,
            openai_chunk_to_anthropic_events,
        )

        accumulator = StreamingToolCallAccumulator()
        events, started = openai_chunk_to_anthropic_events(
            {"choices": [{"delta": {"content": "answer"}}]},
            "msg_1", "model", accumulator, False,
        )
        assert started
        assert [event["event"] for event in events] == [
            "message_start", "content_block_start", "content_block_delta"
        ]
        events, _ = openai_chunk_to_anthropic_events(
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            "msg_1", "model", accumulator, started,
        )
        assert [event["event"] for event in events] == [
            "content_block_stop", "message_delta"
        ]

    def test_streamed_tool_name_fragments_are_accumulated(self):
        from echobench.translators import (
            StreamingToolCallAccumulator,
            openai_chunk_to_anthropic_events,
        )

        accumulator = StreamingToolCallAccumulator()
        _, started = openai_chunk_to_anthropic_events(
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "id": "call_1", "function": {"name": "read"}
            }]}}]},
            "msg_1", "model", accumulator, False,
        )
        events, _ = openai_chunk_to_anthropic_events(
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "function": {"name": "_file", "arguments": "{}"}
            }]}}]},
            "msg_1", "model", accumulator, started,
        )
        block_start = next(event for event in events if event["event"] == "content_block_start")
        assert block_start["data"]["content_block"]["name"] == "read_file"
        events, _ = openai_chunk_to_anthropic_events(
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            "msg_1", "model", accumulator, started,
        )
        message_delta = next(event for event in events if event["event"] == "message_delta")
        assert message_delta["data"]["delta"]["stop_reason"] == "tool_use"
