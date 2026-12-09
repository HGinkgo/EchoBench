"""Anthropic->OpenAI translation used by the recording proxy + trace converter."""

from __future__ import annotations

import json


class TestTranslators:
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
