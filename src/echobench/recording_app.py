"""FastAPI routes for the optional EchoBench recording proxy."""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

if TYPE_CHECKING:
    from echobench.recorder import RecordingProxy


def create_app(proxy: "RecordingProxy"):
    """Create the FastAPI app for the recording proxy.

    Returns a FastAPI app instance. FastAPI is imported lazily so the
    ``[record]`` extra is only needed when this function is called.
    """
    app = FastAPI(title="EchoBench Recording Proxy")

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        status, response, entry, started = await proxy.open_stream(body, path="/v1/chat/completions")
        if response is None:
            return JSONResponse(
                {"error": entry.error, "detail": entry.error},
                status_code=status,
            )
        if not body.get("stream", False):
            completion = await proxy.read_completion(response, entry, started)
            return JSONResponse(completion, status_code=entry.status_code)

        async def gen():
            async for data in proxy.iter_stream_data(response, entry, started):
                yield f"data: {data}\n\n"

        return StreamingResponse(gen(), status_code=status, media_type="text/event-stream")

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        """Accept Anthropic-format requests, translate to OpenAI, forward."""
        from echobench.streaming_translators import (
            StreamingToolCallAccumulator,
            openai_chunk_to_anthropic_events,
        )
        from echobench.translators import (
            anthropic_request_to_openai,
            openai_response_to_anthropic,
        )

        body = await request.json()
        openai_body = anthropic_request_to_openai(body)
        openai_body.update(
            {
                "model": body.get("model", ""),
                "max_tokens": body.get("max_tokens", 1024),
                "stream": body.get("stream", False),
            }
        )
        if openai_body["stream"]:
            openai_body["stream_options"] = {"include_usage": True}

        status, response, entry, started_at = await proxy.open_stream(openai_body, path="/v1/chat/completions")
        if response is None:
            return JSONResponse(
                {"error": entry.error},
                status_code=status,
            )
        if not openai_body["stream"]:
            completion = await proxy.read_completion(response, entry, started_at)
            if entry.status_code < 400:
                completion = openai_response_to_anthropic(completion)
            return JSONResponse(completion, status_code=entry.status_code)

        # Translate OpenAI chunks back to Anthropic SSE events.
        msg_id = f"msg_{uuid.uuid4().hex[:12]}"
        model = body.get("model", "")
        accumulator = StreamingToolCallAccumulator()
        started = False

        async def gen():
            nonlocal started
            async for data in proxy.iter_stream_data(response, entry, started_at):
                if data == "[DONE]":
                    continue
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                events, started = openai_chunk_to_anthropic_events(chunk, msg_id, model, accumulator, started)
                for evt in events:
                    yield f"event: {evt['event']}\ndata: {json.dumps(evt['data'])}\n\n"
            if not started:
                start_event = {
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
                }
                yield f"event: message_start\ndata: {json.dumps(start_event)}\n\n"
            for index in accumulator.open_block_indexes:
                stop = {"type": "content_block_stop", "index": index}
                yield f"event: content_block_stop\ndata: {json.dumps(stop)}\n\n"
            if not accumulator.finished:
                delta = {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                }
                yield f"event: message_delta\ndata: {json.dumps(delta)}\n\n"
            yield 'event: message_stop\ndata: {"type": "message_stop"}\n\n'

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/benchmark/summary")
    async def summary():
        return proxy.get_summary()

    @app.get("/v1/models")
    async def list_models():
        """Minimal stub so agents that probe /v1/models don't fail."""
        return {"object": "list", "data": [{"id": "recorded", "object": "model"}]}

    return app
