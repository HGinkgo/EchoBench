"""Integration coverage for live streaming through the recording proxy."""

from __future__ import annotations

import json
import socket
import threading
import time

import pytest


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("stream_params", [{}, {"stream": False}])
async def test_proxy_returns_json_for_nonstreaming_requests(tmp_path, path, stream_params):
    import httpx

    from echobench.player import extract_response_text
    from echobench.recorder import RecordingProxy, create_app

    completion = {
        "id": "chat_1", "object": "chat.completion", "model": "m",
        "choices": [{
            "index": 0, "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
    }

    async def upstream(request):
        assert not json.loads(request.content).get("stream", False)
        return httpx.Response(200, json=completion)

    recording_path = tmp_path / "session.jsonl"
    proxy = RecordingProxy("http://upstream", str(recording_path))
    proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(proxy)), base_url="http://proxy"
        ) as client:
            response = await client.post(path, json={
                "model": "m", "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 10, **stream_params,
            })
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/json"
        if path == "/v1/messages":
            assert response.json()["content"] == [{"type": "text", "text": "hello"}]
            assert response.json()["usage"] == {"input_tokens": 10, "output_tokens": 1}
        else:
            assert response.json() == completion
        entry = json.loads(recording_path.read_text(encoding="utf-8"))
        assert extract_response_text(entry) == "hello"
        assert entry["input_tokens"] == 10
        assert entry["output_tokens"] == 1
        assert entry["ttft_ms"] is None
        assert entry["error"] is None
    finally:
        await proxy.close()


async def test_proxy_records_invalid_json_response_as_failure(tmp_path):
    import httpx

    from echobench.recorder import RecordingProxy, create_app

    recording_path = tmp_path / "session.jsonl"
    proxy = RecordingProxy("http://upstream", str(recording_path))
    proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, text="incomplete JSON")
    ))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(proxy)), base_url="http://proxy"
        ) as client:
            response = await client.post("/v1/chat/completions", json={"messages": []})
        assert response.status_code == 502
        entry = json.loads(recording_path.read_text(encoding="utf-8"))
        assert entry["status_code"] == 502
        assert entry["error"]
        assert proxy.get_summary()["entries"] == 1
    finally:
        await proxy.close()


@pytest.mark.parametrize("path, end_marker", [
    ("/v1/chat/completions", "data: [DONE]"),
    ("/v1/messages", 'data: {"type": "message_stop"}'),
])
def test_proxy_forwards_sse_before_upstream_finishes(tmp_path, path, end_marker):
    import httpx
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse

    from echobench.recorder import RecordingProxy, create_app

    upstream_app = FastAPI()

    @upstream_app.post("/v1/chat/completions")
    async def completions():
        async def chunks():
            yield "data: " + json.dumps({
                "choices": [{"delta": {"role": "assistant"}}]
            }) + "\n\n"
            import asyncio
            await asyncio.sleep(0.3)
            yield "data: " + json.dumps({
                "choices": [{"delta": {"content": "hello"}}]
            }) + "\n\n"
            yield "data: " + json.dumps({
                "choices": [{"delta": {}, "finish_reason": "stop"}]
            }) + "\n\n"
            yield "data: " + json.dumps({
                "choices": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            }) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(chunks(), media_type="text/event-stream")

    def free_port():
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            return listener.getsockname()[1]

    def start_server(app, port):
        server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=port, log_level="error"
        ))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    return server, thread
            except OSError:
                time.sleep(0.01)
        raise RuntimeError(f"local test server did not start on port {port}")

    upstream_port = free_port()
    upstream_server, upstream_thread = start_server(upstream_app, upstream_port)
    recording_path = tmp_path / "session.jsonl"
    proxy = RecordingProxy(
        f"http://127.0.0.1:{upstream_port}", str(recording_path)
    )
    proxy_app = create_app(proxy)
    proxy_app.router.add_event_handler("shutdown", proxy.close)
    proxy_port = free_port()
    proxy_server, proxy_thread = start_server(proxy_app, proxy_port)

    first_event_at = None
    started = time.perf_counter()
    try:
        with httpx.stream(
            "POST",
            f"http://127.0.0.1:{proxy_port}{path}",
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            timeout=5,
            trust_env=False,
        ) as response:
            assert response.status_code == 200
            received = []
            for line in response.iter_lines():
                if line.startswith("data:"):
                    if first_event_at is None:
                        first_event_at = time.perf_counter() - started
                    received.append(line)
        elapsed = time.perf_counter() - started
        assert first_event_at is not None and first_event_at < 0.25
        assert elapsed >= 0.28
        assert received[-1] == end_marker
        entry = json.loads(recording_path.read_text(encoding="utf-8").strip())
        assert len(entry["response_chunks"]) == 4
        assert entry["ttft_ms"] >= 250
        assert entry["e2e_ms"] >= 280
    finally:
        proxy_server.should_exit = True
        upstream_server.should_exit = True
        proxy_thread.join(timeout=5)
        upstream_thread.join(timeout=5)


def _entries():
    return [
        {"index": 0, "status_code": 200, "error": None,
         "input_tokens": 100, "output_tokens": 30,
         "ttft_ms": 500.0, "e2e_ms": 1500.0, "recorded_at": 1000.0},
        {"index": 1, "status_code": 200, "error": None,
         "input_tokens": 200, "output_tokens": 40,
         "ttft_ms": 700.0, "e2e_ms": 2000.0, "recorded_at": 1002.5},
        {"index": 2, "status_code": 400, "error": "bad request",
         "input_tokens": None, "output_tokens": None,
         "ttft_ms": None, "e2e_ms": 10.0, "recorded_at": 1004.0},
    ]

def test_print_record_summary_writes_json(tmp_path, capsys):
    from echobench.recording_report import print_record_summary

    rec = tmp_path / "rec.jsonl"
    rec.write_text("\n".join(json.dumps(e) for e in _entries()), encoding="utf-8")
    s = print_record_summary(str(rec))
    assert s is not None and s["success_count"] == 2
    out = capsys.readouterr().out
    assert "Record Complete" in out
    summary_file = tmp_path / "rec.jsonl.summary.json"
    assert summary_file.exists()
    assert json.loads(summary_file.read_text())["total_input_tokens"] == 300

def test_recorded_entry_has_recorded_at():
    from echobench.recorder import RecordedEntry

    e = RecordedEntry(index=0, request_body={}, recorded_at=123.5)
    assert e.to_dict()["recorded_at"] == 123.5
    assert "recorded_at" in RecordedEntry(index=1, request_body={}).to_dict()

def test_summarize_recording_counts_and_tokens():
    from echobench.recording_report import summarize_recording

    summary = summarize_recording(_entries())
    assert summary["total_requests"] == 3
    assert summary["success_count"] == 2
    assert summary["error_count"] == 1
    assert summary["total_input_tokens"] == 300
    assert summary["total_output_tokens"] == 70
    assert summary["ttft_p50_ms"] == 600.0
    assert summary["span_s"] == 4.0


def test_summarize_recording_empty():
    from echobench.recording_report import summarize_recording

    summary = summarize_recording([])
    assert summary["total_requests"] == 0
    assert summary["ttft_p50_ms"] is None
    assert "span_s" not in summary
