"""Request replay behavior and its recorded-arrival schedule."""

from __future__ import annotations

import sys
import time

import pytest

from echobench.cli import parse_args
from echobench.player import (
    ReplayPlayer,
    build_live_history,
    extract_request,
    summarize_replay,
)


def _argv(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["echobench", *flags])
    return parse_args()


async def test_replay_on_recorded_timeline():
    entries = [
        {"index": 0, "request_body": {"messages": [{"role": "user", "content": "a"}]},
         "recorded_at": 5000.0},
        {"index": 1, "request_body": {"messages": [{"role": "user", "content": "b"}]},
         "recorded_at": 5000.06},
        {"index": 2, "request_body": {"messages": [{"role": "user", "content": "c"}]},
         "recorded_at": 5000.15},
    ]
    player = ReplayPlayer(endpoint="http://x/v1", model="m",
                          history_mode="verbatim", schedule="recorded")
    sent = []

    async def fake_send(req):
        sent.append((req.index, time.monotonic()))
        from echobench.player import ReplayResult
        return ReplayResult(index=req.index, success=True, e2e_ms=1.0)

    player._send_request = fake_send
    t0 = time.monotonic()
    results = await player.replay(entries)
    elapsed = time.monotonic() - t0
    assert [r.index for r in results] == [0, 1, 2]
    assert elapsed >= 0.14  # last arrival offset honored
    assert sent[1][1] - sent[0][1] >= 0.05
    assert sent[2][1] - sent[0][1] >= 0.14
    assert all(r.rate_skew_ms is not None and r.rate_skew_ms < 50 for r in results)
    s = summarize_replay(results)
    assert "rate_skew_avg_ms" in s


async def test_recorded_schedule_falls_back_without_timestamps():
    entries = [{"index": 0,
                "request_body": {"messages": [{"role": "user", "content": "a"}]}}]
    player = ReplayPlayer(endpoint="http://x/v1", model="m",
                          history_mode="verbatim", schedule="recorded")

    async def fake_send(req):
        from echobench.player import ReplayResult
        return ReplayResult(index=req.index, success=True, e2e_ms=1.0)

    player._send_request = fake_send
    results = await player.replay(entries)
    assert len(results) == 1
    assert results[0].rate_skew_ms is None


async def test_recorded_timeline_real_http_low_skew():
    """Regression: the FIRST real httpx request lazy-imports the async HTTP
    stack and the first logging call initializes handlers — both synchronous
    costs used to land inside the measured window and shift every release by
    ~20-100ms. A throwaway warmup request + emitting the start log before
    taking the clock keep scheduling lag low even over a real socket.

    Uses a live uvicorn server (not ASGITransport) so the real httpcore/h11
    path is exercised. Bound is generous to tolerate CI load while still
    catching the regression.
    """
    import socket
    import threading

    import httpx
    import uvicorn

    from echobench import mock_server

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    cfg = uvicorn.Config(mock_server.app, host="127.0.0.1", port=port,
                         log_level="error")
    server = uvicorn.Server(cfg)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health",
                             timeout=1, trust_env=False).status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)
        else:
            pytest.skip("mock server did not start")

        base = 9000.0
        entries = [
            {"index": i,
             "request_body": {"messages": [{"role": "user", "content": "hi"}],
                              "max_tokens": 8},
             "recorded_at": base + i * 0.06}
            for i in range(5)
        ]
        player = ReplayPlayer(endpoint=f"http://127.0.0.1:{port}/v1",
                              model="mock", history_mode="verbatim",
                              schedule="recorded")
        results = await player.replay(entries)
        await player.close()
        assert all(r.success for r in results)
        skews = [r.rate_skew_ms for r in results]
        assert all(s is not None for s in skews)
        assert max(skews) < 150, f"scheduling lag regressed: {skews}"
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_cli_recorded_requires_verbatim(monkeypatch):
    with pytest.raises(SystemExit):
        _argv(monkeypatch, "--mode", "replay", "--recording", "r.jsonl",
              "--replay-schedule", "recorded",
              "--endpoint", "http://x/v1", "--model", "m")


def test_cli_recorded_conflicts_with_rate(monkeypatch):
    with pytest.raises(SystemExit):
        _argv(monkeypatch, "--mode", "replay", "--recording", "r.jsonl",
              "--replay-schedule", "recorded", "--history-mode", "verbatim",
              "--request-rate", "5", "--endpoint", "http://x/v1", "--model", "m")


def test_cli_recorded_verbatim_ok(monkeypatch):
    cfg = _argv(monkeypatch, "--mode", "replay", "--recording", "r.jsonl",
                "--replay-schedule", "recorded", "--history-mode", "verbatim",
                "--endpoint", "http://x/v1", "--model", "m")
    assert cfg.replay_schedule == "recorded"


def test_cli_default_max_tokens(monkeypatch):
    cfg = _argv(monkeypatch, "--mode", "replay", "--recording", "r.jsonl",
                "--default-max-tokens", "77",
                "--endpoint", "http://x/v1", "--model", "m")
    assert cfg.default_max_tokens == 77


def test_live_history_replaces_recorded_assistant_turns_in_order():
    entries = [
        {"index": 0, "request_body": {"messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "first"},
        ]}},
        {"index": 1, "request_body": {"messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "recorded response"},
            {"role": "user", "content": "second"},
        ]}},
        {"index": 2, "request_body": {"messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "recorded response"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "another recorded response"},
            {"role": "user", "content": "third"},
        ]}},
    ]

    requests = build_live_history(entries, ["live one", "live two"])

    assert requests[1].messages == [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "live one"},
        {"role": "user", "content": "second"},
    ]
    assert requests[2].messages == [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "live one"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "live two"},
        {"role": "user", "content": "third"},
    ]


def test_extract_request_preserves_generation_parameters():
    request = extract_request({"index": 2, "request_body": {
        "model": "recorded-model",
        "messages": [{"role": "user", "content": "hi"}],
        "max_completion_tokens": 77,
        "temperature": 0.2,
        "top_p": 0.8,
        "response_format": {"type": "json_object"},
        "stream": True,
    }})
    assert request.max_tokens == 77
    assert request.extra_params == {
        "temperature": 0.2,
        "top_p": 0.8,
        "response_format": {"type": "json_object"},
    }


async def test_replay_ttft_ignores_role_finish_and_usage_chunks(monkeypatch):
    import asyncio

    import httpx

    class Response:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def aiter_lines(self):
            yield 'data: {"choices":[{"delta":{"role":"assistant"}}]}'
            await asyncio.sleep(0.02)
            yield 'data: {"choices":[{"delta":{"content":"hello"}}]}'
            yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}'
            yield 'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":1}}'
            yield "data: [DONE]"

    class Client:
        def __init__(self):
            self.body = None

        def stream(self, method, url, json, headers):
            self.body = json
            return Response()

        async def aclose(self):
            return None

    client = Client()
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client)
    player = ReplayPlayer("http://x/v1", "target-model", default_max_tokens=77)
    request = extract_request({"index": 0, "request_body": {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 12,
        "temperature": 0.3,
    }})

    result = await player._send_request(request)
    await player.close()

    assert result.ttft_ms >= 15
    assert result.itl_values == []
    assert result.input_tokens == 4
    assert client.body["model"] == "target-model"
    assert client.body["max_completion_tokens"] == 12
    assert client.body["temperature"] == 0.3


async def test_missing_max_tokens_warns_and_uses_default(caplog):
    player = ReplayPlayer(endpoint="http://127.0.0.1:1/v1", model="m",
                          history_mode="verbatim", default_max_tokens=77,
                          timeout=2)
    req = extract_request({"index": 3, "request_body": {
        "messages": [{"role": "user", "content": "hi"}]}})
    assert req.max_tokens is None
    with caplog.at_level("WARNING", logger="echobench"):
        result = await player._send_request(req)
    await player.close()
    assert not result.success  # connection refused — expected
    assert any("default max output tokens = 77" in r.getMessage() for r in caplog.records)


async def test_live_history_replay_is_sequential_even_with_higher_concurrency():
    import asyncio

    from echobench.player import ReplayResult

    entries = [
        {"index": 0, "request_body": {"messages": [
            {"role": "user", "content": "first"}
        ]}},
        {"index": 1, "request_body": {"messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "recorded"},
            {"role": "user", "content": "second"},
        ]}},
    ]
    player = ReplayPlayer("http://x/v1", "m", concurrency=4, history_mode="live")
    sent = []
    active = 0
    max_active = 0

    async def fake_send(request):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        sent.append(request.messages)
        await asyncio.sleep(0.01)
        active -= 1
        return ReplayResult(
            index=request.index,
            success=True,
            generated_text=f"live-{request.index}",
        )

    player._send_request = fake_send
    results = await player.replay(entries)

    assert [result.index for result in results] == [0, 1]
    assert max_active == 1
    assert sent[1] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "live-0"},
        {"role": "user", "content": "second"},
    ]
