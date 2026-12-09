"""Tests for the usability features:

1. record-mode shutdown summary (banner + .summary.json)
2. hitrate 0% cold-cache baseline (--hit-rate 0 / --prefix-len 0)
3. replay-mode engine metrics (summary.prefix_cache + report section)
4. recorded_at timestamps + replay on the original timeline
5. --default-max-tokens fallback with a per-entry warning
"""

from __future__ import annotations

import json
import sys
import time

import pytest

from echobench.cli import parse_args
from echobench.config import BenchmarkConfig
from echobench.hitrate import build_hitrate_requests, target_hit_rate
from echobench.player import ReplayPlayer, extract_request, summarize_replay
from echobench.recorder import (
    RecordedEntry,
    print_record_summary,
    summarize_recording,
)
from echobench.report import generate_report


def _argv(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["echobench", *flags])
    return parse_args()


# ── 1. Record summary ────────────────────────────────────────────────────────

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


def test_summarize_recording_counts_and_tokens():
    s = summarize_recording(_entries())
    assert s["mode"] == "record"
    assert s["total_requests"] == 3
    assert s["success_count"] == 2
    assert s["error_count"] == 1
    assert s["total_input_tokens"] == 300
    assert s["total_output_tokens"] == 70
    assert s["ttft_p50_ms"] == 600.0
    assert s["span_s"] == 4.0


def test_summarize_recording_empty():
    s = summarize_recording([])
    assert s["total_requests"] == 0
    assert s["ttft_p50_ms"] is None
    assert "span_s" not in s


def test_print_record_summary_writes_json(tmp_path, capsys):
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
    e = RecordedEntry(index=0, request_body={}, recorded_at=123.5)
    assert e.to_dict()["recorded_at"] == 123.5
    assert "recorded_at" in RecordedEntry(index=1, request_body={}).to_dict()


# ── 2. Hitrate 0% ────────────────────────────────────────────────────────────

def test_hit_rate_zero_is_valid():
    cfg = BenchmarkConfig(mode="hitrate", hit_rate=0.0, input_len=1920,
                          num_requests=10, endpoint="http://x/v1", model="m")
    problems = [p for p in cfg.validate() if "hit_rate" in p or "prefix" in p]
    assert problems == []


def test_prefix_len_zero_explicit_is_valid():
    cfg = BenchmarkConfig(mode="hitrate", prefix_len=0, input_len=1920,
                          num_requests=10, endpoint="http://x/v1", model="m")
    problems = [p for p in cfg.validate() if "prefix" in p]
    assert problems == []


def test_neither_prefix_nor_rate_is_invalid():
    cfg = BenchmarkConfig(mode="hitrate", input_len=1920, num_requests=10,
                          endpoint="http://x/v1", model="m")
    assert any("specify either" in p for p in cfg.validate())


def test_hit_rate_one_still_rejected():
    cfg = BenchmarkConfig(mode="hitrate", hit_rate=1.0, input_len=1920,
                          num_requests=10, endpoint="http://x/v1", model="m")
    assert any("[0, 1)" in p for p in cfg.validate())


def test_cli_prefix_len_zero_and_hit_rate_mutually_exclusive(monkeypatch):
    with pytest.raises(SystemExit):
        _argv(monkeypatch, "--mode", "hitrate", "--prefix-len", "0",
              "--hit-rate", "0.5", "--endpoint", "http://x/v1", "--model", "m")


def test_cli_hit_rate_zero_parses(monkeypatch):
    cfg = _argv(monkeypatch, "--mode", "hitrate", "--hit-rate", "0",
                "--endpoint", "http://x/v1", "--model", "m")
    assert cfg.hit_rate == 0.0
    assert cfg.prefix_len is None


def test_build_zero_prefix_requests():
    class TM:
        def generate_random_content(self, n):
            return "" if n <= 0 else "x" * n

    reqs = build_hitrate_requests(
        num_requests=4, input_len=100, prefix_len=0,
        prefix_num=1, tokenizer_manager=TM(), seed=1,
    )
    assert len(reqs) == 4
    assert all(r.prefill_prompt == "" for r in reqs)
    assert all(r.prefix_len == 0 for r in reqs)
    assert target_hit_rate(0, 100) == 0.0


# ── 3. Replay engine metrics in report ───────────────────────────────────────

def test_replay_report_renders_summary_and_prefix_cache():
    result = {
        "config": {"mode": "replay", "backend": "sglang", "model": "m",
                   "endpoint": "http://x/v1"},
        "summary": {
            "mode": "replay", "total_requests": 50, "success_count": 49,
            "error_count": 1, "total_input_tokens": 4074,
            "total_output_tokens": 1568, "ttft_p50_ms": 927.8,
            "prefix_cache": {
                "prefix_cache_hit_tokens_delta": 288000.0,
                "prefix_cache_query_tokens_delta": 579620.0,
                "prefix_cache_token_hit_rate": 288000 / 579620,
            },
        },
        "results": [],
    }
    md = generate_report(result)
    assert "Total Input Tokens | 4,074" in md
    assert "Engine Prefix Cache (measured)" in md
    assert "49.69%" in md


def test_record_report_renders():
    result = {
        "config": {"mode": "record", "model": "m", "endpoint": "http://x/v1"},
        "summary": summarize_recording(_entries()),
        "results": [],
    }
    md = generate_report(result)
    assert "Success | 2" in md
    assert "Recorded Span | 4.000 s" in md


# ── 4. Recorded timeline replay ──────────────────────────────────────────────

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
    assert results[0].rate_skew_ms is None  # asap path, no timeline skew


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


# ── 5. Default max tokens fallback ───────────────────────────────────────────

def test_cli_default_max_tokens(monkeypatch):
    cfg = _argv(monkeypatch, "--mode", "replay", "--recording", "r.jsonl",
                "--default-max-tokens", "77",
                "--endpoint", "http://x/v1", "--model", "m")
    assert cfg.default_max_tokens == 77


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
