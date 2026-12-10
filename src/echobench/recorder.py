"""Recording proxy: captures real agent sessions as JSONL for replay.

A FastAPI app that sits between the agent (Claude Code, OpenClaw, etc.) and
the upstream LLM endpoint. Every HTTP round-trip (request body, streaming
response chunks, timing, token usage) is recorded to a JSONL file so the
session can be replayed later with ``echobench --mode replay``.

The proxy is OpenAI-compatible (``/v1/chat/completions``) and also accepts
Anthropic-format requests (``/v1/messages``), translating them on the fly
via :mod:`echobench.translators` and :mod:`echobench.streaming_translators`.

Usage::

    # Start the recording proxy (upstream = the real LLM endpoint)
    echobench --mode record --upstream-endpoint http://localhost:8000 \\
        --proxy-port 9090 --recording session.jsonl

    # Point the agent at the proxy
    export ANTHROPIC_BASE_URL=http://localhost:9090
    export OPENAI_BASE_URL=http://localhost:9090/v1
    claude --print "Fix the bug in main.py"

Inspired by agentic-swarm-bench's ``proxy/server.py`` + ``scenarios/recorder.py``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("echobench")


@dataclass
class RecordedEntry:
    """One recorded HTTP round-trip (request → streaming response)."""

    index: int
    request_body: Dict[str, Any]
    response_chunks: List[Dict[str, Any]] = field(default_factory=list)
    ttft_ms: Optional[float] = None
    e2e_ms: float = 0.0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    status_code: int = 200
    error: Optional[str] = None
    # Wall-clock arrival time (epoch seconds) at the proxy — enables replay
    # on the original timeline (--replay-schedule recorded).
    recorded_at: Optional[float] = None

    def to_dict(self) -> Dict:
        return {
            "index": self.index,
            "request_body": self.request_body,
            "response_chunks": self.response_chunks,
            "ttft_ms": self.ttft_ms,
            "e2e_ms": round(self.e2e_ms, 3),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "status_code": self.status_code,
            "error": self.error,
            "recorded_at": self.recorded_at,
        }


class RecordingProxy:
    """In-process recording proxy logic (transport-agnostic).

    Wraps an ``httpx.AsyncClient`` that forwards to the upstream endpoint.
    Each call to :meth:`forward_streaming` returns the full response while
    also appending a ``RecordedEntry`` to the JSONL file.
    """

    def __init__(self, upstream_endpoint: str, recording_path: str, upstream_api: str = "openai", api_key: str = ""):
        self.upstream = upstream_endpoint
        self.recording_path = recording_path
        self.upstream_api = upstream_api
        self.api_key = api_key
        self._client = None
        self._index = 0
        self._lock = asyncio.Lock()
        self._entry_count = 0
        self._error_count = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._ttft_total_ms = 0.0
        self._ttft_count = 0
        # Open the recording file in append mode (sessions can be resumed),
        # but tell the user when they're appending so sessions don't silently mix.
        import os

        out_dir = os.path.dirname(recording_path)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        prior_entries = 0
        if os.path.exists(recording_path) and os.path.getsize(recording_path) > 0:
            try:
                with open(recording_path, encoding="utf-8-sig") as f:
                    prior_entries = sum(1 for line in f if line.strip())
            except OSError:
                prior_entries = 0
        if prior_entries:
            print(
                f"[EchoBench] Appending to existing recording {recording_path!r} "
                f"({prior_entries} prior entries will be kept). "
                "Delete the file first to start a fresh recording.",
                flush=True,
            )
        self._file = open(recording_path, "a", encoding="utf-8")

    async def _get_client(self):
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(timeout=600.0, trust_env=False)
        return self._client

    async def open_stream(self, request_body: Dict[str, Any], path: str = "/v1/chat/completions") -> tuple:
        """Open the upstream stream and return before consuming its body."""
        async with self._lock:
            entry = RecordedEntry(index=self._index, request_body=request_body, recorded_at=time.time())
            self._index += 1

        client = await self._get_client()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        # Avoid double path: the upstream may already carry the full
        # /v1/chat/completions suffix (e.g. from run_proxy's normalize_endpoint).
        if self.upstream.rstrip("/").endswith(path):
            url = self.upstream.rstrip("/")
        else:
            url = self.upstream.rstrip("/") + path
        started = time.perf_counter()
        try:
            request = client.build_request("POST", url, json=request_body, headers=headers)
            response = await client.send(request, stream=True)
        except Exception as error:
            entry.error = str(error)
            entry.status_code = 502
            entry.e2e_ms = (time.perf_counter() - started) * 1000
            self._record_entry(entry)
            return entry.status_code, None, entry, started

        entry.status_code = response.status_code
        if response.status_code >= 400:
            body = await response.aread()
            entry.error = body.decode("utf-8", "replace")
            entry.e2e_ms = (time.perf_counter() - started) * 1000
            self._record_entry(entry)
            await response.aclose()
            return response.status_code, None, entry, started

        return response.status_code, response, entry, started

    async def read_completion(self, response, entry: RecordedEntry, started: float):
        """Read a JSON completion and store it in the replayable chunk format."""
        try:
            await response.aread()
            completion = response.json()
            choices = []
            for choice in completion.get("choices", []):
                recorded_choice = dict(choice)
                recorded_choice["delta"] = recorded_choice.pop("message", {})
                choices.append(recorded_choice)
            entry.response_chunks.append({**completion, "choices": choices})
            usage = completion.get("usage") or {}
            entry.input_tokens = usage.get("prompt_tokens")
            entry.output_tokens = usage.get("completion_tokens")
            return completion
        except Exception as error:
            entry.error = str(error)
            entry.status_code = 502
            return {"error": entry.error}
        finally:
            entry.e2e_ms = (time.perf_counter() - started) * 1000
            try:
                await response.aclose()
            finally:
                self._record_entry(entry)

    async def iter_stream_data(self, response, entry: RecordedEntry, started: float):
        """Yield upstream SSE data as it arrives while recording parsed chunks."""
        done_received = False
        try:
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].lstrip()
                if data_str.strip() == "[DONE]":
                    done_received = True
                    yield "[DONE]"
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                entry.response_chunks.append(chunk)
                choices = chunk.get("choices", [])
                if entry.ttft_ms is None and choices:
                    delta = choices[0].get("delta", {})
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                        entry.ttft_ms = (time.perf_counter() - started) * 1000
                if chunk.get("usage"):
                    usage = chunk["usage"]
                    entry.input_tokens = usage.get("prompt_tokens")
                    entry.output_tokens = usage.get("completion_tokens")
                yield data_str

            if not done_received:
                yield "[DONE]"
        except Exception as error:
            entry.error = str(error)
            if not entry.response_chunks:
                entry.status_code = 502
        finally:
            entry.e2e_ms = (time.perf_counter() - started) * 1000
            try:
                await response.aclose()
            finally:
                self._record_entry(entry)

    async def forward_streaming(self, request_body: Dict[str, Any], path: str = "/v1/chat/completions") -> tuple:
        """Compatibility helper that consumes and returns the full stream."""
        status, response, entry, started = await self.open_stream(request_body, path)
        if response is None:
            return status, list(entry.response_chunks), entry
        chunks = []
        async for data in self.iter_stream_data(response, entry, started):
            if data == "[DONE]":
                continue
            try:
                chunks.append(json.loads(data))
            except json.JSONDecodeError:
                continue
        return status, chunks, entry

    def _record_entry(self, entry: RecordedEntry):
        """Append the entry and update summary counters without retaining chunks."""
        self._entry_count += 1
        self._error_count += int(bool(entry.error))
        self._total_input_tokens += entry.input_tokens or 0
        self._total_output_tokens += entry.output_tokens or 0
        if entry.ttft_ms is not None:
            self._ttft_total_ms += entry.ttft_ms
            self._ttft_count += 1
        line = json.dumps(entry.to_dict(), ensure_ascii=False)
        self._file.write(line + "\n")
        self._file.flush()

    def get_summary(self) -> Dict:
        return {
            "entries": self._entry_count,
            "success": self._entry_count - self._error_count,
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
            "errors": self._error_count,
            "ttft_avg_ms": (self._ttft_total_ms / self._ttft_count if self._ttft_count else 0),
        }

    async def close(self):
        if self._client:
            await self._client.aclose()
        self._file.close()


def summarize_recording(entries: List[Dict]) -> Dict:
    """Compatibility wrapper for recording summary statistics."""
    from echobench.recording_report import summarize_recording as _summarize_recording

    return _summarize_recording(entries)


def print_record_summary(recording_path: str) -> Optional[Dict]:
    """Compatibility wrapper for the final recording summary."""
    from echobench.recording_report import print_record_summary as _print_record_summary

    return _print_record_summary(recording_path)


def create_app(proxy: RecordingProxy):
    """Create the optional FastAPI app while keeping the historical import path."""
    from echobench.recording_app import create_app as _create_app

    return _create_app(proxy)


async def run_proxy(
    upstream_endpoint: str, recording_path: str, proxy_port: int = 9090, upstream_api: str = "openai", api_key: str = ""
):
    """Start the recording proxy server (blocking)."""
    import uvicorn

    from echobench.translators import detect_api_type, normalize_endpoint

    if upstream_api == "auto":
        upstream_api = detect_api_type(upstream_endpoint)
    # Normalize the upstream endpoint so the proxy forwards to the right path.
    upstream = normalize_endpoint(upstream_endpoint, "openai")
    proxy = RecordingProxy(
        upstream_endpoint=upstream,
        recording_path=recording_path,
        upstream_api=upstream_api,
        api_key=api_key,
    )
    app = create_app(proxy)
    config = uvicorn.Config(app, host="0.0.0.0", port=proxy_port, log_level="info")
    server = uvicorn.Server(config)

    print(f"\n{'=' * 70}")
    print("EchoBench Recording Proxy")
    print(f"  Listening on:   http://0.0.0.0:{proxy_port}")
    print(f"  Upstream:       {upstream_endpoint} ({upstream_api})")
    print(f"  Recording to:   {recording_path}")
    print("  Endpoints:")
    print("    POST /v1/chat/completions  (OpenAI-compatible)")
    print("    POST /v1/messages           (Anthropic-compatible)")
    print("    GET  /benchmark/summary")
    print(f"{'=' * 70}\n")

    try:
        await server.serve()
    finally:
        await proxy.close()
        print_record_summary(recording_path)
