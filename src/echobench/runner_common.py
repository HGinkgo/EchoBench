"""Shared helpers for the benchmark runners (scenario + hit-rate).

These module-level utilities were previously defined in ``runner.py``. They are
extracted here so both ``runner.py`` (scenario orchestration) and
``hitrate_runner.py`` (the hit-rate mixin) can reuse them without a circular
import. ``runner.py`` re-exports them to keep the historical
``from echobench.runner import classify_error`` import path working.

EvalScope stays a *lazy* import inside ``_build_evalscope_client`` so importing
this module never pulls the heavy benchmark stack into the record/replay path.
"""

from __future__ import annotations

import asyncio
import logging
import re

logger = logging.getLogger("echobench")


def classify_error(bd) -> str:
    """Classify a BenchmarkData error into a standard error type."""
    if bd is None:
        return "network"
    if not bd.success:
        if bd.status_code:
            if 400 <= bd.status_code < 500:
                return "http_4xx"
            if 500 <= bd.status_code < 600:
                return "http_5xx"
        err_str = str(bd.error or "")
        if "timeout" in err_str.lower() or "TimeoutError" in err_str:
            return "timeout"
        return "network"
    return ""


def _is_transient_error(e: BaseException) -> bool:
    """True for errors that may go away on their own (server still loading,
    connection reset, timeout) as opposed to a hard rejection."""
    if isinstance(e, (asyncio.TimeoutError, OSError, ConnectionError)):
        # ConnectionResetError and aiohttp's ClientOSError/ClientConnectorError
        # are OSError subclasses — exactly the "server isn't ready" family.
        return True
    return type(e).__name__ in {
        "ClientConnectionError", "ClientOSError", "ClientConnectorError",
        "ServerDisconnectedError", "ClientPayloadError", "ServerTimeoutError",
    }


def _summarize_error(raw, limit: int = 240) -> str:
    """Condense an EvalScope ``BenchmarkData.error`` into one readable line.

    EvalScope stores the *entire* traceback (aiohttp frames and all) in
    ``bd.error``; printing that verbatim buries the actual cause. Keep the
    final ``SomeError: message`` line instead.
    """
    text = str(raw or "").strip()
    if not text:
        return "no error detail"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "no error detail"
    exc_line = ""
    for ln in reversed(lines):
        if re.match(r"^[A-Za-z_][\w.]*(Error|Exception|Timeout|Interrupt)\b", ln):
            exc_line = ln
            break
    summary = exc_line or lines[-1]
    if len(summary) > limit:
        summary = summary[:limit].rstrip() + " …"
    return summary


def _fmt_val(v: float, unit: str = "", precision: int = 2) -> str:
    if v is None:
        return "N/A"
    s = f"{v:.{precision}f}"
    if unit:
        s += f" {unit}"
    return s


def _build_evalscope_client(es_args, concurrency: int, verbose: bool):
    """Lazily import EvalScope perf components and build plugin/client/accumulator.

    EvalScope is a heavy optional dependency; importing it here (rather than at
    module load) keeps the CLI and the record/replay paths free of it. Returns
    ``(api_plugin, http_client, accumulator)``. Shared by the scenario and
    hit-rate paths, which differ only in how they prepare ``es_args`` and which
    concurrency they pass.
    """
    from evalscope.perf.core.http_client import AioHttpClient
    from evalscope.perf.plugin.api.openai_api import OpenaiPlugin
    from evalscope.perf.utils.benchmark_util import MetricsAccumulator

    api_plugin = OpenaiPlugin(es_args)
    http_client = AioHttpClient(es_args, api_plugin)
    # evalscope's logger.py runs logging.basicConfig(force=True) at import,
    # which overrides our earlier quieting — re-apply now that evalscope is
    # imported and its objects constructed, so its ERROR tracebacks don't
    # break the progress bar in non-verbose mode.
    from echobench.logging_setup import quiet_third_party
    quiet_third_party(verbose)
    accumulator = MetricsAccumulator(concurrency=concurrency, rate=-1)
    return api_plugin, http_client, accumulator
