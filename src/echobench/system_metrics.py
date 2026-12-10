"""System metrics polling — Prometheus endpoint with backend-specific mapping."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Dict, List, Optional

import aiohttp

from echobench.metrics_parser import (
    BACKEND_MAP,
    MINDIE_METRICS,  # noqa: F401 - historical public re-export
    SGLANG_METRICS,  # noqa: F401 - historical public re-export
    VLLM_METRICS,  # noqa: F401 - historical public re-export
    extract_prefix_cache_per_engine,
    match_metrics,
    merge_endpoint_samples,
    normalize_metrics_endpoints,
    parse_metrics_target,  # noqa: F401 - historical public re-export
    parse_prometheus_metrics,
)

logger = logging.getLogger("echobench")

class SystemMetricsPoller:
    """Polls one or more Prometheus endpoints and merges them into one view.

    ``endpoint`` accepts a single URL or any collection of them (see
    :func:`normalize_metrics_endpoints`) — PD-disaggregated services expose
    one /metrics port per prefill/decode instance, and DP replicas likewise.
    """

    def __init__(self, endpoint, interval: int, backend: str):
        self.targets: List[tuple[str, str]] = normalize_metrics_endpoints(endpoint)
        # Back-compat attribute (first URL; empty string when none).
        self.endpoint = self.targets[0][1] if self.targets else ""
        self.interval = interval
        self.backend = backend
        self.metrics_map = BACKEND_MAP.get(backend, VLLM_METRICS)
        self._session: Optional[aiohttp.ClientSession] = None
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._samples: List[Dict] = []

    async def start(self):
        self._running = True
        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        self._task = asyncio.create_task(self._poll_loop())

    async def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self._session and not self._session.closed:
            await self._session.close()

    async def _poll_loop(self):
        while self._running:
            try:
                sample = await self._poll_once()
                if sample:
                    self._samples.append(sample)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("Metrics poll error: %s", e)
            await asyncio.sleep(self.interval)

    async def _fetch_one(self, url: str) -> Optional[Dict]:
        """Fetch + parse one endpoint into an internal-name sample dict."""
        try:
            async with self._session.get(url) as resp:
                if resp.status != 200:
                    logger.warning("Metrics endpoint %s returned status %d", url, resp.status)
                    return None
                text = await resp.text()
        except Exception as e:
            logger.warning("Metrics endpoint %s request failed: %s", url, e)
            return None
        raw = parse_prometheus_metrics(text)
        sample: Dict = {}
        sample.update(match_metrics(raw, self.metrics_map))
        # Per-engine breakdown (vllm token counters labeled with engine="N").
        # Empty for backends without engine labels; totals above still apply.
        if self.backend == "vllm":
            eng, ext_eng = extract_prefix_cache_per_engine(raw)
            if eng:
                sample["prefix_cache_engines"] = eng
            if ext_eng:
                sample["external_prefix_cache_engines"] = ext_eng
        return sample

    async def _poll_once(self) -> Optional[Dict]:
        if not self.targets:
            return None
        if not self._session or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        results = await asyncio.gather(
            *[self._fetch_one(url) for _, url in self.targets]
        )
        labeled = [
            (label, s)
            for (label, _), s in zip(self.targets, results)
            if s is not None
        ]
        if not labeled:
            return None
        merged = merge_endpoint_samples(labeled)
        merged["timestamp"] = time.time()
        if len(self.targets) > 1:
            # Keep per-endpoint counters so start/end deltas only compare
            # endpoints observed in both snapshots.
            merged["_metrics_endpoint_samples"] = {
                label: sample for label, sample in labeled
            }
        if len(self.targets) > 1:
            merged["metrics_endpoints_ok"] = len(labeled)
            merged["metrics_endpoints_failed"] = len(self.targets) - len(labeled)
        return merged

    async def snapshot(self) -> Optional[Dict]:
        """Take a single metrics snapshot (for start/end of benchmark)."""
        return await self._poll_once()

    def get_samples(self) -> List[Dict]:
        return self._samples

    def compute_prefix_cache_delta(
        self, start: Optional[Dict], end: Optional[Dict]
    ) -> Optional[Dict]:
        """Compute token-level cache hit rate from benchmark snapshots."""
        from echobench.metrics_delta import compute_prefix_cache_delta

        return compute_prefix_cache_delta(start, end)

    @staticmethod
    def _engine_deltas(
        start_eng: Dict[str, Dict], end_eng: Dict[str, Dict]
    ) -> Dict[str, Dict]:
        from echobench.metrics_delta import _engine_deltas

        return _engine_deltas(start_eng, end_eng)


# Backend-specific prefix-cache reset endpoints (evict resident KV blocks so the
# measured hit rate reflects only this benchmark's prefixes, not residual traffic).
# Borrowed from llmperf-hitrate / kv-cache-tester. Note: these evict KV *blocks*,
# they do NOT reset the cumulative counters — so start/end deltas still work.
RESET_PATHS = {
    "vllm": "/reset_prefix_cache",
    "sglang": "/flush_cache",
    "mindie": None,  # no known reset endpoint
}


def _base_url(endpoint: str) -> str:
    """Strip /v1/... from an OpenAI endpoint to get the server base URL."""
    for suf in ("/v1/chat/completions", "/v1/completions", "/v1"):
        if endpoint.rstrip("/").endswith(suf):
            return endpoint.rstrip("/")[: -len(suf)]
    base = endpoint.rstrip("/")
    # Metrics URLs (http://h:9101/metrics) also resolve to the server base.
    if base.endswith("/metrics"):
        base = base[: -len("/metrics")]
    return base


async def _reset_one(url: str) -> bool:
    """POST one cache-reset URL. Warns (non-fatal) on 404/5xx/errors."""
    import aiohttp

    try:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=10)
        ) as session:
            async with session.post(url) as resp:
                if resp.status == 200:
                    logger.info("Prefix cache reset OK (%s)", url)
                    return True
                body = await resp.text()
                if resp.status == 404:
                    # Some backends (e.g. vllm-ascend 0.23) removed the reset
                    # endpoint entirely. The benchmark proceeds; delta-based
                    # hit-rate math still isolates the measurement window,
                    # though residual prefixes from prior traffic can inflate
                    # the measured rate slightly.
                    logger.warning(
                        "Prefix cache reset endpoint %s not found (404) — this backend "
                        "doesn't expose cache reset. Continuing without a clean baseline; "
                        "measured hit rate may include residual prefixes.", url,
                    )
                else:
                    logger.warning(
                        "Prefix cache reset %s returned %d: %s", url, resp.status, body[:200]
                    )
                return False
    except Exception as e:
        logger.warning("Prefix cache reset %s failed: %s", url, e)
        return False


def reset_targets(endpoint) -> List[str]:
    """Unique reset URLs for a request endpoint plus any metrics endpoints.

    ``endpoint`` may be a single URL or a collection. PD-disaggregated /
    multi-instance services expose one reset endpoint per instance, so every
    distinct base URL gets its own POST.
    """
    if isinstance(endpoint, str):
        endpoints = [endpoint]
    else:
        endpoints = [e for e in (endpoint or []) if e]
    urls: List[str] = []
    seen: set = set()
    for e in endpoints:
        base = _base_url(str(e).strip())
        if base and base not in seen:
            seen.add(base)
            urls.append(base)
    return urls


async def reset_prefix_cache(endpoint, backend: str) -> bool:
    """POST the backend's cache-reset endpoint(s). Returns True if any succeeded.

    ``endpoint`` may be a single URL or a collection — every unique base URL
    (request endpoint + metrics endpoints) is reset, matching multi-instance
    deployments where each instance holds its own KV blocks.

    Non-fatal: warns and returns False if the endpoints are missing or error
    (the benchmark proceeds; only the cache-baseline cleanliness is lost).
    """
    path = RESET_PATHS.get(backend)
    if path is None:
        logger.info("No prefix-cache reset endpoint known for backend %r; skipping.", backend)
        return False
    urls = [base + path for base in reset_targets(endpoint)]
    if not urls:
        return False
    any_ok = False
    for url in urls:
        any_ok = await _reset_one(url) or any_ok
    return any_ok
