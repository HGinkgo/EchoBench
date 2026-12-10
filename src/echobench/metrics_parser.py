"""Prometheus exposition parsing and backend metric mappings."""

from __future__ import annotations

import math
import re
from typing import Dict, List

VLLM_METRICS = {
    # Real vLLM metric names. Each value is a list of candidate names tried in
    # order so the poller is robust across vLLM versions:
    #   - hit/query token counters: vllm:prefix_cache_{hits,queries}_total
    #     (older builds dropped the _total suffix; some pre-V1 used *_tokens_total)
    #   - external cache metrics have NO vllm: prefix (per aisbench reference)
    #   - GPU KV usage: kv_cache_usage_perc (V1) vs gpu_cache_usage_perc (legacy)
    "kv_cache_usage": ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"],
    "num_running": ["vllm:num_requests_running"],
    "num_waiting": ["vllm:num_requests_waiting"],
    "prefix_cache_hit_tokens": [
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_hits",
        "vllm:prefix_cache_hit_tokens_total",
    ],
    "prefix_cache_query_tokens": [
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_queries",
        "vllm:prefix_cache_query_tokens_total",
    ],
    "prefix_cache_evictions": [
        "vllm:prefix_cache_evictions_total",
        "vllm:prefix_cache_evictions",
    ],
    "external_prefix_cache_hit_tokens": [
        "external_prefix_cache_hits_total",
        "external_prefix_cache_hits",
        "vllm:external_prefix_cache_hits_total",
    ],
    "external_prefix_cache_query_tokens": [
        "external_prefix_cache_queries_total",
        "external_prefix_cache_queries",
        "vllm:external_prefix_cache_queries_total",
    ],
}
SGLANG_METRICS = {
    "cache_hit_rate": "sglang:cache_hit_rate",
    # SGLang 0.5.21 改名：kv_cache_usage→token_usage、num_running_requests→
    # num_running_reqs、num_waiting_requests→num_queue_reqs。候选列表按序取
    # 第一个命中的名字，新旧版本（0.5.10 / 0.5.21）都能读。
    "kv_cache_usage": ["sglang:token_usage", "sglang:kv_cache_usage"],
    "num_running": ["sglang:num_running_reqs", "sglang:num_running_requests"],
    "num_waiting": ["sglang:num_queue_reqs", "sglang:num_waiting_requests"],
    # token 级命中率计数器。cached_tokens_total 按 cache_source(device/host/
    # storage) 分标签懒创建，命中为 0 时不暴露序列；解析端对标签求和正好得到
    # 总命中 token。prompt_tokens_total 按 is_streaming 分标签，求和即总查询。
    "prefix_cache_hit_tokens": ["sglang:cached_tokens_total"],
    "prefix_cache_query_tokens": ["sglang:prompt_tokens_total"],
}
MINDIE_METRICS = {
    "cache_hit_rate": "mindie:cache_hit_rate",
    "kv_cache_usage": "mindie:kv_cache_usage_ratio",
    "num_running": "mindie:num_running_requests",
    "num_waiting": "mindie:num_waiting_requests",
}
BACKEND_MAP = {"vllm": VLLM_METRICS, "sglang": SGLANG_METRICS, "mindie": MINDIE_METRICS}


def parse_prometheus_metrics(text: str) -> Dict[str, float]:
    """Parse Prometheus exposition text.

    Stores the fully-qualified (labeled) key AND an aggregated base form that
    SUMS across all labeled instances of the same metric. Summing is correct
    for the cumulative counters used by ``compute_prefix_cache_delta`` and for
    running/waiting gauges; it fixes an undercount when vLLM emits one series
    per model/engine. (Ratio gauges are only displayed, never differenced.)
    """
    result: Dict[str, float] = {}
    for line in text.split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(None, 1)
        if len(parts) == 2:
            try:
                value = float(parts[1])
            except ValueError:
                continue
            # Reject non-finite values (NaN/Inf): a backend may emit "NaN" for
            # an undefined ratio; storing it would poison every delta/hit-rate
            # computation with NaN propagation.
            if not math.isfinite(value):
                continue
            result[parts[0]] = value
            base = parts[0].split("{")[0]
            if base == parts[0]:
                # No labels: the qualified key already holds the value.
                continue
            # Labeled instance: aggregate into the base form by summing.
            result[base] = result.get(base, 0.0) + value
    return result


_ENGINE_RE = re.compile(r'engine="(\d+)"')

# Exact base names of the token counters (with and without the _total suffix).
# We must NOT match the prometheus_client auto-generated *_created timestamp
# series (e.g. vllm:prefix_cache_queries_created{engine="0"} <epoch>), whose
# value is a constant creation time → delta 0 → bogus per-engine table.
_HBM_HIT_BASES = {"vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"}
_HBM_QUERY_BASES = {"vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries"}
_EXT_HIT_BASES = {"external_prefix_cache_hits_total", "external_prefix_cache_hits"}
_EXT_QUERY_BASES = {
    "external_prefix_cache_queries_total",
    "external_prefix_cache_queries",
}


def extract_prefix_cache_per_engine(raw: Dict[str, float]) -> tuple[Dict, Dict]:
    """Extract per-engine prefix-cache counters from labeled raw keys.

    Returns ``(engines, external_engines)`` where each maps
    ``{engine_id: {"hit_tokens": float, "query_tokens": float}}``.
    Empty when the backend exposes no ``engine=`` labels (single-engine); the
    summed totals from :func:`match_metrics` still apply in that case.
    """
    engines: Dict[str, Dict[str, float]] = {}
    ext_engines: Dict[str, Dict[str, float]] = {}
    for key, val in raw.items():
        if "{" not in key:  # skip summed base form; only labeled series carry engine
            continue
        base = key.split("{")[0]
        if base.endswith("_created"):  # creation-timestamp series, not a counter
            continue
        m = _ENGINE_RE.search(key)
        if not m:
            continue
        eng = m.group(1)
        if base in _EXT_HIT_BASES:
            ext_engines.setdefault(eng, {})["hit_tokens"] = val
        elif base in _EXT_QUERY_BASES:
            ext_engines.setdefault(eng, {})["query_tokens"] = val
        elif base in _HBM_HIT_BASES:
            engines.setdefault(eng, {})["hit_tokens"] = val
        elif base in _HBM_QUERY_BASES:
            engines.setdefault(eng, {})["query_tokens"] = val
    return engines, ext_engines


def match_metrics(raw: Dict[str, float], metrics_map: Dict) -> Dict[str, float]:
    """Map raw Prometheus keys to our internal names using candidate lists.

    Each metrics_map value may be a single name (str) or an ordered list of
    candidate names; the first match wins, making the poller robust across
    backend versions that rename or drop the ``_total`` suffix.
    """
    sample: Dict[str, float] = {}
    for our_name, candidates in metrics_map.items():
        if isinstance(candidates, str):
            candidates = [candidates]
        for cand in candidates:
            if cand in raw:
                sample[our_name] = raw[cand]
                break
        else:
            # Substring fallback for labeled variants whose summed base form
            # wasn't produced (e.g. an unexpected suffix).
            for cand in candidates:
                base = cand.split("{")[0]
                for key in raw:
                    if base in key:
                        sample[our_name] = raw[key]
                        break
                if our_name in sample:
                    break
    return sample


# ── Multi-endpoint support (PD-disaggregated / multi-instance serving) ────────
#
# Prefill/decode-disaggregated services expose one /metrics port per instance
# (and DP replicas likewise). --metrics-endpoint accepts any number of them;
# every instance is polled concurrently and the samples are merged into one
# fleet-wide view:
#   - counters & additive gauges (prefix-cache tokens, running/waiting): SUM
#   - ratio gauges (kv_cache_usage, cache_hit_rate): MEAN over reporters
#   - per-engine breakdowns: engine ids namespaced '<label>:<engine>' so the
#     same 'engine="0"' from two instances stays distinguishable

_LABEL_RE = re.compile(r"^([A-Za-z0-9_.-]+)=(.+)$")
_HOSTPORT_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://([^/?#]+)")


def parse_metrics_target(spec: str) -> tuple[str, str]:
    """Parse one metrics-endpoint value into ``(label, url)``.

    Supports an explicit ``label=url`` form (e.g.
    ``prefill=http://h:9101/metrics``); without a label the host:port of the
    URL is used (e.g. ``10.0.0.1:9101``) so per-engine rows stay identifiable
    when several instances report the same engine id.
    """
    spec = (spec or "").strip()
    m = _LABEL_RE.match(spec)
    if m and "://" not in m.group(1):
        label, url = m.group(1), m.group(2).strip()
    else:
        label, url = None, spec
    if not label:
        hm = _HOSTPORT_RE.match(url)
        label = hm.group(1) if hm else url or "endpoint"
    return label, url


def normalize_metrics_endpoints(endpoints) -> List[tuple[str, str]]:
    """Accept a single URL, a comma-separated string, or a list/tuple of them
    (each element may itself be comma-separated or carry a ``label=`` prefix).
    Returns de-duplicated ``[(label, url), ...]`` in input order."""
    if endpoints is None or endpoints == "":
        return []
    if isinstance(endpoints, str):
        specs = endpoints.split(",")
    else:
        specs = []
        for e in endpoints:
            if e is None:
                continue
            specs.extend(str(e).split(","))
    out: List[tuple[str, str]] = []
    seen: set = set()
    for s in specs:
        s = s.strip()
        if not s:
            continue
        label, url = parse_metrics_target(s)
        if url not in seen:
            seen.add(url)
            out.append((label, url))
    return out


# Ratio gauges are averaged across endpoints (fleet-wide average KV usage);
# every other mapped metric is a counter/additive gauge and gets summed.
_RATIO_KEYS = {"kv_cache_usage", "cache_hit_rate"}


def merge_endpoint_samples(labeled: List[tuple[str, Dict]]) -> Dict:
    """Merge per-endpoint samples into one fleet-wide sample.

    ``labeled`` is ``[(label, per_endpoint_sample), ...]`` where each sample
    comes from :meth:`SystemMetricsPoller._fetch_one`. A single entry passes
    through unchanged (raw engine ids preserved — backward compatible).
    """
    n = len(labeled)
    merged: Dict = {}
    for _, sample in labeled:
        for k, v in sample.items():
            if k in ("prefix_cache_engines", "external_prefix_cache_engines"):
                continue
            if isinstance(v, (int, float)):
                merged[k] = merged.get(k, 0.0) + v
    for k in _RATIO_KEYS & merged.keys():
        merged[k] = merged[k] / n
    for eng_key in ("prefix_cache_engines", "external_prefix_cache_engines"):
        combined: Dict[str, Dict] = {}
        for label, sample in labeled:
            for eng, vals in sample.get(eng_key, {}).items():
                key = f"{label}:{eng}" if n > 1 else eng
                if key in combined:  # duplicate labels across targets
                    key = f"{key}#{len(combined)}"
                combined[key] = vals
        if combined:
            merged[eng_key] = combined
    return merged
