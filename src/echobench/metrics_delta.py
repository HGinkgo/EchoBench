"""Pure start/end counter delta calculations for cache metrics."""

from __future__ import annotations

import logging
from typing import Dict, Optional

logger = logging.getLogger("echobench")


def compute_prefix_cache_delta(start: Optional[Dict], end: Optional[Dict]) -> Optional[Dict]:
    """Compute token-level prefix cache hit rate from start/end counter snapshots."""
    if not start or not end:
        return None

    start_eps = start.get("_metrics_endpoint_samples")
    end_eps = end.get("_metrics_endpoint_samples")
    common_labels = None
    if isinstance(start_eps, dict) and isinstance(end_eps, dict):
        common_labels = sorted(set(start_eps) & set(end_eps))

    def _counter(snapshot, key):
        if common_labels is None:
            return snapshot.get(key, 0) or 0
        source = snapshot.get("_metrics_endpoint_samples", {})
        return sum((source[label].get(key, 0) or 0) for label in common_labels)

    hit_tok_start = _counter(start, "prefix_cache_hit_tokens")
    hit_tok_end = _counter(end, "prefix_cache_hit_tokens")
    query_tok_start = _counter(start, "prefix_cache_query_tokens")
    query_tok_end = _counter(end, "prefix_cache_query_tokens")
    evictions_start = _counter(start, "prefix_cache_evictions")
    evictions_end = _counter(end, "prefix_cache_evictions")

    ext_hit_tok_start = _counter(start, "external_prefix_cache_hit_tokens")
    ext_hit_tok_end = _counter(end, "external_prefix_cache_hit_tokens")
    ext_query_tok_start = _counter(start, "external_prefix_cache_query_tokens")
    ext_query_tok_end = _counter(end, "external_prefix_cache_query_tokens")

    result = {
        "prefix_cache_hit_tokens_delta": hit_tok_end - hit_tok_start,
        "prefix_cache_query_tokens_delta": query_tok_end - query_tok_start,
        "prefix_cache_evictions_delta": evictions_end - evictions_start,
        "external_prefix_cache_hit_tokens_delta": ext_hit_tok_end - ext_hit_tok_start,
        "external_prefix_cache_query_tokens_delta": ext_query_tok_end - ext_query_tok_start,
    }

    delta_query_tokens = query_tok_end - query_tok_start
    delta_hit_tokens = hit_tok_end - hit_tok_start
    ext_delta_query_tokens = ext_query_tok_end - ext_query_tok_start
    ext_delta_hit_tokens = ext_hit_tok_end - ext_hit_tok_start

    # If any counter went backwards, the backend restarted mid-benchmark
    # (counters reset to 0). A negative delta is meaningless and would
    # produce a bogus hit rate, so flag it and skip the rate computation.
    if delta_query_tokens < 0 or delta_hit_tokens < 0:
        result["prefix_cache_counter_reset"] = True
        logger.warning(
            "Prefix cache counters decreased during the run "
            "(query %d -> %d, hit %d -> %d) — backend likely restarted; "
            "hit rate not computed.",
            query_tok_start,
            query_tok_end,
            hit_tok_start,
            hit_tok_end,
        )
    elif delta_query_tokens > 0:
        result["prefix_cache_token_hit_rate"] = delta_hit_tokens / delta_query_tokens

    if ext_delta_query_tokens < 0 or ext_delta_hit_tokens < 0:
        result["external_prefix_cache_counter_reset"] = True
        logger.warning(
            "External prefix cache counters decreased during the run "
            "(query %d -> %d, hit %d -> %d) — backend likely restarted; "
            "hit rate not computed.",
            ext_query_tok_start,
            ext_query_tok_end,
            ext_hit_tok_start,
            ext_hit_tok_end,
        )
    elif ext_delta_query_tokens > 0:
        result["external_prefix_cache_token_hit_rate"] = ext_delta_hit_tokens / ext_delta_query_tokens

    # Per-engine breakdown (vllm): delta + rate for each engine label present
    # in either snapshot, plus external engines.
    def _engine_samples(snapshot, key):
        if common_labels is None:
            return snapshot.get(key, {})
        samples = snapshot.get("_metrics_endpoint_samples", {})
        combined = {}
        for label in common_labels:
            engines = samples[label].get(key, {})
            for engine, values in engines.items():
                combined[f"{label}:{engine}"] = values
        return combined

    result["prefix_cache_engines"] = _engine_deltas(
        _engine_samples(start, "prefix_cache_engines"),
        _engine_samples(end, "prefix_cache_engines"),
    )
    result["external_prefix_cache_engines"] = _engine_deltas(
        _engine_samples(start, "external_prefix_cache_engines"),
        _engine_samples(end, "external_prefix_cache_engines"),
    )

    return result


def _engine_deltas(start_eng: Dict[str, Dict], end_eng: Dict[str, Dict]) -> Dict[str, Dict]:
    """Per-engine query/hit deltas and hit rate from start/end snapshots."""
    out: Dict[str, Dict] = {}
    for eng in sorted(set(start_eng) | set(end_eng)):
        s = start_eng.get(eng, {})
        e = end_eng.get(eng, {})
        q_d = (e.get("query_tokens", 0) or 0) - (s.get("query_tokens", 0) or 0)
        h_d = (e.get("hit_tokens", 0) or 0) - (s.get("hit_tokens", 0) or 0)
        entry: Dict = {
            "query_tokens_delta": q_d,
            "hit_tokens_delta": h_d,
        }
        if q_d < 0 or h_d < 0:
            entry["counter_reset"] = True
        elif q_d > 0:
            entry["token_hit_rate"] = h_d / q_d
        out[eng] = entry
    return out
