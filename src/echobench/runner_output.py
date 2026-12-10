"""Console rendering for scenario benchmark results."""

from __future__ import annotations

import statistics
from typing import Dict, List, Optional

from prettytable import PrettyTable

from echobench.runner_common import _fmt_val
from echobench.stats import percentiles as _percentiles


def print_scenario_summary(
    turn_records: List[Dict],
    user_aggregates: Dict[int, Dict],
    total_compactions: int,
    prefix_cache_delta: Optional[Dict],
    bench_time_s: float,
    setup_time_s: float = 0.0,
) -> None:
    success_turns = [t for t in turn_records if t.get("success")]
    error_turns = [t for t in turn_records if not t.get("success")]
    total_reqs = len(turn_records)

    total_in_tok = sum(t.get("input_tokens", 0) or 0 for t in success_turns)
    total_out_tok = sum(t.get("output_tokens", 0) or 0 for t in success_turns)
    total_comp = total_compactions

    # ── Common Metrics Table ──
    ct = PrettyTable()
    ct.field_names = ["Metric", "Value"]
    ct.align["Metric"] = "l"
    ct.align["Value"] = "r"
    ct.add_row(["Setup Time", f"{setup_time_s:.2f} s"])
    ct.add_row(["Duration", f"{bench_time_s:.2f} s"])
    ct.add_row(["Total Requests", str(total_reqs)])
    ct.add_row(["Success Requests", str(len(success_turns))])
    ct.add_row(["Failed Requests", str(len(error_turns))])
    ct.add_row(["Total Input Tokens", f"{total_in_tok:,}"])
    ct.add_row(
        [
            "Prefill Token Throughput",
            f"{total_in_tok / bench_time_s:.2f} tok/s" if bench_time_s > 0 else "N/A",
        ]
    )
    ct.add_row(["Total Output Tokens", f"{total_out_tok:,}"])
    ct.add_row(
        [
            "Request Throughput",
            f"{len(success_turns) / bench_time_s:.4f} req/s" if bench_time_s > 0 else "N/A",
        ]
    )
    ct.add_row(
        [
            "Output Token Throughput",
            f"{total_out_tok / bench_time_s:.2f} tok/s" if bench_time_s > 0 else "N/A",
        ]
    )
    # Decode-only throughput: total output tokens / sum of per-request decode
    # times (e2e - ttft). Isolates generation speed from prefill/TTFT.
    # (Borrowed from llmperf's incremental_throughput.)
    decode_time_s = sum(
        (t.get("e2e_latency_ms", 0) - t.get("ttft_ms", 0)) / 1000
        for t in success_turns
        if t.get("e2e_latency_ms") and t.get("ttft_ms") and t["e2e_latency_ms"] > t["ttft_ms"]
    )
    ct.add_row(
        [
            "Decode Throughput (excl prefill)",
            f"{total_out_tok / decode_time_s:.2f} tok/s" if decode_time_s > 0 else "N/A",
        ]
    )
    ct.add_row(
        [
            "Total Token Throughput",
            f"{(total_in_tok + total_out_tok) / bench_time_s:.2f} tok/s" if bench_time_s > 0 else "N/A",
        ]
    )
    ct.add_row(["Total Compactions", str(total_comp)])
    if prefix_cache_delta:
        # Always show the hit-rate row so it's not lost when only tokens print.
        def _rate_str(rate, reset):
            if reset:
                return "N/A (counter reset)"
            if rate is not None:
                return f"{rate * 100:.2f}%"
            return "0.00%"  # no queries -> nothing reused

        tok_rate = prefix_cache_delta.get("prefix_cache_token_hit_rate")
        ct.add_row(
            [
                "HBM Prefix Cache Token Hit Rate",
                _rate_str(tok_rate, prefix_cache_delta.get("prefix_cache_counter_reset")),
            ]
        )
        # Counter deltas arrive as floats from Prometheus parsing — display as ints.
        hit_tok = int(prefix_cache_delta.get("prefix_cache_hit_tokens_delta", 0))
        q_tok = int(prefix_cache_delta.get("prefix_cache_query_tokens_delta", 0))
        ct.add_row(["HBM Prefix Cache Hit Tokens", f"{hit_tok:,}"])
        ct.add_row(["HBM Prefix Cache Query Tokens", f"{q_tok:,}"])
        evictions = int(prefix_cache_delta.get("prefix_cache_evictions_delta", 0))
        if evictions > 0:
            ct.add_row(["HBM Prefix Cache Evictions", str(evictions)])
        ext_tok_rate = prefix_cache_delta.get("external_prefix_cache_token_hit_rate")
        ct.add_row(
            [
                "External Prefix Cache Token Hit Rate",
                _rate_str(ext_tok_rate, prefix_cache_delta.get("external_prefix_cache_counter_reset")),
            ]
        )
        ext_hit_tok = int(prefix_cache_delta.get("external_prefix_cache_hit_tokens_delta", 0))
        ext_q_tok = int(prefix_cache_delta.get("external_prefix_cache_query_tokens_delta", 0))
        ct.add_row(["External Prefix Cache Hit Tokens", f"{ext_hit_tok:,}"])
        ct.add_row(["External Prefix Cache Query Tokens", f"{ext_q_tok:,}"])
    if error_turns:
        err_dist = {}
        for t in error_turns:
            et = t.get("error_type", "unknown")
            err_dist[et] = err_dist.get(et, 0) + 1
        ct.add_row(["Error Distribution", str(err_dist)])

    print("\n" + "=" * 70, flush=True)
    print("EchoBench - Benchmark Complete", flush=True)
    print("=" * 70, flush=True)
    print("\n  Common Metrics", flush=True)
    print(ct)

    # ── Per-engine prefix cache breakdown (vllm) ──
    if prefix_cache_delta:
        print_engine_table(
            "HBM Prefix Cache (per engine)",
            prefix_cache_delta.get("prefix_cache_engines", {}),
        )
        print_engine_table(
            "External Prefix Cache (per engine)",
            prefix_cache_delta.get("external_prefix_cache_engines", {}),
        )

    # ── Performance Table (avg/min/P25/P50/P75/P90/P99/max/N) ──
    perf = PrettyTable()
    perf.field_names = ["Metric", "Avg", "Min", "P25", "P50", "P75", "P90", "P99", "Max", "N"]
    perf.align["Metric"] = "l"
    perf.align = "r"  # default right for numbers

    ttft_pct = _percentiles([t["ttft_ms"] for t in success_turns if t.get("ttft_ms") is not None])
    e2e_pct = _percentiles([t["e2e_latency_ms"] for t in success_turns if t.get("e2e_latency_ms") is not None])
    tpot_pct = _percentiles([t["tpot_ms"] for t in success_turns if t.get("tpot_ms") is not None])
    itl_pct = _percentiles([t["itl_p50_ms"] for t in success_turns if t.get("itl_p50_ms") is not None])
    in_tok_pct = _percentiles([t["input_tokens"] for t in success_turns if t.get("input_tokens") is not None])
    out_tok_pct = _percentiles([t["output_tokens"] for t in success_turns if t.get("output_tokens") is not None])

    for name, pct, unit in [
        ("E2E Latency", e2e_pct, "ms"),
        ("TTFT", ttft_pct, "ms"),
        ("TPOT", tpot_pct, "ms"),
        ("ITL (P50)", itl_pct, "ms"),
        ("Input Tokens", in_tok_pct, ""),
        ("Output Tokens", out_tok_pct, ""),
    ]:
        if pct:
            row = [name]
            for key in ("avg", "min", "P25", "P50", "P75", "P90", "P99", "max", "N"):
                v = pct.get(key)
                if key == "N":
                    row.append(str(int(v)))
                elif v is not None:
                    row.append(_fmt_val(v, unit, 2))
                else:
                    row.append("N/A")
            perf.add_row(row)
        else:
            perf.add_row([name] + ["N/A"] * 9)

    print("\n  Performance Results", flush=True)
    print(perf)

    # ── Per-User Table ──
    ut = PrettyTable()
    ut.field_names = [
        "User",
        "In Tok",
        "Out Tok",
        "Time (s)",
        "TTFT (ms)",
        "TPOT (ms)",
        "E2E (ms)",
        "Thru (tok/s)",
        "Comp",
        "Succ",
        "Fail",
    ]
    ut.align["User"] = "l"
    ut.align = "r"

    user_rows = []
    for uid, agg in sorted(user_aggregates.items()):
        ttft = agg.get("ttft", {})
        e2e = agg.get("e2e_latency", {})
        tpot = agg.get("tpot", {})
        ttft_avg = f"{ttft['avg']:.2f}" if ttft else "-"
        e2e_avg = f"{e2e['avg']:.2f}" if e2e else "-"
        tpot_avg = f"{tpot['avg']:.3f}" if tpot else "-"
        thru = f"{agg['throughput_tok_s']:.2f}" if agg.get("throughput_tok_s") else "-"
        dur = f"{agg['duration_s']:.2f}" if agg.get("duration_s") else "-"
        row = [
            f"User {uid + 1}",
            f"{agg['total_input_tokens']:,}",
            f"{agg['total_output_tokens']:,}",
            dur,
            ttft_avg,
            tpot_avg,
            e2e_avg,
            thru,
            str(agg["compaction_count"]),
            str(agg["success_count"]),
            str(agg["error_count"]),
        ]
        ut.add_row(row)
        user_rows.append(agg)

    # ── Summary: best / worst / avg across users ──
    # For latency: Best=min, Worst=max (lower is better)
    # For throughput: Best=max, Worst=min (higher is better)
    # For duration: ambiguous, keep Best=min, Worst=max (faster completion)
    if user_rows:

        def _val(key, fn):
            vals = [float(r.get(key, 0) or 0) for r in user_rows if r.get(key)]
            if not vals:
                return "-"
            fmt = ".2f" if max(vals) < 100 else ".1f"
            return f"{fn(vals):{fmt}}"

        def _pct(pct_key, fn):
            vals = [float(r.get(pct_key, {}).get("avg", 0)) for r in user_rows if r.get(pct_key)]
            if not vals:
                return "-"
            fmt = ".2f" if max(vals) < 100 else ".1f"
            return f"{fn(vals):{fmt}}"

        for label, fn_latency, fn_thru in [
            ("Best", min, max),  # best latency=min, best throughput=max
            ("Worst", max, min),  # worst latency=max, worst throughput=min
            ("Avg", statistics.mean, statistics.mean),
        ]:
            ut.add_row(
                [
                    label,
                    "",
                    "",
                    _val("duration_s", fn_latency),
                    _pct("ttft", fn_latency),
                    _pct("tpot", fn_latency),
                    _pct("e2e_latency", fn_latency),
                    _val("throughput_tok_s", fn_thru),
                    "",
                    "",
                    "",
                ]
            )

    print("\n  Per-User Summary", flush=True)
    print(ut)
    print("=" * 70, flush=True)


def print_engine_table(title: str, engines: dict) -> None:
    """Print a per-engine prefix-cache breakdown (query/hit tokens + rate).

    Only shown when the backend exposes engine="N" labels; a TOTAL row
    (summed across engines) is appended so both views are visible.
    """
    if not engines:
        return
    t = PrettyTable()
    t.field_names = ["Engine", "Query Tokens", "Hit Tokens", "Hit Rate"]
    t.align["Engine"] = "l"
    t.align = "r"
    total_q = 0
    total_h = 0
    for eng in sorted(engines):
        e = engines[eng]
        q = int(e.get("query_tokens_delta", 0))
        h = int(e.get("hit_tokens_delta", 0))
        total_q += q
        total_h += h
        rate = e.get("token_hit_rate")
        rate_s = f"{rate * 100:.2f}%" if rate is not None else ("reset" if e.get("counter_reset") else "-")
        t.add_row([f"engine {eng}", f"{q:,}", f"{h:,}", rate_s])
    # TOTAL row (sum across engines; rate recomputed from the sums).
    tot_rate = (total_h / total_q) if total_q > 0 else None
    tot_rate_s = f"{tot_rate * 100:.2f}%" if tot_rate is not None else "-"
    t.add_row(["TOTAL", f"{total_q:,}", f"{total_h:,}", tot_rate_s])
    print(f"\n  {title}", flush=True)
    print(t)
