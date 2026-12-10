"""Summary aggregation and terminal output for hit-rate runs."""

from __future__ import annotations

from prettytable import PrettyTable

from echobench.config import BenchmarkConfig
from echobench.runner_common import _fmt_val
from echobench.runner_output import print_engine_table
from echobench.stats import percentiles as _percentiles


def print_hitrate_summary(
    config: BenchmarkConfig,
    records: list[dict],
    prefix_cache_delta: dict | None,
    summary: dict,
    bench_time_s: float,
    setup_time_s: float,
    target: float,
    measured: float | None,
) -> None:
    success = [r for r in records if r.get("success")]
    total_out = sum(r.get("output_tokens", 0) or 0 for r in success)
    total_in = sum(r.get("input_tokens", 0) or 0 for r in success)

    print("\n" + "=" * 70, flush=True)
    print("EchoBench - Hit-Rate Test Complete", flush=True)
    print("=" * 70, flush=True)

    ct = PrettyTable()
    ct.field_names = ["Metric", "Value"]
    ct.align["Metric"] = "l"
    ct.align["Value"] = "r"
    ct.add_row(["Setup Time", f"{setup_time_s:.2f} s"])
    ct.add_row(["Duration", f"{bench_time_s:.2f} s"])
    ct.add_row(["Total Requests", str(len(records))])
    ct.add_row(["Success Requests", str(len(success))])
    ct.add_row(["Failed Requests", str(len([r for r in records if not r.get("success")]))])
    ct.add_row(["Input Length", f"{config.input_len} tokens"])
    ct.add_row(["Prefix Length", f"{summary['prefix_len']} tokens"])
    ct.add_row(["Distinct Prefixes", str(config.prefix_num)])
    ct.add_row(["Output Length", f"{config.output_len} tokens"])
    if config.request_rate > 0:
        ct.add_row(["Request Rate (target)", f"{config.request_rate:g} req/s (open-loop)"])
        if summary.get("request_rate_achieved") is not None:
            ct.add_row(["Request Rate (achieved)", f"{summary['request_rate_achieved']:g} req/s"])
        sk = summary.get("rate_skew_ms")
        if sk:
            ct.add_row(["Release Skew avg/max", f"{sk['avg']:.1f} / {sk['max']:.1f} ms"])
    else:
        ct.add_row(["Concurrency", str(config.concurrency)])
    ct.add_row(["Total Input Tokens", f"{total_in:,}"])
    ct.add_row(["Total Output Tokens", f"{total_out:,}"])
    ct.add_row(["Output Token Throughput", f"{total_out / bench_time_s:.2f} tok/s" if bench_time_s > 0 else "N/A"])
    # The headline: target vs measured hit rate.
    ct.add_row(["TARGET Hit Rate", f"{target * 100:.2f}%"])
    if measured is not None:
        ct.add_row(["MEASURED Hit Rate", f"{measured * 100:.2f}%"])
    elif prefix_cache_delta and prefix_cache_delta.get("prefix_cache_counter_reset"):
        ct.add_row(["MEASURED Hit Rate", "N/A (counter reset)"])
    else:
        ct.add_row(["MEASURED Hit Rate", "N/A (no metrics endpoint)"])
    if prefix_cache_delta:
        hit_tok = int(prefix_cache_delta.get("prefix_cache_hit_tokens_delta", 0))
        q_tok = int(prefix_cache_delta.get("prefix_cache_query_tokens_delta", 0))
        ct.add_row(["HBM Hit Tokens", f"{hit_tok:,}"])
        ct.add_row(["HBM Query Tokens", f"{q_tok:,}"])
    print("\n  Hit-Rate Results", flush=True)
    print(ct)

    # per-engine table (reuses scenario helper)
    if prefix_cache_delta:
        print_engine_table(
            "HBM Prefix Cache (per engine)",
            prefix_cache_delta.get("prefix_cache_engines", {}),
        )

    # performance percentiles
    perf = PrettyTable()
    perf.field_names = ["Metric", "Avg", "Min", "P25", "P50", "P75", "P90", "P99", "Max", "N"]
    perf.align["Metric"] = "l"
    perf.align = "r"
    for name, src in (("TTFT", "ttft_ms"), ("E2E Latency", "e2e_latency_ms"), ("TPOT", "tpot_ms")):
        vals = [r[src] for r in success if r.get(src) is not None]
        pct = _percentiles(vals)
        if pct:
            row = [name]
            for key in ("avg", "min", "P25", "P50", "P75", "P90", "P99", "max", "N"):
                v = pct.get(key)
                if key == "N":
                    row.append(str(int(v)))
                elif v is not None:
                    row.append(_fmt_val(v, "ms", 2))
                else:
                    row.append("N/A")
            perf.add_row(row)
        else:
            perf.add_row([name] + ["N/A"] * 9)
    print("\n  Performance Results", flush=True)
    print(perf)
    print("=" * 70, flush=True)
