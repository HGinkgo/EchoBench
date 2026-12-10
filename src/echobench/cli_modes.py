"""Runtime handlers for standalone EchoBench CLI modes."""

from __future__ import annotations

import sys

from echobench.config import BenchmarkConfig

EXIT_OK = 0
EXIT_CONFIG_ERROR = 1
EXIT_ALL_FAILED = 2
EXIT_INTERRUPTED = 3


def run_record_mode(config: BenchmarkConfig) -> None:
    import asyncio

    from echobench.recorder import run_proxy

    try:
        asyncio.run(
            run_proxy(
                upstream_endpoint=config.upstream_endpoint,
                recording_path=config.recording,
                proxy_port=config.proxy_port,
                upstream_api=config.upstream_api,
                api_key=config.api_key,
            )
        )
    except KeyboardInterrupt:
        print("\n[EchoBench] Recording proxy stopped.")
    sys.exit(EXIT_OK)


def run_replay_mode(config: BenchmarkConfig) -> None:
    import asyncio

    from echobench.player import ReplayPlayer, load_recording, summarize_replay

    async def _replay():
        entries = load_recording(config.recording)
        player = ReplayPlayer(
            endpoint=config.endpoint,
            model=config.model,
            api_key=config.api_key,
            timeout=config.request_timeout,
            concurrency=config.concurrency,
            history_mode=config.history_mode,
            request_rate=config.request_rate,
            rate_seed=0,
            default_max_tokens=config.default_max_tokens,
            schedule=config.replay_schedule,
        )

        # Engine-side metrics around the replay (same start/end delta
        # method as the benchmark modes). PD deployments: attach only
        # the prefill endpoint — P and D both report prompt counters and
        # the poller SUMS endpoints, which would double the denominator.
        poller = None
        metrics_start = None
        if config.metrics_endpoint:
            from echobench.system_metrics import SystemMetricsPoller

            poller = SystemMetricsPoller(
                endpoint=config.metrics_endpoint,
                interval=config.metrics_interval,
                backend=config.backend,
            )
            metrics_start = await poller.snapshot()

        import time

        replay_started = time.perf_counter()
        try:
            results = await player.replay(entries)
            bench_time_s = time.perf_counter() - replay_started
            summary = summarize_replay(results)
            if poller is not None:
                metrics_end = await poller.snapshot()
                delta = poller.compute_prefix_cache_delta(metrics_start, metrics_end)
                if delta:
                    summary["prefix_cache"] = delta
        finally:
            await player.close()
            if poller is not None:
                await poller.stop()
        result = {
            "config": config.to_dict(),
            "summary": summary,
            "results": [
                {
                    "index": r.index,
                    "success": r.success,
                    "ttft_ms": r.ttft_ms,
                    "e2e_ms": round(r.e2e_ms, 3),
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "itl_count": len(r.itl_values),
                    "rate_skew_ms": r.rate_skew_ms,
                    "error": r.error,
                }
                for r in results
            ],
            "timing": {"bench_time_s": round(bench_time_s, 3)},
        }

        from echobench.result_writer import write_result

        write_result(config.output, result)

        # Generate Markdown report.
        from echobench.report import generate_report

        md_path = config.output.rsplit(".", 1)[0] + ".md"
        generate_report(result, output_path=md_path)

        # Print summary.
        bench_s = result["timing"]["bench_time_s"]
        print(f"\n{'=' * 70}")
        print("EchoBench - Replay Complete")
        print(f"{'=' * 70}")
        print(f"  Entries:      {summary['total_requests']}")
        print(f"  Success:      {summary['success_count']}")
        print(f"  Errors:       {summary['error_count']}")
        if config.request_rate > 0:
            achieved = summary["total_requests"] / bench_s if bench_s else 0
            print(f"  Rate:         {config.request_rate:g} req/s target, {achieved:.2f} achieved (open-loop)")
        if config.request_rate > 0 or config.replay_schedule == "recorded":
            if summary.get("rate_skew_avg_ms") is not None:
                label = "Sched lag" if config.replay_schedule == "recorded" else "Rate skew"
                print(
                    f"  {label}:    avg {summary['rate_skew_avg_ms']:.1f}ms / max {summary['rate_skew_max_ms']:.1f}ms"
                )
        pc = summary.get("prefix_cache") or {}
        if pc.get("prefix_cache_token_hit_rate") is not None:
            print(
                f"  Engine hit:   {pc['prefix_cache_token_hit_rate'] * 100:.2f}% "
                f"({pc.get('prefix_cache_hit_tokens_delta', 0):,.0f} / "
                f"{pc.get('prefix_cache_query_tokens_delta', 0):,.0f} tokens)"
            )
        elif config.metrics_endpoint:
            print("  Engine hit:   N/A (no counter delta)")
        print(
            f"  TTFT P50:     {summary['ttft_p50_ms']:.1f}ms" if summary.get("ttft_p50_ms") else "  TTFT P50:     N/A"
        )
        print(
            f"  TTFT P95:     {summary['ttft_p95_ms']:.1f}ms" if summary.get("ttft_p95_ms") else "  TTFT P95:     N/A"
        )
        print(
            f"  Decode tok/s: {summary['decode_tok_s']:.1f}" if summary.get("decode_tok_s") else "  Decode tok/s: N/A"
        )
        print(f"  Results:      {config.output}")
        print(f"  Report:       {md_path}")
        print(f"{'=' * 70}")

        if summary["success_count"] == 0:
            sys.exit(EXIT_ALL_FAILED)

    try:
        asyncio.run(_replay())
    except KeyboardInterrupt:
        print("\n[EchoBench] Replay interrupted.")
        sys.exit(EXIT_INTERRUPTED)
    sys.exit(EXIT_OK)


def run_trace_mode(config: BenchmarkConfig) -> None:
    import asyncio

    from echobench.report import generate_report
    from echobench.result_writer import write_result
    from echobench.trace_simulator import (
        budget_sweep,
        default_budget_levels,
        load_trace,
        simulate_trace,
        summarize_simulation,
    )

    # Resolve trace file (can be from env/YAML too).
    trace_path = config.trace_file
    if not trace_path:
        print("[EchoBench] trace: --trace-file is required.", file=sys.stderr)
        sys.exit(EXIT_CONFIG_ERROR)

    # Load trace.
    print(f"\n{'=' * 70}")
    print("EchoBench - Trace-Based KV-Cache Hit-Rate Simulator")
    print(f"{'=' * 70}")
    print(f"  Trace:        {trace_path}")
    print(f"  Block size:   {config.trace_block_size}")
    print(f"  Policy:       {config.eviction_policy}")
    print(f"{'=' * 70}\n")

    entries, stats = load_trace(
        trace_path,
        block_size=config.trace_block_size,
    )
    print(f"  Requests:     {stats.request_count}")
    print(f"  Total tokens: {stats.total_input_tokens:,}")
    print(f"  Unique blocks: {stats.unique_blocks:,}")
    print(f"  Avg input:    {stats.average_input_tokens:.0f} tokens")
    if stats.parse_errors:
        print(f"  Parse errors: {stats.parse_errors}")
    if stats.has_messages:
        print("  Has messages: yes (real-request replay available)")
    print()

    # Resolve budget: GB → tokens.
    budget_tokens = config.cache_budget_tokens
    if config.cache_budget_gb > 0:
        budget_tokens = int(config.cache_budget_gb * (1024**3) / config.kv_bytes_per_token)
        print(
            f"  Budget:       {config.cache_budget_gb:.1f} GB = {budget_tokens:,} tokens "
            f"({config.kv_bytes_per_token} B/tok)"
        )
    elif budget_tokens > 0:
        print(f"  Budget:       {budget_tokens:,} tokens")
    else:
        print("  Budget:       unlimited (ceiling calculation)")

    if config.budget_sweep:
        # Run budget sweep across multiple levels.
        levels = default_budget_levels(stats.total_input_tokens, config.trace_block_size)
        # Add the user-specified budget if not already in the list.
        if budget_tokens > 0 and budget_tokens not in levels:
            levels.append(budget_tokens)
            levels.sort()
        print(f"  Sweep:        {len(levels)} budget levels")
        print()

        sweep = budget_sweep(
            entries,
            levels,
            policy=config.eviction_policy,
            block_size=config.trace_block_size,
        )

        # Single-run result at the max budget level (= ceiling). The headline
        # hit rate reflects what the cache achieves at full capacity; the
        # inflection point (diminishing returns) stays available separately.
        sim_budget = sweep.levels[-1]["budget_tokens"] if sweep.levels else 0
        result = simulate_trace(
            entries,
            sim_budget,
            policy=config.eviction_policy,
            block_size=config.trace_block_size,
        )

        summary = summarize_simulation(entries, stats, result, sweep)
        print(f"  Ceiling (unlimited):    {sweep.ceiling * 100:.2f}%")
        print(
            f"  Inflection budget:      {sweep.inflection_budget:,} tokens "
            f"(hit rate: {sweep.inflection_hit_rate * 100:.2f}%)"
        )
        print()
        print("  Budget Sweep Results:")
        print(f"  {'Budget (tokens)':>16s}  {'Hit Rate':>8s}  {'Speedup':>8s}  {'Evictions':>10s}")
        for lv in sweep.levels:
            print(
                f"  {lv['budget_tokens']:>16,}  {lv['hit_rate'] * 100:>7.2f}%  "
                f"{lv['speedup']:>7.2f}x  {lv['evictions']:>10,}"
            )
    else:
        # Single simulation.
        result = simulate_trace(
            entries,
            budget_tokens,
            policy=config.eviction_policy,
            block_size=config.trace_block_size,
        )
        summary = summarize_simulation(entries, stats, result)
        print(f"\n  Hit Rate:    {result.hit_rate * 100:.2f}%")
        print(f"  Ceiling:     {result.ceiling * 100:.2f}%")
        print(f"  Speedup:     {result.speedup:.2f}x  (= 1 / (1 - hit_rate))")
        print(f"  Hit tokens:  {result.hit_tokens:,}")
        print(f"  Miss tokens: {result.miss_tokens:,}")
        if result.evictions:
            print(f"  Evictions:   {result.evictions:,}")
        print(f"  Cache blocks: {result.cache_blocks:,}")

    # ── Real request replay (if the trace carries messages + an endpoint) ──
    replay_records: list = []
    if stats.has_messages:
        if config.endpoint and config.model:
            print("\n  Real replay: sending requests to {} (model={}) ...".format(config.endpoint, config.model))
            from echobench.trace_replay import (
                replay_summary,
                replay_trace_requests,
            )

            async def _replay():
                results, bench_s = await replay_trace_requests(
                    entries,
                    endpoint=config.endpoint,
                    model=config.model,
                    api_key=config.api_key,
                    timeout=config.request_timeout,
                    concurrency=config.concurrency,
                    active_users=config.trace_users,
                    max_tokens=config.output_tokens_per_turn,
                    max_context_tokens=config.model_context_length,
                    tokenizer_path=config.tokenizer,
                    request_rate=config.request_rate,
                )
                return results, bench_s

            replayed, bench_s = asyncio.run(_replay())
            rsum = replay_summary(replayed)
            summary["replay"] = rsum
            replay_records = [
                {
                    "index": r.index,
                    "success": r.success,
                    "ttft_ms": r.ttft_ms,
                    "e2e_ms": round(r.e2e_ms, 3),
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "itl_count": len(r.itl_values),
                    "rate_skew_ms": r.rate_skew_ms,
                    "error": r.error,
                    "status_code": r.status_code,
                }
                for r in replayed
            ]
            print(f"  Replay:      {rsum['success_count']}/{len(replayed)} succeeded")
            print(f"  TTFT P50:    {rsum['ttft_p50_ms']:.1f}ms" if rsum.get("ttft_p50_ms") else "  TTFT P50:    N/A")
            print(
                f"  Decode:      {rsum['decode_tok_s']:.1f} tok/s" if rsum.get("decode_tok_s") else "  Decode:      N/A"
            )
            print(f"  Replay wall: {bench_s:.1f}s")
            if config.request_rate > 0:
                achieved = len(replayed) / bench_s if bench_s > 0 else 0
                print(f"  Rate:        {config.request_rate:g} req/s target, {achieved:.2f} req/s achieved")
                if rsum.get("rate_skew_avg_ms") is not None:
                    print(f"  Rate skew:   avg {rsum['rate_skew_avg_ms']:.1f}ms / max {rsum['rate_skew_max_ms']:.1f}ms")
        else:
            print(
                "\n  Real replay: trace has messages but no --endpoint/--model "
                "(simulation only). Pass both to also replay real requests."
            )
    else:
        print("\n  Real replay: trace has no messages (simulation only).")

    # Save results.
    result_dict = {
        "config": config.to_dict(),
        "summary": summary,
        "trace_stats": {
            "request_count": stats.request_count,
            "total_input_tokens": stats.total_input_tokens,
            "unique_blocks": stats.unique_blocks,
            "total_blocks": stats.total_blocks,
            "average_input_tokens": stats.average_input_tokens,
            "block_size": stats.block_size,
            "parse_errors": stats.parse_errors,
            "has_messages": stats.has_messages,
        },
        "timing": {"bench_time_s": round(bench_s, 3)} if replay_records else {"bench_time_s": 0.0},
    }
    if replay_records:
        result_dict["replay_results"] = replay_records
    write_result(config.output, result_dict)
    print(f"\n  Results:     {config.output}")

    # Generate Markdown report.
    md_path = config.output.rsplit(".", 1)[0] + ".md"
    generate_report(result_dict, output_path=md_path)
    print(f"  Report:      {md_path}")
    print(f"{'=' * 70}")

    # CI exit code: 2 when a real replay ran and every request failed.
    if replay_records and rsum.get("success_count", 0) == 0:
        sys.exit(EXIT_ALL_FAILED)
    sys.exit(EXIT_OK)
