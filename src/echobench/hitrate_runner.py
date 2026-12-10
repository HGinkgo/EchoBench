"""Controlled prefix-cache benchmark with its own tasks and result state."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Dict, List

from tqdm import tqdm

from echobench.config import BenchmarkConfig
from echobench.result_writer import append_history, generate_markdown_report, write_result
from echobench.runner_common import _build_evalscope_client, _fmt_val, classify_error, preflight_check
from echobench.stats import percentiles as _percentiles
from echobench.system_metrics import SystemMetricsPoller, reset_prefix_cache
from echobench.tokenizer import TokenizerManager

logger = logging.getLogger("echobench")


class HitRateRunner:
    """Own the prefill/measure phases, request cancellation, and run artifacts."""

    def __init__(self, config: BenchmarkConfig, tokenizer_manager: TokenizerManager):
        self.config = config
        self.tokenizer_manager = tokenizer_manager
        self.records: List[Dict] = []
        self.system_poller = None
        self._api_plugin = None
        self._http_client = None
        self._metrics_start = None
        self._metrics_end = None
        self._prefix_cache_delta = None
        self._setup_start_time = 0.0
        self._bench_start_time = 0.0
        self._setup_time_s = 0.0
        self._prefix_len = config.prefix_len
        if self._prefix_len is None and config.hit_rate is not None:
            self._prefix_len = int(config.input_len * config.hit_rate)
        self._target = 0.0
        self._tasks: list[asyncio.Task] = []
        self._shutdown = False
        self._finalized = False
        self._pbar = None
        self._error_count = 0
        self._consecutive_failures = 0

    async def run(self):
        self._setup_start_time = time.monotonic()
        try:
            await self._execute()
        except (Exception, asyncio.CancelledError):
            if self._bench_start_time and not self._finalized:
                try:
                    await self.shutdown_and_save()
                except Exception:
                    logger.exception("Failed to save partial hit-rate results")
            raise
        finally:
            await self._close_resources()

    def request_shutdown(self):
        self._shutdown = True
        try:
            current_task = asyncio.current_task()
        except RuntimeError:
            current_task = None
        for task in self._tasks:
            if task is not current_task and not task.done():
                task.cancel()

    def has_all_failures(self) -> bool:
        return not any(record.get("success") for record in self.records)

    async def shutdown_and_save(self):
        self.request_shutdown()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._finalized:
            return
        if self.system_poller and self._metrics_start and self._metrics_end is None:
            self._metrics_end = await self.system_poller.snapshot()
        if self.system_poller:
            self._prefix_cache_delta = self.system_poller.compute_prefix_cache_delta(
                self._metrics_start, self._metrics_end
            )
        elapsed = time.monotonic() - self._bench_start_time if self._bench_start_time else 0.0
        setup = self._setup_time_s
        if not self._bench_start_time and self._setup_start_time:
            setup = time.monotonic() - self._setup_start_time
        await self._finalize_hitrate(self._prefix_len or 0, self._target, elapsed, setup)

    async def _close_resources(self):
        if self._pbar is not None:
            self._pbar.close()
            self._pbar = None
        if self.system_poller is not None:
            try:
                await self.system_poller.stop()
            except Exception:
                logger.exception("Failed to stop metrics polling")
        if self._http_client is not None:
            try:
                await self._http_client.client.close()
            except Exception:
                logger.exception("Failed to close the benchmark HTTP client")
            finally:
                self._http_client = None

    async def _wait_for_requests(self, coroutines):
        self._tasks = [asyncio.create_task(coroutine) for coroutine in coroutines]
        try:
            await asyncio.gather(*self._tasks)
        except asyncio.CancelledError:
            if not self._shutdown:
                raise
        finally:
            for task in self._tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self._tasks = []

    def _advance_progress(self, record: dict):
        if record.get("success"):
            self._consecutive_failures = 0
        else:
            self._error_count += 1
            self._consecutive_failures += 1
            if (self.config.max_consecutive_failures > 0
                    and self._consecutive_failures >= self.config.max_consecutive_failures):
                logger.error("Aborting after %d consecutive failures", self._consecutive_failures)
                self.request_shutdown()
        if self.config.verbose:
            logger.info(
                "Request %s success=%s TTFT=%s TPOT=%s",
                record.get("index"), record.get("success"),
                _fmt_val(record.get("ttft_ms"), "ms"),
                _fmt_val(record.get("tpot_ms"), "ms"),
            )
        elif self._pbar is not None:
            self._pbar.set_postfix_str(f"err={self._error_count}")
            self._pbar.update(1)

    async def _execute(self):
        """Controlled prefix-cache hit-rate test: prefill prefixes, then measure.

        Prompt shape per request: [shared prefix][3 boundary tokens][unique suffix].
        The prefill phase injects each distinct prefix into the KV cache (output_len=1);
        the measure phase fires all requests and records TTFT/TPOT/throughput. The
        actual hit rate is read from the server's Prometheus counters (start/end delta).
        """
        from echobench.hitrate import build_hitrate_requests

        # 1. Initialize tokenizer + EvalScope client + metrics poller (shared infra).
        _ = self.tokenizer_manager.tokenizer
        es_args = self.config.to_evalscope_args()
        es_args.parallel = es_args.parallel[0] if isinstance(es_args.parallel, list) else es_args.parallel
        es_args.number = es_args.number[0] if isinstance(es_args.number, list) else es_args.number
        es_args.max_tokens = self.config.output_len
        es_args.parallel = self.config.concurrency
        self._api_plugin, self._http_client, _ = _build_evalscope_client(
            es_args, self.config.concurrency, self.config.verbose
        )

        await preflight_check(self.config, self._api_plugin, self._http_client)

        # 2. Resolve prefix_len and build requests.
        prefix_len = self._prefix_len
        if prefix_len is None:
            raise RuntimeError("hitrate: specify either --prefix-len or --hit-rate (in [0,1)).")
        requests = await asyncio.to_thread(
            build_hitrate_requests,
            num_requests=self.config.num_requests,
            input_len=self.config.input_len,
            prefix_len=prefix_len,
            prefix_num=self.config.prefix_num,
            tokenizer_manager=self.tokenizer_manager,
            seed=self.config.seed,
        )
        if self._shutdown:
            return
        block_size = self.config.cache_block_size
        expected_hits = []
        first_by_prefix = set()
        use_prefilled_prefix = self.config.prefill and prefix_len > 0
        for request in requests:
            if use_prefilled_prefix:
                shared_tokens = request.shared_prefix_tokens
            else:
                shared_tokens = request.measure_common_prefix_tokens
            reusable_tokens = shared_tokens // block_size * block_size
            expected_hits.append(reusable_tokens)
            first_by_prefix.add(request.prefix_idx)
        expected_hit_tokens = sum(expected_hits)
        if not use_prefilled_prefix:
            expected_hit_tokens -= sum(
                min(
                    request.measure_common_prefix_tokens // block_size * block_size
                    for request in requests
                    if request.prefix_idx == prefix_idx
                )
                for prefix_idx in first_by_prefix
            )
        expected_input_tokens = sum(request.total_len for request in requests)
        target = expected_hit_tokens / expected_input_tokens if expected_input_tokens else 0.0
        self._target = target
        logger.info(
            "Hit-rate test: %d requests, input=%d, prefix=%d (block=%d, expected %.1f%%), "
            "%d distinct prefixes, output=%d, concurrency=%d",
            len(requests),
            self.config.input_len,
            prefix_len,
            block_size,
            target * 100,
            self.config.prefix_num,
            self.config.output_len,
            self.config.concurrency,
        )

        # 3. Optional cache reset (clean baseline).
        if self.config.reset_cache:
            await reset_prefix_cache(
                [self.config.endpoint, *self.config.metrics_endpoint], self.config.backend
            )

        # 4. Set up the metrics poller (created here so --metrics-samples covers
        #    the whole test). The START snapshot is taken AFTER prefill below so
        #    the prefill phase's cold queries don't dilute the measured hit rate.
        if self.config.metrics_endpoint:
            self.system_poller = SystemMetricsPoller(
                endpoint=self.config.metrics_endpoint,
                interval=self.config.metrics_interval,
                backend=self.config.backend,
            )
            if self.config.metrics_samples:
                await self.system_poller.start()

        setup_time = time.monotonic() - self._setup_start_time
        self._setup_time_s = setup_time
        logger.info("Setup complete in %.2fs — starting hit-rate test", setup_time)
        self._bench_start_time = time.monotonic()

        # 5. Prefill phase: inject each distinct prefix (output_len=1).
        #    prefix_len=0 (cold-cache baseline) has no prefix to inject.
        if self.config.prefill and prefix_len > 0:
            logger.info("Prefill: injecting %d distinct prefixes ...", self.config.prefix_num)
            await self._prefill_prefixes(requests)

        # 6. Start metrics snapshot — AFTER prefill so the delta reflects only
        #    the measure phase (prefill's cold queries would otherwise dilute
        #    the measured hit rate). Matches aisbench's per-stage snapshots.
        if self.system_poller and self.config.metrics_endpoint:
            self._metrics_start = await self.system_poller.snapshot()
            logger.info("Metrics start (post-prefill): %s", self._metrics_start)

        # 7. Measure phase: fire all requests, concurrency-limited.
        logger.info("Measure: sending %d requests ...", len(requests))
        if not self._shutdown:
            await self._measure_requests(requests)

        # 8. End metrics snapshot.
        if self.system_poller and self.config.metrics_endpoint:
            self._metrics_end = await self.system_poller.snapshot()
            logger.info("Metrics end: %s", self._metrics_end)

        # 8. Compute prefix-cache delta (reuses the scenario-mode logic).
        if self.system_poller:
            self._prefix_cache_delta = self.system_poller.compute_prefix_cache_delta(
                self._metrics_start, self._metrics_end
            )

        bench_time_s = time.monotonic() - self._bench_start_time
        # 9. Cleanup & save (hitrate-specific finalize).
        await self._finalize_hitrate(prefix_len, target, bench_time_s, setup_time)

    async def _prefill_prefixes(self, requests):
        """Send each distinct prefix once with output_len=1 to inject into cache."""
        seen = set()
        prefill_msgs = []
        for r in requests:
            if r.prefix_idx in seen:
                continue
            seen.add(r.prefix_idx)
            prefill_msgs.append(r.prefill_prompt)
        sem = asyncio.Semaphore(self.config.concurrency)

        async def _one(prompt: str):
            async with sem:
                if self._shutdown:
                    return
                body = self._api_plugin.build_request([{"role": "user", "content": prompt}])
                if body is None:
                    return
                # short output just to force prefill of the prompt into KV cache
                body = dict(body)
                body["max_tokens"] = 1
                try:
                    await self._http_client.post(body)
                except Exception as e:
                    logger.warning("Prefill request failed: %s", e)

        await self._wait_for_requests(_one(prompt) for prompt in prefill_msgs)

    async def _measure_requests(self, requests) -> List[Dict]:
        """Fire all measure-phase requests (pacing per --request-rate) and record metrics.

        Closed-loop (default, ``--request-rate 0``): ``--concurrency``
        in-flight requests; the next request starts as soon as one finishes.

        Open-loop (``--request-rate R``): requests are released on a Poisson
        process at R req/s with NO in-flight cap (benchmark_serving
        semantics); the concurrency semaphore is ignored. Each record carries
        ``rate_skew_ms`` = actual release time - scheduled slot.
        """
        sem = asyncio.Semaphore(self.config.concurrency)
        records = self.records
        limiter = None
        if self.config.request_rate > 0:
            from echobench.scheduler import PoissonRateLimiter

            limiter = PoissonRateLimiter(self.config.request_rate, seed=self.config.seed)
            logger.info(
                "Open-loop measure phase: %.4g req/s (Poisson, seed=%d) — concurrency cap ignored",
                self.config.request_rate,
                self.config.seed,
            )

        if not self.config.verbose:
            self._pbar = tqdm(
                total=len(requests),
                desc="HitRate",
                unit="req",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            )

        async def _one(r):
            skew = None
            if limiter is not None:
                slot = await limiter.acquire()
                skew = (time.monotonic() - slot) * 1000
            else:
                await sem.acquire()
            try:
                if self._shutdown:
                    return
                wall_start = time.monotonic()
                body = self._api_plugin.build_request([{"role": "user", "content": r.measure_prompt}])
                if body is None:
                    rec = {"index": r.index, "success": False, "error_type": "build_request_failed"}
                else:
                    bd = await self._http_client.post(body)
                    wall_end = time.monotonic()
                    rec = self._build_hitrate_record(r, bd, wall_start, wall_end)
                if skew is not None:
                    rec["rate_skew_ms"] = round(skew, 3)
                records.append(rec)
                self._advance_progress(rec)
            finally:
                if limiter is None:
                    sem.release()

        await self._wait_for_requests(_one(request) for request in requests)
        if self._pbar is not None:
            self._pbar.close()
            self._pbar = None
        return records

    def _build_hitrate_record(self, req, bd, wall_start, wall_end) -> dict:
        rec = {
            "index": req.index,
            "prefix_idx": req.prefix_idx,
            "success": bd.success,
            "input_tokens": req.total_len,
            "prefix_len": req.prefix_len,
            "shared_prefix_tokens": req.shared_prefix_tokens,
            "measure_common_prefix_tokens": req.measure_common_prefix_tokens,
            "wall_start_ts": round(wall_start - self._bench_start_time, 3),
            "wall_end_ts": round(wall_end - self._bench_start_time, 3),
        }
        if bd.success:
            # EvalScope only derives TPOT/ITL inside BenchmarkData.finalize(),
            # which its multi-turn runner invokes — the raw AioHttpClient.post()
            # path used here leaves them at 0.0. finalize() is idempotent.
            bd.finalize(self._api_plugin)
            rec["ttft_ms"] = bd.first_chunk_latency * 1000 if bd.first_chunk_latency is not None else None
            rec["e2e_latency_ms"] = bd.query_latency * 1000 if bd.query_latency is not None else None
            rec["tpot_ms"] = bd.time_per_output_token * 1000 if bd.time_per_output_token is not None else None
            rec["output_tokens"] = bd.completion_tokens
        else:
            rec["error"] = bd.error
            rec["error_type"] = classify_error(bd)
            rec["status_code"] = bd.status_code
        return rec

    async def _finalize_hitrate(self, prefix_len: int, target: float, bench_time_s: float, setup_time_s: float):
        """Save results + print the hit-rate summary (measured vs target)."""
        if self._finalized:
            return
        await self._close_resources()

        success = [r for r in self.records if r.get("success")]
        errors = [r for r in self.records if not r.get("success")]
        total_out = sum(r.get("output_tokens", 0) or 0 for r in success)
        total_in = sum(r.get("input_tokens", 0) or 0 for r in success)

        measured = None
        if self._prefix_cache_delta:
            measured = self._prefix_cache_delta.get("prefix_cache_token_hit_rate")

        summary = {
            "mode": "hitrate",
            "num_requests": len(self.records),
            "success_count": len(success),
            "error_count": len(errors),
            "input_len": self.config.input_len,
            "prefix_len": prefix_len,
            "target_hit_rate": target,
            "measured_hit_rate": measured,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "bench_time_s": round(bench_time_s, 3),
        }
        # percentiles
        for key, src in (("ttft", "ttft_ms"), ("e2e_latency", "e2e_latency_ms"), ("tpot", "tpot_ms")):
            vals = [r[src] for r in success if r.get(src) is not None]
            if vals:
                summary[key] = _percentiles(vals)
        # Open-loop pacing stats (only when --request-rate was set).
        if self.config.request_rate > 0:
            starts = [r["wall_start_ts"] for r in self.records if r.get("wall_start_ts") is not None]
            ends = [r["wall_end_ts"] for r in self.records if r.get("wall_end_ts") is not None]
            span = (max(ends) - min(starts)) if starts and ends else 0.0
            summary["request_rate_target"] = self.config.request_rate
            if span > 0:
                summary["request_rate_achieved"] = round(len(self.records) / span, 3)
            skew = [r["rate_skew_ms"] for r in self.records if r.get("rate_skew_ms") is not None]
            if skew:
                summary["rate_skew_ms"] = {
                    "avg": round(sum(skew) / len(skew), 3),
                    "max": round(max(skew), 3),
                }
        if self._prefix_cache_delta:
            summary["prefix_cache"] = self._prefix_cache_delta

        result = {
            "config": self.config.to_dict(),
            "summary": summary,
            "requests": self.records,
            "timing": {"setup_time_s": round(setup_time_s, 3), "bench_time_s": round(bench_time_s, 3)},
        }
        if self.system_poller:
            result["system_metrics"] = self.system_poller.get_samples()

        write_result(self.config.output, result)
        self._finalized = True
        append_history(self.config, result, setup_time_s, bench_time_s)
        generate_markdown_report(self.config, result)
        from echobench.hitrate_output import print_hitrate_summary

        print_hitrate_summary(
            config=self.config,
            records=self.records,
            prefix_cache_delta=self._prefix_cache_delta,
            summary=summary,
            bench_time_s=bench_time_s,
            setup_time_s=setup_time_s,
            target=target,
            measured=measured,
        )
        logger.info("Results saved to: %s", self.config.output)
