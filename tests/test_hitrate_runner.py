"""Lifecycle tests for the independent hit-rate runner."""

from __future__ import annotations

import asyncio

from echobench.config import BenchmarkConfig
from echobench.hitrate_runner import HitRateRunner


def _runner(**config_values):
    config = BenchmarkConfig(
        endpoint="http://x/v1/chat/completions",
        model="m",
        mode="hitrate",
        **config_values,
    )
    return HitRateRunner(config, tokenizer_manager=object())


async def test_shutdown_cancels_pending_requests_and_keeps_completed_records():
    runner = _runner()
    completed = asyncio.Event()
    pending_started = asyncio.Event()

    async def complete_request():
        runner.records.append({"index": 0, "success": True})
        completed.set()

    async def pending_request():
        pending_started.set()
        await asyncio.Event().wait()

    request_batch = asyncio.create_task(
        runner._wait_for_requests([complete_request(), pending_request()])
    )
    await asyncio.gather(completed.wait(), pending_started.wait())

    runner.request_shutdown()
    await request_batch

    assert runner.records == [{"index": 0, "success": True}]
    assert runner._tasks == []


async def test_shutdown_does_not_cancel_the_task_requesting_it():
    runner = _runner()
    current_task = asyncio.current_task()
    sibling_started = asyncio.Event()

    async def sibling_request():
        sibling_started.set()
        await asyncio.Event().wait()

    sibling_task = asyncio.create_task(sibling_request())
    runner._tasks = [current_task, sibling_task]
    await sibling_started.wait()

    runner.request_shutdown()
    await asyncio.gather(sibling_task, return_exceptions=True)

    assert current_task.cancelling() == 0
    assert sibling_task.cancelled()


async def test_benchmark_runner_delegates_hitrate_mode(monkeypatch):
    from echobench import runner as runner_module

    config = BenchmarkConfig(
        endpoint="http://x/v1/chat/completions",
        model="m",
        mode="hitrate",
        hit_rate=0.5,
    )
    calls = []

    class FakeHitRateRunner:
        def __init__(self, runner_config, tokenizer_manager):
            calls.append(("init", runner_config, tokenizer_manager))

        async def run(self):
            calls.append(("run",))

    monkeypatch.setattr(runner_module, "HitRateRunner", FakeHitRateRunner)
    benchmark_runner = runner_module.BenchmarkRunner(config)
    monkeypatch.setattr(benchmark_runner, "_setup_signal_handler", lambda: None)
    monkeypatch.setattr(benchmark_runner, "_print_banner", lambda: None)

    await benchmark_runner.run()

    assert calls[0] == ("init", config, benchmark_runner.tokenizer_manager)
    assert calls[1] == ("run",)
