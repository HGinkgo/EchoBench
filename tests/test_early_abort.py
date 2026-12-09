"""Early-abort tracking and the all-failures CI exit-code guard."""

from __future__ import annotations


class TestEarlyAbort:
    def test_consecutive_failures_reset_on_success(self):
        from echobench.config import BenchmarkConfig
        from echobench.runner import BenchmarkRunner
        c = BenchmarkConfig(mode="scenario", endpoint="http://x", model="m",
                            max_consecutive_failures=3)
        runner = BenchmarkRunner(c)
        assert runner._consecutive_failures == 0
        # Simulate failures
        runner._advance_progress({"success": False})
        assert runner._consecutive_failures == 1
        runner._advance_progress({"success": False})
        assert runner._consecutive_failures == 2
        # Success resets
        runner._advance_progress({"success": True})
        assert runner._consecutive_failures == 0

    def test_abort_triggers_at_threshold(self):
        from echobench.config import BenchmarkConfig
        from echobench.runner import BenchmarkRunner
        c = BenchmarkConfig(mode="scenario", endpoint="http://x", model="m",
                            max_consecutive_failures=3)
        runner = BenchmarkRunner(c)
        runner._advance_progress({"success": False})
        runner._advance_progress({"success": False})
        assert not runner._shutdown
        runner._advance_progress({"success": False})
        assert runner._shutdown
        assert runner._abort_event.is_set()

    def test_abort_disabled_by_default(self):
        from echobench.config import BenchmarkConfig
        from echobench.runner import BenchmarkRunner
        c = BenchmarkConfig(mode="scenario", endpoint="http://x", model="m")
        runner = BenchmarkRunner(c)
        for _ in range(100):
            runner._advance_progress({"success": False})
        assert not runner._shutdown  # no abort without threshold


class TestHasAllFailures:
    def test_all_failures_true(self):
        from echobench.config import BenchmarkConfig
        from echobench.runner import BenchmarkRunner
        c = BenchmarkConfig(mode="scenario", endpoint="http://x", model="m")
        runner = BenchmarkRunner(c)
        runner._turn_records = [{"success": False}, {"success": False}]
        assert runner._has_all_failures()

    def test_mixed_failures_false(self):
        from echobench.config import BenchmarkConfig
        from echobench.runner import BenchmarkRunner
        c = BenchmarkConfig(mode="scenario", endpoint="http://x", model="m")
        runner = BenchmarkRunner(c)
        runner._turn_records = [{"success": True}, {"success": False}]
        assert not runner._has_all_failures()

    def test_empty_records_true(self):
        from echobench.config import BenchmarkConfig
        from echobench.runner import BenchmarkRunner
        c = BenchmarkConfig(mode="scenario", endpoint="http://x", model="m")
        runner = BenchmarkRunner(c)
        assert runner._has_all_failures()
