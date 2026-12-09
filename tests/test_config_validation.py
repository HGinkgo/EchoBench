"""Config validation for record/replay and failure-threshold guards."""

from __future__ import annotations


class TestConfigValidation:
    def test_record_requires_upstream(self):
        from echobench.config import BenchmarkConfig
        c = BenchmarkConfig(mode="record")
        problems = c.validate()
        assert any("upstream-endpoint" in p for p in problems)

    def test_replay_requires_recording(self):
        from echobench.config import BenchmarkConfig
        c = BenchmarkConfig(mode="replay", recording="")
        problems = c.validate()
        assert any("recording" in p for p in problems)

    def test_replay_valid(self):
        from echobench.config import BenchmarkConfig
        c = BenchmarkConfig(mode="replay", recording="test.jsonl",
                            endpoint="http://x", model="m")
        assert c.validate() == []

    def test_replay_invalid_history_mode(self):
        from echobench.config import BenchmarkConfig
        c = BenchmarkConfig(mode="replay", recording="test.jsonl",
                            endpoint="http://x", model="m", history_mode="invalid")
        problems = c.validate()
        assert any("history_mode" in p for p in problems)

    def test_max_consecutive_failures_negative(self):
        from echobench.config import BenchmarkConfig
        c = BenchmarkConfig(mode="scenario", endpoint="http://x", model="m",
                            max_consecutive_failures=-1)
        problems = c.validate()
        assert any("max_consecutive_failures" in p for p in problems)
