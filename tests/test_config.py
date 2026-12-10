"""Tests for BenchmarkConfig parsing and serialization."""

from __future__ import annotations

import pytest

from echobench.config import BenchmarkConfig


class TestBenchmarkConfig:
    def test_defaults(self):
        cfg = BenchmarkConfig(endpoint="http://localhost:8000/v1/chat/completions", model="test")
        assert cfg.num_users == 1
        assert cfg.user_arrival == "burst"
        assert cfg.arrival_mode == "burst"
        assert cfg.arrival_param == 0.0
        assert cfg.max_turns == 100
        assert cfg.backend == "vllm"

    def test_burst_arrival(self):
        cfg = BenchmarkConfig(endpoint="http://x", model="m", user_arrival="burst")
        assert cfg.arrival_mode == "burst"
        assert cfg.arrival_param == 0.0

    def test_steady_arrival(self):
        cfg = BenchmarkConfig(endpoint="http://x", model="m", user_arrival="steady:2")
        assert cfg.arrival_mode == "steady"
        assert cfg.arrival_param == 2.0

    def test_poisson_arrival(self):
        cfg = BenchmarkConfig(endpoint="http://x", model="m", user_arrival="poisson:0.5")
        assert cfg.arrival_mode == "poisson"
        assert cfg.arrival_param == 0.5

    def test_invalid_arrival(self):
        with pytest.raises(ValueError, match="Invalid user_arrival"):
            BenchmarkConfig(endpoint="http://x", model="m", user_arrival="invalid")

    def test_invalid_arrival_no_colon(self):
        with pytest.raises(ValueError, match="Invalid user_arrival"):
            BenchmarkConfig(endpoint="http://x", model="m", user_arrival="steady")

    def test_steady_empty_param(self):
        with pytest.raises(ValueError, match="Invalid user_arrival"):
            BenchmarkConfig(endpoint="http://x", model="m", user_arrival="steady:")

    def test_steady_non_numeric(self):
        with pytest.raises(ValueError, match="Invalid user_arrival"):
            BenchmarkConfig(endpoint="http://x", model="m", user_arrival="steady:abc")

    def test_steady_negative(self):
        with pytest.raises(ValueError, match="steady arrival interval must be >= 0"):
            BenchmarkConfig(endpoint="http://x", model="m", user_arrival="steady:-1")

    def test_poisson_zero(self):
        # random.expovariate(0) would ZeroDivisionError — must be rejected up front.
        with pytest.raises(ValueError, match="poisson arrival lambda must be > 0"):
            BenchmarkConfig(endpoint="http://x", model="m", user_arrival="poisson:0")

    def test_poisson_negative(self):
        with pytest.raises(ValueError, match="poisson arrival lambda must be > 0"):
            BenchmarkConfig(endpoint="http://x", model="m", user_arrival="poisson:-0.5")

    def test_tokenizer_defaults_to_model(self):
        cfg = BenchmarkConfig(endpoint="http://x", model="qwen3-32b", tokenizer="")
        assert cfg.tokenizer == "qwen3-32b"

    def test_tokenizer_explicit(self):
        cfg = BenchmarkConfig(endpoint="http://x", model="m", tokenizer="custom-tokenizer")
        assert cfg.tokenizer == "custom-tokenizer"

    def test_to_dict(self):
        cfg = BenchmarkConfig(endpoint="http://x", model="m")
        d = cfg.to_dict()
        assert d["endpoint"] == "http://x"
        assert d["model"] == "m"
        assert "num_users" in d

    def test_validate_ok_defaults(self):
        cfg = BenchmarkConfig(endpoint="http://x", model="m")
        assert cfg.validate() == []
        assert cfg.metrics_samples is False  # periodic polling is opt-in

    def test_validate_base_exceeds_window(self):
        cfg = BenchmarkConfig(
            endpoint="http://x", model="m",
            system_prefix_tokens=50000, user_prefix_tokens=50000,
            input_tokens_per_turn=5000, max_context_tokens=100000,
        )
        problems = cfg.validate()
        assert any("Base context" in p and "overflow" in p for p in problems)

    def test_validate_bad_increment_and_counts(self):
        cfg = BenchmarkConfig(
            endpoint="http://x", model="m",
            compaction_prefix_increment=0, num_users=0, max_turns=0,
        )
        problems = cfg.validate()
        assert any("compaction_prefix_increment" in p for p in problems)
        assert any("num_users" in p for p in problems)
        assert any("max_turns" in p for p in problems)


class TestEnvConfig:
    def test_env_var_loading(self, monkeypatch):
        monkeypatch.setenv("ECHOBENCH_ENDPOINT", "http://from-env")
        monkeypatch.setenv("ECHOBENCH_MAX_TURNS", "42")
        monkeypatch.setenv("ECHOBENCH_VERBOSE", "true")
        from echobench.config import load_env_config
        env = load_env_config()
        assert env.get("endpoint") == "http://from-env"
        assert env.get("max_turns") == 42
        assert env.get("verbose") is True

    def test_build_config_env_override(self, monkeypatch):
        monkeypatch.setenv("ECHOBENCH_ENDPOINT", "http://env-endpoint")
        from echobench.config import build_config
        c = build_config({"mode": "scenario"})
        assert c.endpoint == "http://env-endpoint"

    def test_build_config_cli_overrides_env(self, monkeypatch):
        monkeypatch.setenv("ECHOBENCH_ENDPOINT", "http://env-endpoint")
        from echobench.config import build_config
        c = build_config({"mode": "scenario", "endpoint": "http://cli-endpoint"})
        assert c.endpoint == "http://cli-endpoint"

    def test_build_config_yaml(self, tmp_path):
        yaml_content = "mode: scenario\nendpoint: http://yaml-endpoint\nmax_turns: 99\n"
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text(yaml_content)
        from echobench.config import build_config
        c = build_config({}, yaml_path=str(yaml_path))
        assert c.endpoint == "http://yaml-endpoint"
        assert c.max_turns == 99

    def test_build_config_cli_overrides_yaml(self, tmp_path):
        yaml_content = "endpoint: http://yaml-endpoint\nmax_turns: 99\n"
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text(yaml_content)
        from echobench.config import build_config
        c = build_config({"endpoint": "http://cli-endpoint"}, yaml_path=str(yaml_path))
        assert c.endpoint == "http://cli-endpoint"
        assert c.max_turns == 99

class TestConfigLayering:
    def test_env_overrides_yaml(self, monkeypatch, tmp_path):
        y = tmp_path / "c.yaml"
        y.write_text("endpoint: http://yaml-endpoint\nmax-turns: 12\n")
        monkeypatch.setenv("ECHOBENCH_ENDPOINT", "http://env-endpoint")
        from echobench.config import build_config
        config = build_config({}, yaml_path=str(y))
        assert config.endpoint == "http://env-endpoint"
        assert config.max_turns == 12

    def test_env_overrides_non_none_defaults(self, monkeypatch):
        monkeypatch.setenv("ECHOBENCH_MODE", "hitrate")
        monkeypatch.setenv("ECHOBENCH_MAX_TURNS", "42")
        from echobench.config import build_config
        c = build_config({})
        assert c.mode == "hitrate"
        assert c.max_turns == 42

    def test_cli_explicit_beats_env(self, monkeypatch):
        monkeypatch.setenv("ECHOBENCH_MODE", "hitrate")
        from echobench.config import build_config
        c = build_config({"mode": "scenario"})
        assert c.mode == "scenario"

    def test_yaml_hyphen_keys_normalized(self, tmp_path):
        y = tmp_path / "c.yaml"
        y.write_text("max-turns: 77\ncontext-profile: long\n")
        from echobench.config import build_config
        c = build_config({}, yaml_path=str(y))
        assert c.max_turns == 77
        assert c.context_profile == "long"

    def test_yaml_unknown_key_warns(self, tmp_path):
        y = tmp_path / "c.yaml"
        y.write_text("num_requsts: 9\nmode: scenario\n")
        from echobench.config import build_config
        c = build_config({}, yaml_path=str(y))
        assert c.num_requests == 100  # unknown key ignored, defaults intact

    def test_env_optional_float_coercion(self, monkeypatch):
        monkeypatch.setenv("ECHOBENCH_HIT_RATE", "0.5")
        from echobench.config import build_config
        c = build_config({})
        assert c.hit_rate == 0.5
        assert isinstance(c.hit_rate, float)

    def test_config_serialization_redacts_api_key(self):
        from echobench.config import BenchmarkConfig
        config = BenchmarkConfig(endpoint="http://x", model="m", api_key="secret")
        assert config.to_dict()["api_key"] == "***"
        assert config.to_dict(redact_secrets=False)["api_key"] == "secret"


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

    def test_replay_requires_endpoint_and_model(self):
        from echobench.config import BenchmarkConfig
        c = BenchmarkConfig(mode="replay", recording="test.jsonl")
        problems = c.validate()
        assert any("--endpoint" in p for p in problems)
        assert any("--model" in p for p in problems)

    def test_replay_valid(self):
        from echobench.config import BenchmarkConfig
        c = BenchmarkConfig(mode="replay", recording="test.jsonl",
                            endpoint="http://x", model="m")
        assert c.validate() == []

    def test_replay_requires_positive_concurrency(self):
        from echobench.config import BenchmarkConfig
        c = BenchmarkConfig(mode="replay", recording="test.jsonl",
                            endpoint="http://x", model="m", concurrency=0)
        assert any("concurrency must be >= 1" in p for p in c.validate())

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
