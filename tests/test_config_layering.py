"""Config layering: defaults < env vars < YAML < explicit CLI."""

from __future__ import annotations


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
        assert c.max_turns == 99  # from YAML, not overridden by CLI


class TestConfigLayering:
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
