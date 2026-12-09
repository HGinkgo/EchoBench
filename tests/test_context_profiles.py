"""Context-size profiles and named benchmark suites (context_profiles + config)."""

from __future__ import annotations

import pytest


class TestContextProfiles:
    def test_get_profile(self):
        from echobench.context_profiles import get_profile
        p = get_profile("medium")
        assert p["system_prefix_tokens"] == 28000
        assert p["user_prefix_tokens"] == 10000
        assert p["input_tokens_per_turn"] == 5000

    def test_get_profile_case_insensitive(self):
        from echobench.context_profiles import get_profile
        assert get_profile("FRESH")["system_prefix_tokens"] == 4000
        assert get_profile("Long")["system_prefix_tokens"] == 50000

    def test_get_profile_unknown(self):
        from echobench.context_profiles import get_profile
        with pytest.raises(ValueError, match="Unknown context profile"):
            get_profile("nonexistent")

    def test_get_profile_returns_copy(self):
        from echobench.context_profiles import get_profile
        p1 = get_profile("short")
        p1["system_prefix_tokens"] = 999
        p2 = get_profile("short")
        assert p2["system_prefix_tokens"] == 14000

    def test_resolve_suite_quick(self):
        from echobench.context_profiles import resolve_suite
        scenarios = resolve_suite("quick")
        assert len(scenarios) == 3  # users [1,4,8] × 1 profile
        for num_users, profile_name, tokens in scenarios:
            assert profile_name == "fresh"
            assert num_users in (1, 4, 8)

    def test_resolve_suite_full_filtered(self):
        from echobench.context_profiles import resolve_suite
        # With a 50K window, long/full/xl/xxl should be skipped.
        scenarios = resolve_suite("full", model_context_length=50000)
        for _, name, tokens in scenarios:
            total = tokens["system_prefix_tokens"] + tokens["user_prefix_tokens"] + tokens["input_tokens_per_turn"]
            assert total < 50000

    def test_list_profiles_ordered(self):
        from echobench.context_profiles import PROFILE_ORDER, list_profiles
        assert list_profiles() == PROFILE_ORDER

    def test_list_suites(self):
        from echobench.context_profiles import SUITES, list_suites
        assert set(list_suites()) == set(SUITES.keys())


class TestConfigProfiles:
    def test_profile_overrides_tokens(self):
        from echobench.config import BenchmarkConfig
        c = BenchmarkConfig(mode="scenario", context_profile="long",
                            endpoint="http://x", model="m")
        assert c.system_prefix_tokens == 50000
        assert c.user_prefix_tokens == 18000
        assert c.input_tokens_per_turn == 7000

    def test_no_profile_uses_defaults(self):
        from echobench.config import BenchmarkConfig
        c = BenchmarkConfig(mode="scenario", endpoint="http://x", model="m")
        assert c.system_prefix_tokens == 15000  # default
