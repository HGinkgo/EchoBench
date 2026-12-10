"""Report generation: verdicts, Markdown sections, table-row regressions, comparison.

Consolidates the former test_new_features.TestReport and test_report_regression
into one report-focused module with a single shared scenario fixture.
"""

from __future__ import annotations

import json
import os


def _scenario_result(num_users=2, ttft_p50=300.0, thru=45.0):
    return {
        "config": {"model": "test", "endpoint": "http://x", "backend": "vllm",
                   "num_users": num_users, "max_turns": 10,
                   "system_prefix_tokens": 1000, "user_prefix_tokens": 500,
                   "input_tokens_per_turn": 500, "output_tokens_per_turn": 100},
        "summary": {"mode": "scenario", "total_compactions": 0},
        "users": [
            {"user_id": i, "aggregate": {
                "ttft": {
                    "P50": ttft_p50 + i * 100, "avg": ttft_p50 + 50,
                    "min": ttft_p50, "max": ttft_p50 + 200, "N": 10,
                },
                "tpot": {"P50": 15.0},
                "e2e_latency": {"P50": 1500.0},
                "throughput_tok_s": thru - i * 5,
                "total_input_tokens": 10000, "total_output_tokens": 5000,
                "success_count": 10, "error_count": 0, "compaction_count": 0,
                "duration_s": 15.0,
            }}
            for i in range(num_users)
        ],
        "timing": {"setup_time_s": 2.0, "bench_time_s": 20.0},
    }


def _hitrate_result():
    return {
        "config": {"model": "t", "endpoint": "http://x", "backend": "vllm"},
        "summary": {"mode": "hitrate", "num_requests": 40,
                    "success_count": 40, "error_count": 0,
                    "target_hit_rate": 0.50, "measured_hit_rate": 0.499,
                    "ttft": {"P50": 149.0}, "e2e_latency": {"P50": 450.0},
                    "tpot": {"P50": 2.0}},
        "timing": {"setup_time_s": 1.0, "bench_time_s": 5.0},
    }


class TestVerdict:
    def test_verdict_good(self):
        from echobench.report import compute_verdict
        r = _scenario_result(ttft_p50=500.0, thru=45.0)
        v = compute_verdict(r)
        assert v["overall"] == "GOOD"
        assert v["ttft_grade"] == "GOOD"
        assert v["toks_grade"] == "GOOD"

    def test_verdict_marginal(self):
        from echobench.report import compute_verdict
        r = _scenario_result(ttft_p50=5000.0, thru=20.0)
        v = compute_verdict(r)
        assert v["overall"] == "MARGINAL"

    def test_verdict_poor(self):
        from echobench.report import compute_verdict
        r = _scenario_result(ttft_p50=25000.0, thru=3.0)
        v = compute_verdict(r)
        assert v["overall"] == "POOR"

    def test_generate_report_markdown(self):
        from echobench.report import generate_report
        r = _scenario_result()
        md = generate_report(r)
        assert "# EchoBench Benchmark Report" in md
        assert "Verdict" in md
        assert "## Summary" in md
        assert "## Methodology" in md

    def test_generate_report_to_file(self, tmp_path):
        from echobench.report import generate_report
        r = _scenario_result()
        path = str(tmp_path / "report.md")
        generate_report(r, output_path=path)
        assert os.path.exists(path)
        with open(path, encoding="utf-8") as f:
            md = f.read()
        assert "# EchoBench Benchmark Report" in md

    def test_generate_comparison(self):
        from echobench.report import generate_comparison
        r_a = _scenario_result(ttft_p50=300.0, thru=45.0)
        r_b = _scenario_result(ttft_p50=800.0, thru=25.0)
        md = generate_comparison(r_a, r_b, "Before", "After")
        assert "# EchoBench Comparison Report" in md
        assert "Before" in md
        assert "After" in md
        assert "Delta" in md

    def test_hitrate_verdict(self):
        from echobench.report import compute_verdict
        # measured 0.70 vs target 0.80: 0.70 >= 0.64 (=0.80*0.80) but < 0.76 (=0.80*0.95) → MARGINAL
        r = {
            "summary": {"mode": "hitrate", "target_hit_rate": 0.8, "measured_hit_rate": 0.70,
                        "ttft": {"P50": 500.0}},
            "config": {}, "timing": {},
        }
        v = compute_verdict(r)
        assert v["overall"] == "MARGINAL"
        assert v["measured_hit_rate"] == 0.70

    def test_load_result(self, tmp_path):
        from echobench.report import load_result
        r = _scenario_result()
        path = str(tmp_path / "result.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(r, f)
        loaded = load_result(path)
        assert loaded["summary"]["mode"] == "scenario"


class TestReportRows:
    def test_scenario_rows_complete(self):
        """Every scenario summary row keeps its trailing columns."""
        from echobench.report import generate_report
        md = generate_report(_scenario_result())
        # Only the Summary table's user rows.
        summary_section = md.split("## Summary")[1].split("## Per-user TTFT")[0]
        data_rows = [line for line in summary_section.splitlines()
                     if line.startswith("| 0 ") or line.startswith("| 1 ")]
        assert data_rows, "user rows missing"
        for row in data_rows:
            cells = [c.strip() for c in row.strip("|").split("|")]
            assert len(cells) == 10, f"row truncated: {row!r}"
            # E2E, tok/s, comp, succ, fail must all be present.
            assert "1500" in cells[5], f"E2E column missing: {row!r}"
            assert cells[6] == "45.0" or cells[6] == "40.0", f"tok/s missing: {row!r}"

    def test_scenario_report_does_not_infer_concurrency_from_user_ids(self):
        from echobench.report import generate_report

        md = generate_report(_scenario_result())

        assert "## Per-user TTFT (P50)" in md
        assert "User  0 |" in md
        assert "User  1 |" in md
        assert "Concurrency Scaling" not in md
        assert "Efficiency" not in md

    def test_scenario_ttft_not_labeled_replay(self):
        """Scenario reports must NOT contain 'Real replay TTFT' rows."""
        from echobench.report import generate_report
        md = generate_report(_scenario_result())
        assert "Real replay TTFT" not in md
        assert "real replay" not in md.lower()

    def test_verdict_single_ttft_row(self):
        """Exactly one TTFT row in the verdict section."""
        from echobench.report import generate_report
        md = generate_report(_scenario_result())
        verdict_section = md.split("## Key Findings")[0]
        ttft_rows = [line for line in verdict_section.splitlines() if "TTFT" in line]
        assert len(ttft_rows) == 1, f"expected 1 TTFT row, got {ttft_rows}"

    def test_hitrate_real_numbers(self):
        """Hitrate report shows the measured rate and percentiles."""
        from echobench.report import generate_report
        md = generate_report(_hitrate_result())
        assert "49.9%" in md  # measured hit rate
        assert "149ms" in md  # TTFT P50

    def test_trace_report_replay_row_labeled(self):
        """Trace reports DO label replay TTFT and don't duplicate it."""
        from echobench.report import generate_report
        result = {
            "config": {"model": "t", "endpoint": "http://x", "backend": "vllm"},
            "summary": {
                "mode": "trace", "hit_rate": 0.63, "ceiling": 0.63, "speedup": 2.7,
                "request_count": 10, "total_input_tokens": 1000,
                "unique_blocks": 20, "policy": "lru",
                "replay": {"success_count": 9, "error_count": 1,
                           "total_input_tokens": 800, "total_output_tokens": 900,
                           "ttft_p50_ms": 73.5, "ttft_p95_ms": 137.0,
                           "decode_tok_s": 113.7, "itl_p50_ms": 8.8},
            },
            "timing": {"setup_time_s": 0.1, "bench_time_s": 21.0},
        }
        md = generate_report(result)
        assert md.count("Real replay TTFT (P50)") == 1
        assert "74ms" in md  # _fmt_ms(73.5) rounds to 74ms

    def test_findings_no_ttft_duplication_trace(self):
        """Trace Key Findings must not duplicate the TTFT line."""
        from echobench.report import generate_report
        result = {
            "config": {"model": "t", "endpoint": "http://x", "backend": "vllm"},
            "summary": {"mode": "trace", "hit_rate": 0.5, "ceiling": 0.6,
                        "speedup": 2.0, "request_count": 5,
                        "replay": {"ttft_p50_ms": 80.0, "decode_tok_s": 100.0}},
            "timing": {"setup_time_s": 0.1, "bench_time_s": 5.0},
        }
        md = generate_report(result)
        findings = md.split("## Key Findings")[1].split("## Summary")[0]
        ttft_lines = [line for line in findings.splitlines() if "TTFT" in line]
        assert len(ttft_lines) == 1, f"duplicate TTFT findings: {ttft_lines}"

    def test_ascii_chart_uses_user_ids(self):
        """Per-user TTFT chart keeps the scenario user identifiers."""
        from echobench.report import generate_report
        md = generate_report(_scenario_result())
        assert "User  0 |" in md
        assert "User  1 |" in md


class TestCompareRows:
    def test_compare_hit_rate_row_wellformed(self):
        """Comparison Hit Rate row is always a well-formed 4-cell row."""
        from echobench.report import generate_comparison
        md = generate_comparison(_hitrate_result(), _scenario_result(), "A", "B")
        for line in md.splitlines():
            if line.startswith("| Hit Rate"):
                assert line.endswith("|")
                cells = [c.strip() for c in line.strip("|").split("|")]
                assert len(cells) == 4, f"malformed row: {line!r}"

    def test_compare_decode_fallback(self):
        """Trace replay decode falls back to decode_toks for comparison."""
        from echobench.report import generate_comparison
        trace_res = {
            "config": {"model": "t", "endpoint": "http://x", "backend": "vllm"},
            "summary": {"mode": "trace", "hit_rate": 0.5, "ceiling": 0.6,
                        "speedup": 2.0, "request_count": 5,
                        "replay": {"ttft_p50_ms": 80.0, "decode_tok_s": 100.0}},
            "timing": {"setup_time_s": 0.1, "bench_time_s": 5.0},
        }
        md = generate_comparison(_scenario_result(), trace_res, "scen", "trace")
        assert "100.0" in md  # trace replay decode surfaced
