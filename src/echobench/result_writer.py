"""JSON results, run history, and Markdown artifact writing."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger("echobench")


def write_result(output_path: str, result: dict) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, default=str)


def append_history(config, result: dict, setup_time_s: float, bench_time_s: float):
    """Append a queryable record to the JSONL history file (one line per run).

    Keeps the line compact: full config + summary + per-user aggregates, but
    NOT the full per-turn / timeline / metrics-sample arrays (those live in
    the ``--output`` file referenced by ``output_file``).
    """
    if not config.history:
        return
    import os
    from datetime import datetime

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "output_file": os.path.abspath(config.output),
        "config": result["config"],
        "summary": result["summary"],
        "timing": {"setup_time_s": setup_time_s, "bench_time_s": bench_time_s},
        # Per-user aggregates only (drop the heavy per-turn detail).
        "users": [
            {"user_id": u["user_id"], "aggregate": u["aggregate"]}
            for u in result.get("users", [])
        ],
    }
    try:
        out_dir = os.path.dirname(config.history)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        # Append mode — each run adds exactly one line.
        with open(config.history, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        logger.info("History appended to: %s", config.history)
    except OSError as e:
        logger.warning("Failed to append history to %s: %s", config.history, e)


def generate_markdown_report(config, result: dict):
    """Write a Markdown report alongside the JSON results."""
    try:
        from echobench.report import generate_report
        md_path = config.output.rsplit(".", 1)[0] + ".md"
        generate_report(result, output_path=md_path)
        logger.info("Markdown report saved to: %s", md_path)
    except Exception as e:
        logger.warning("Failed to generate Markdown report: %s", e)
