"""The `bench` extra (evalscope[perf] / prettytable / tqdm) must be optional.

A pure record/replay install (`pip install echobench`) must import the CLI and
build record/replay configs without the heavy benchmark stack. We verify this in
a *fresh subprocess* with a meta-path finder that blocks the bench dependencies,
so already-cached modules in the test runner cannot mask a real top-level import.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1] / "src")

# Fresh interpreter: block bench deps BEFORE importing echobench, then exercise
# the record/replay import + parse/construct path. Also assert the bench-gated
# runner module genuinely fails to import (negative control for the blocker).
_PROBE = r"""
import sys

_BLOCKED = {"evalscope", "torch", "modelscope", "transformers", "prettytable", "tqdm"}

class _Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in _BLOCKED:
            raise ModuleNotFoundError(f"No module named {fullname!r} (blocked)", name=fullname)
        return None

sys.meta_path.insert(0, _Block())

# Core record/replay modules must import cleanly without the bench stack.
import echobench.cli as cli
import echobench.recorder  # noqa: F401
import echobench.player as player
import echobench.system_metrics  # noqa: F401
import echobench.report  # noqa: F401

# Parse + construct path for both core modes (no server started).
rec = cli.parse_args(["--mode", "record", "--endpoint", "http://127.0.0.1:1/v1",
                      "--proxy-port", "9099", "--recording", "/tmp/_eb_rec.jsonl"])
assert rec.mode == "record", rec.mode
rep = cli.parse_args(["--mode", "replay", "--recording", "/tmp/_eb_rec.jsonl",
                      "--endpoint", "http://127.0.0.1:1/v1", "--model", "m",
                      "--history-mode", "verbatim"])
assert rep.mode == "replay", rep.mode
assert hasattr(player, "ReplayPlayer")

# Negative control: the benchmark runner is bench-gated and must NOT import.
try:
    import echobench.runner  # noqa: F401
except ImportError:
    pass
else:
    raise AssertionError("echobench.runner imported without bench deps — blocker ineffective")

print("PROBE_OK")
"""


def test_record_replay_work_without_bench_extra():
    env = dict(os.environ)
    env["PYTHONPATH"] = _SRC + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, (
        f"record/replay import failed without bench deps:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "PROBE_OK" in proc.stdout
