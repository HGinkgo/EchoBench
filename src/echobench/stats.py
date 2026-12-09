"""Shared percentile helpers — single source of truth.

The linear-interpolation algorithm previously lived in three copies
(player.percentile, report._percentile, runner._percentile). They differed only
in what they return for an empty sample, so the canonical function takes an
``empty`` argument and callers pick their own convention.
"""

from __future__ import annotations

import statistics
from typing import List, Optional


def percentile(vals: List[float], q: float, empty: Optional[float] = None) -> Optional[float]:
    """Linear-interpolated percentile (q in [0,1]); ``empty`` for empty input.

    Matches numpy's default 'linear' method: returns the single value when
    N==1, interpolates between adjacent samples otherwise, never indexes out of
    range.
    """
    if not vals:
        return empty
    s = sorted(vals)
    n = len(s)
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def percentiles(values: List[float]) -> dict:
    """Compute avg, min, P25/P50/P75/P90/P99, max, N from a list of values."""
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    return {
        "avg": statistics.mean(s),
        "min": s[0],
        "P25": percentile(values, 0.25),
        "P50": percentile(values, 0.50),
        "P75": percentile(values, 0.75),
        "P90": percentile(values, 0.90),
        "P99": percentile(values, 0.99),
        "max": s[-1],
        "N": n,
    }
