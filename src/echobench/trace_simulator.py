"""Block-level KV-cache prefix simulation for kvcache.ai JSONL traces.

The simulator computes hit rate, cache-capacity ceilings, ideal prefill
speedup, and budget sweeps without contacting an inference endpoint. Trace
entries may also contain messages for real-request testing through
:mod:`echobench.trace_replay`.

The trace format is compatible with kvcache.ai's hit-rate simulator:

    {"block_size": 64, "hash_ids": [2001, 2002], "input_length": 128}
    {"block_size": 64, "hash_ids": [2003, 2004], "input_length": 128}

Optionally, a ``messages`` field can be included for real-request replay:

    {"hash_ids": [2001], "input_length": 64, "messages": [{"role": "user", "content": "..."}]}

Inspired by:
- kvcache.ai/tools/kv-cache-hit-rate-simulator
- kvcache.ai/blog/calculate-kvcache-cache-budge (budget sweep methodology)
- inferencex.semianalysis.com/agentx (agentic trace characterization)
"""

from __future__ import annotations

import gzip
import json
import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from echobench.trace_models import TraceEntry, TraceStats

logger = logging.getLogger("echobench")


def _open_text(path: str | Path) -> Any:
    """Open a text file, supporting .gz compression and stdin."""
    import sys
    if str(path) == "-":
        return sys.stdin
    path = Path(path)
    if str(path).endswith(".gz"):
        # utf-8-sig: tolerate BOMs in traces produced by Windows tools.
        return gzip.open(path, "rt", encoding="utf-8-sig", errors="replace")
    return path.open("r", encoding="utf-8-sig", errors="replace")


class _Interner:
    """Map hash_id values (int or str) to dense internal integers."""

    def __init__(self) -> None:
        self._ids: Dict[str, int] = {}

    def intern(self, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError("hash_ids must be integers or strings, not booleans")
        if isinstance(value, int):
            key = str(value)
        elif isinstance(value, str):
            key = value
        else:
            raise ValueError("hash_ids must be integers or strings")
        existing = self._ids.get(key)
        if existing is not None:
            return existing
        assigned = len(self._ids)
        self._ids[key] = assigned
        return assigned

    def __len__(self) -> int:
        return len(self._ids)


def load_trace(path: str, block_size: int = 64,
               max_records: int = 0) -> Tuple[List[TraceEntry], TraceStats]:
    """Load a JSONL trace file in kvcache.ai format.

    Each line:
        {"hash_ids": [int, ...], "input_length": int, "block_size": int?, "messages": [...]?}

    Returns (entries, stats).
    """
    interner = _Interner()
    entries: List[TraceEntry] = []
    stats = TraceStats(block_size=block_size)
    fallback_bs = block_size

    with _open_text(path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                stats.parse_errors += 1
                continue

            raw_ids = obj.get("hash_ids")
            if not raw_ids or not isinstance(raw_ids, list):
                stats.parse_errors += 1
                continue

            input_length = obj.get("input_length", 0)
            if not isinstance(input_length, int) or input_length <= 0:
                stats.parse_errors += 1
                continue

            entry_bs = obj.get("block_size", fallback_bs)
            if not isinstance(entry_bs, int) or entry_bs <= 0:
                entry_bs = fallback_bs

            # Intern hash_ids to dense integers.
            interned = [interner.intern(hid) for hid in raw_ids]

            messages = obj.get("messages")

            # Session/user id for session-aware concurrency ("user_id",
            # "session_id", or "concurrent_id" — kvcache.ai's simulator
            # supports concurrent users the same way).
            raw_uid = obj.get("user_id", obj.get("session_id", obj.get("concurrent_id")))
            user_id = None
            if raw_uid is not None:
                try:
                    user_id = int(raw_uid)
                except (ValueError, TypeError):
                    user_id = hash(str(raw_uid)) & 0x7FFFFFFF

            entries.append(TraceEntry(
                index=stats.request_count,
                hash_ids=interned,
                input_length=input_length,
                block_size=entry_bs,
                messages=messages,
                user_id=user_id,
            ))
            stats.request_count += 1
            stats.total_input_tokens += input_length
            stats.total_blocks += len(interned)
            if messages:
                stats.has_messages = True

            if max_records > 0 and stats.request_count >= max_records:
                break

    stats.unique_blocks = len(interner)
    stats.average_input_tokens = (stats.total_input_tokens / stats.request_count
                                   if stats.request_count else 0.0)
    if stats.parse_errors:
        logger.warning("Trace parse: %d errors, %d valid records",
                       stats.parse_errors, stats.request_count)
    return entries, stats


# ── Prefix cache simulator ────────────────────────────────────────────────────

@dataclass
class CacheResult:
    """Result of simulating one trace through the cache."""
    hit_tokens: int = 0
    miss_tokens: int = 0
    total_tokens: int = 0
    hit_rate: float = 0.0
    ceiling: float = 0.0       # max possible hit rate (unlimited budget)
    speedup: float = 1.0       # 1 / (1 - hit_rate)
    evictions: int = 0
    cache_blocks: int = 0      # final block count
    cache_tokens: int = 0      # final token count (blocks × avg block_size)
    budget_tokens: int = 0     # configured budget
    policy: str = "lru"


class PrefixCacheSim:
    """Block-level prefix cache simulator with LRU or FIFO eviction.

    Models a prefix cache (like vLLM's radix tree) at the block granularity.
    Each cached block is identified by its hash_id and stores ``block_size``
    tokens. The cache has a token budget; when exceeded, blocks are evicted
    according to the policy.

    - **LRU**: evicts the least-recently-accessed block with ref_count == 0.
      Accessing a block (hit) updates its position. This approximates vLLM's
      radix-tree leaf-node eviction.
    - **FIFO**: evicts the oldest-inserted block with ref_count == 0.
    """

    def __init__(self, budget_tokens: int, policy: str = "lru", block_size: int = 64):
        self.budget_tokens = budget_tokens
        self.policy = policy.lower()
        self.block_size = block_size
        # Cached blocks: hash_id → (token_count, ref_count)
        self._cache: Dict[int, Tuple[int, int]] = {}
        # LRU/FIFO ordering: deque of hash_ids (most-recent at right for LRU).
        self._order: deque = deque()
        self._hit_tokens = 0
        self._miss_tokens = 0
        self._evictions = 0

    @property
    def cache_tokens(self) -> int:
        return sum(tc for tc, _ in self._cache.values())

    @property
    def cache_blocks(self) -> int:
        return len(self._cache)

    def _touch(self, hid: int):
        """Move hid to the most-recently-used position."""
        try:
            self._order.remove(hid)
        except ValueError:
            pass
        self._order.append(hid)

    def _evict_one(self):
        """Evict one block according to the policy."""
        # Find the first evictable block (ref_count == 0).
        for _ in range(len(self._order)):
            if self.policy == "fifo":
                candidate = self._order[0]  # oldest
            else:
                candidate = self._order[0]  # least recently used (leftmost)
            # Check ref_count.
            entry = self._cache.get(candidate)
            if entry is None:
                self._order.popleft()
                continue
            tc, rc = entry
            if rc > 0:
                # Can't evict — move to end and try next.
                self._order.rotate(-1)
                continue
            # Evict it.
            del self._cache[candidate]
            self._order.popleft()
            self._evictions += 1
            return
        # All blocks have ref_count > 0 — can't evict (shouldn't happen normally).
        logger.warning("Cannot evict: all %d blocks have ref_count > 0", len(self._cache))

    def _ensure_budget(self):
        """Evict blocks until cache fits within the budget."""
        while self.cache_tokens > self.budget_tokens and self._cache:
            self._evict_one()

    def _block_tokens(self, entry: TraceEntry, index: int) -> int:
        """Estimate tokens for the block at position ``index`` of the request.

        In kvcache.ai traces, ``hash_ids[i]`` is the identifier of the i-th
        prefix block — the position is the array index, not the hash value.
        Following their ``block_tokens()``: the first blocks carry a full
        block_size and the final partial block carries the remainder.
        """
        bs = entry.block_size or self.block_size
        input_length = entry.input_length
        if input_length <= 0:
            return bs
        remaining = input_length - index * bs
        if remaining <= 0:
            return 1
        return max(1, min(bs, remaining))

    def lookup(self, entry: TraceEntry):
        """Process one trace entry: look up its blocks, add misses, evict if needed."""
        prefix_missed = False
        for i, hid in enumerate(entry.hash_ids):
            if not prefix_missed and hid in self._cache:
                # Cache hit.
                tc, rc = self._cache[hid]
                self._cache[hid] = (tc, rc + 1)
                self._hit_tokens += tc
                if self.policy == "lru":
                    self._touch(hid)
            else:
                # A prefix cache can only reuse a contiguous prefix. Once a
                # block misses, later blocks are computed for this request
                # even when an identical hash happens to be resident.
                token_count = self._block_tokens(entry, i)
                prefix_missed = True
                if hid not in self._cache:
                    self._cache[hid] = (token_count, 1)
                    self._order.append(hid)
                else:
                    tc, rc = self._cache[hid]
                    self._cache[hid] = (tc, rc + 1)
                self._miss_tokens += token_count

        # Decrement ref_counts for all blocks in this entry (they were
        # incremented during lookup; the "reference" is only for the duration
        # of this request, matching prefix-cache semantics where blocks stay
        # resident after the request completes).
        for hid in entry.hash_ids:
            if hid in self._cache:
                tc, rc = self._cache[hid]
                self._cache[hid] = (tc, max(0, rc - 1))

        self._ensure_budget()

    def result(self) -> CacheResult:
        total = self._hit_tokens + self._miss_tokens
        hit_rate = self._hit_tokens / total if total > 0 else 0.0
        speedup = 1.0 / (1.0 - hit_rate) if hit_rate < 1.0 else float("inf")
        return CacheResult(
            hit_tokens=self._hit_tokens,
            miss_tokens=self._miss_tokens,
            total_tokens=total,
            hit_rate=hit_rate,
            speedup=speedup,
            evictions=self._evictions,
            cache_blocks=self.cache_blocks,
            cache_tokens=self.cache_tokens,
            budget_tokens=self.budget_tokens,
            policy=self.policy,
        )


# ── Ceiling calculation (unlimited budget) ────────────────────────────────────

def compute_ceiling(entries: List[TraceEntry], block_size: int = 64) -> float:
    """Compute the theoretical maximum hit rate with unlimited cache budget.

    This is the hit rate if every block ever seen is still resident.
    """
    sim = PrefixCacheSim(budget_tokens=10**18, policy="lru", block_size=block_size)
    for entry in entries:
        sim.lookup(entry)
    return sim.result().hit_rate


# ── Simulation runner ────────────────────────────────────────────────────────

def simulate_trace(
    entries: List[TraceEntry],
    budget_tokens: int,
    policy: str = "lru",
    block_size: int = 64,
) -> CacheResult:
    """Run one simulation: replay the trace through a prefix cache.

    Args:
        entries: list of trace entries (from load_trace).
        budget_tokens: maximum cache capacity in tokens (0 = unlimited).
        policy: "lru" or "fifo".
        block_size: default block size (overridden per-entry if set).

    Returns a CacheResult with hit rate, speedup, and eviction stats.
    """
    if budget_tokens <= 0:
        budget_tokens = 10**18  # effectively unlimited

    sim = PrefixCacheSim(budget_tokens=budget_tokens, policy=policy, block_size=block_size)
    for entry in entries:
        sim.lookup(entry)

    result = sim.result()
    result.ceiling = compute_ceiling(entries, block_size)
    return result


# ── Budget sweep ──────────────────────────────────────────────────────────────

@dataclass
class BudgetSweepResult:
    """Hit rate at multiple budget levels."""
    levels: List[Dict] = field(default_factory=list)  # [{budget_tokens, hit_rate, speedup, evictions}]
    ceiling: float = 0.0
    inflection_budget: int = 0    # budget at the inflection point
    inflection_hit_rate: float = 0.0
    policy: str = "lru"


def budget_sweep(
    entries: List[TraceEntry],
    budget_levels: Sequence[int],
    policy: str = "lru",
    block_size: int = 64,
) -> BudgetSweepResult:
    """Run the simulation at multiple budget levels and find the inflection point.

    The inflection point is where the marginal speedup gain drops below 50%
    of the previous step's gain — the "diminishing returns" threshold from
    the kvcache.ai budget calculation methodology.

    Args:
        entries: trace entries.
        budget_levels: list of budget sizes in tokens (sorted ascending).
        policy: eviction policy.
        block_size: default block size.

    Returns a BudgetSweepResult with per-level stats and the inflection point.
    """
    result = BudgetSweepResult(policy=policy)
    result.ceiling = compute_ceiling(entries, block_size)

    prev_speedup = 1.0
    prev_gain = 0.0

    for budget in sorted(budget_levels):
        sim_result = simulate_trace(entries, budget, policy, block_size)
        level = {
            "budget_tokens": budget,
            "budget_gb": budget * 2 / (1024**3),  # rough: 2 bytes/token per layer
            "hit_rate": sim_result.hit_rate,
            "speedup": sim_result.speedup,
            "evictions": sim_result.evictions,
            "cache_blocks": sim_result.cache_blocks,
        }
        result.levels.append(level)

        gain = sim_result.speedup - prev_speedup
        # Inflection: first level where marginal gain < 50% of the previous gain.
        if (prev_gain > 0 and gain < prev_gain * 0.5
                and result.inflection_budget == 0):
            result.inflection_budget = budget
            result.inflection_hit_rate = sim_result.hit_rate
        prev_speedup = sim_result.speedup
        prev_gain = gain

    # If no inflection found, use the last level with meaningful gain.
    if result.inflection_budget == 0 and result.levels:
        result.inflection_budget = result.levels[-1]["budget_tokens"]
        result.inflection_hit_rate = result.levels[-1]["hit_rate"]

    return result


def default_budget_levels(total_tokens: int, block_size: int = 64) -> List[int]:
    """Generate a reasonable set of budget levels for a sweep.

    Creates a geometric series from 1 block up to the total unique blocks,
    covering the interesting range of the hit-rate-vs-budget curve.
    """
    if total_tokens <= 0:
        return [64, 640, 6400, 64000, 640000, 6400000]
    max_blocks = max(1, total_tokens // block_size)
    levels = []
    n = 1
    while n <= max_blocks:
        levels.append(n * block_size)
        n = max(n + 1, int(n * 1.5))
    if levels[-1] < total_tokens:
        levels.append(total_tokens)
    return levels


# ── Summary & formatting ──────────────────────────────────────────────────────

def summarize_simulation(
    entries: List[TraceEntry],
    stats: TraceStats,
    result: CacheResult,
    sweep: Optional[BudgetSweepResult] = None,
) -> Dict:
    """Build a summary dict for JSON output and report generation."""
    summary: Dict[str, Any] = {
        "mode": "trace",
        "request_count": stats.request_count,
        "total_input_tokens": stats.total_input_tokens,
        "unique_blocks": stats.unique_blocks,
        "total_blocks": stats.total_blocks,
        "average_input_tokens": round(stats.average_input_tokens, 1),
        "block_size": stats.block_size,
        "hit_rate": result.hit_rate,
        "ceiling": result.ceiling,
        "speedup": result.speedup if result.speedup != float("inf") else 999.0,
        "hit_tokens": result.hit_tokens,
        "miss_tokens": result.miss_tokens,
        "evictions": result.evictions,
        "cache_blocks": result.cache_blocks,
        "budget_tokens": result.budget_tokens,
        "policy": result.policy,
    }
    if sweep:
        summary["ceiling_hit_rate"] = sweep.ceiling
        summary["inflection_budget_tokens"] = sweep.inflection_budget
        summary["inflection_hit_rate"] = sweep.inflection_hit_rate
        summary["budget_sweep"] = sweep.levels
    return summary


# Replay helpers remain available lazily for callers using the historical
# trace_simulator import path. The simulation path does not load ReplayPlayer.
_REPLAY_EXPORTS = {
    "ReplayPlayer",
    "ReplayResult",
    "TraceReplayResult",
    "clamp_replay_max_tokens",
    "replay_summary",
    "replay_trace_requests",
    "summarize_replay",
}


def __getattr__(name: str):
    if name not in _REPLAY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from echobench import trace_replay

    return getattr(trace_replay, name)
