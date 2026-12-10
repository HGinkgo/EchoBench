"""Shared data models for trace loading, simulation, and request replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class TraceEntry:
    """One request in a trace."""

    index: int
    hash_ids: List[int]
    input_length: int
    block_size: int = 64
    messages: Optional[List[Dict]] = None
    user_id: Optional[int] = None


@dataclass
class TraceStats:
    """Summary statistics of a loaded trace."""

    request_count: int = 0
    total_input_tokens: int = 0
    unique_blocks: int = 0
    total_blocks: int = 0
    average_input_tokens: float = 0.0
    block_size: int = 64
    parse_errors: int = 0
    skipped_records: int = 0
    has_messages: bool = False
