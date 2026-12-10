"""Summary statistics and terminal report for recorded sessions."""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, List, Optional

logger = logging.getLogger("echobench")


def summarize_recording(entries: List[Dict]) -> Dict:
    """Summary statistics over recorded entries (same shape as replay's).

    Works on the raw JSONL dicts so it can summarize the whole recording
    file, including entries appended by earlier proxy sessions.
    """
    from echobench.player import percentile

    ok: List[Dict] = []
    errs: List[Dict] = []
    for e in entries:
        bad = e.get("error") or (e.get("status_code") or 200) >= 400
        (errs if bad else ok).append(e)

    total_in = sum(e.get("input_tokens") or 0 for e in ok)
    total_out = sum(e.get("output_tokens") or 0 for e in ok)
    ttft_vals = [e["ttft_ms"] for e in ok if e.get("ttft_ms") is not None]
    e2e_vals = [e["e2e_ms"] for e in ok if e.get("e2e_ms")]
    decode_time_s = sum(
        (e["e2e_ms"] - (e.get("ttft_ms") or 0)) / 1000
        for e in ok
        if e.get("e2e_ms") and e.get("ttft_ms") and e["e2e_ms"] > e["ttft_ms"]
    )
    summary = {
        "mode": "record",
        "total_requests": len(entries),
        "success_count": len(ok),
        "error_count": len(errs),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "ttft_p50_ms": percentile(ttft_vals, 0.50),
        "ttft_p95_ms": percentile(ttft_vals, 0.95),
        "ttft_p99_ms": percentile(ttft_vals, 0.99),
        "e2e_p50_ms": percentile(e2e_vals, 0.50),
        "decode_tok_s": total_out / decode_time_s if decode_time_s > 0 else None,
    }
    stamps = [e["recorded_at"] for e in entries if isinstance(e.get("recorded_at"), (int, float))]
    if len(stamps) >= 2:
        summary["span_s"] = round(max(stamps) - min(stamps), 3)
    return summary


def print_record_summary(recording_path: str) -> Optional[Dict]:
    """Summarize the recording file on proxy shutdown: banner + .summary.json.

    Covers the WHOLE file (the proxy appends across sessions). Never raises —
    a summary failure must not mask the original shutdown reason.
    """
    from echobench.player import load_recording

    try:
        entries = load_recording(recording_path) if os.path.exists(recording_path) else []
        summary = summarize_recording(entries)
        summary_path = recording_path + ".summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        def _ms(v):
            return f"{v:.1f}ms" if v is not None else "N/A"

        print(f"\n{'=' * 70}")
        print("EchoBench - Record Complete")
        print(f"{'=' * 70}")
        print(f"  Entries:      {summary['total_requests']}")
        print(f"  Success:      {summary['success_count']}")
        print(f"  Errors:       {summary['error_count']}")
        print(f"  Input tokens: {summary['total_input_tokens']:,}")
        print(f"  Output tokens:{summary['total_output_tokens']:,}")
        print(f"  TTFT P50:     {_ms(summary['ttft_p50_ms'])}")
        if "span_s" in summary:
            print(f"  Span:         {summary['span_s']:.3f}s")
        print(f"  Recording:    {recording_path}")
        print(f"  Summary:      {summary_path}")
        print(f"{'=' * 70}\n")
        return summary
    except Exception as e:  # pragma: no cover — defensive
        logger.warning("Could not summarize recording: %s", e)
        return None
