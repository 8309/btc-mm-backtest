"""Stage 2 validation: book_trajectory matches legacy iter_events + OrderBook.

Strategy: pick a small window, replay it both ways, compare BBO at every
event-id. Also spot-check microprice / spread derivations.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import math

import polars as pl
import pytest

from btc_mm.orderbook import OrderBook, iter_events
from btc_mm.vectorized.book_trajectory import build_book_trajectory

# A small, calm window that's known to exist in data/processed/
_ISO = "2026-01-01T00:00:00Z"
_WINDOW_MS = 5 * 60 * 1000   # 5 min is plenty for a unit test


def _parse_iso(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)


def _ob_path_for(start_ts: int) -> Path:
    d = datetime.fromtimestamp(start_ts / 1000, tz=timezone.utc).date()
    return Path(f"data/processed/ob/{d.isoformat()}.parquet")


def _legacy_trajectory(ob_path: Path, start_ts: int, end_ts: int) -> list[dict]:
    """Reference: iter_events + OrderBook.apply → (ts, seq, bb, ba, bb_sz, ba_sz)."""
    out = []
    book = OrderBook()
    for ev in iter_events(ob_path, start_ts=start_ts, end_ts=end_ts):
        book.apply(ev)
        bb = book.best_bid
        ba = book.best_ask
        bb_sz = book.bids[bb][0] if bb is not None else 0.0
        ba_sz = book.asks[ba][0] if ba is not None else 0.0
        out.append(
            {
                "ts": ev.ts,
                "seq": ev.seq,
                "best_bid": bb if bb is not None else float("nan"),
                "best_ask": ba if ba is not None else float("nan"),
                "bb_sz": bb_sz,
                "ba_sz": ba_sz,
            }
        )
    return out


@pytest.fixture(scope="module")
def window():
    start = _parse_iso(_ISO)
    end = start + _WINDOW_MS
    ob = _ob_path_for(start)
    if not ob.exists():
        pytest.skip(f"parquet missing: {ob}")
    return ob, start, end


def test_row_count_matches(window):
    ob, start, end = window
    legacy = _legacy_trajectory(ob, start, end)
    vec = build_book_trajectory(ob, start_ts=start, end_ts=end)
    assert vec.height == len(legacy), (
        f"row count mismatch: vec={vec.height} legacy={len(legacy)}"
    )


def test_ts_seq_ordering(window):
    ob, start, end = window
    vec = build_book_trajectory(ob, start_ts=start, end_ts=end)
    seqs = vec["seq"].to_list()
    # Seqs should be strictly increasing within a window
    assert seqs == sorted(seqs)
    # ts should be monotone non-decreasing
    tss = vec["ts"].to_list()
    assert tss == sorted(tss)


def test_bbo_exact_match(window):
    ob, start, end = window
    legacy = _legacy_trajectory(ob, start, end)
    vec = build_book_trajectory(ob, start_ts=start, end_ts=end)

    # Convert vec to list-of-dicts and compare
    vec_rows = vec.select(
        ["ts", "seq", "best_bid", "best_ask", "bb_sz", "ba_sz"]
    ).to_dicts()
    assert len(vec_rows) == len(legacy)

    mismatches = []
    for i, (vr, lr) in enumerate(zip(vec_rows, legacy)):
        for key in ("ts", "seq"):
            if vr[key] != lr[key]:
                mismatches.append((i, key, vr[key], lr[key]))
                break
        # float comparison — NaN-safe
        for key in ("best_bid", "best_ask", "bb_sz", "ba_sz"):
            v, l = vr[key], lr[key]
            if math.isnan(v) and math.isnan(l):
                continue
            if math.isnan(v) or math.isnan(l) or abs(v - l) > 1e-9:
                mismatches.append((i, key, v, l))
                break
        if len(mismatches) > 5:
            break

    assert not mismatches, f"BBO mismatches (first {len(mismatches)}): {mismatches[:5]}"


def test_derived_columns(window):
    ob, start, end = window
    vec = build_book_trajectory(ob, start_ts=start, end_ts=end)

    # mid = (bb + ba) / 2 where both finite
    row = vec.filter(
        pl.col("best_bid").is_not_nan() & pl.col("best_ask").is_not_nan()
    ).head(1).to_dicts()[0]
    assert abs(row["mid"] - (row["best_bid"] + row["best_ask"]) / 2) < 1e-9
    assert abs(row["spread"] - (row["best_ask"] - row["best_bid"])) < 1e-9

    # microprice formula check: bb*ba_sz + ba*bb_sz / (bb_sz + ba_sz)
    if (row["bb_sz"] + row["ba_sz"]) > 0:
        expected_mp = (
            row["best_bid"] * row["ba_sz"] + row["best_ask"] * row["bb_sz"]
        ) / (row["bb_sz"] + row["ba_sz"])
        assert abs(row["microprice"] - expected_mp) < 1e-9


def test_predicate_pushdown(window):
    """start_ts / end_ts should be applied; row count drops with narrow window."""
    ob, start, end = window
    full = build_book_trajectory(ob, start_ts=start, end_ts=end)
    narrow = build_book_trajectory(ob, start_ts=start, end_ts=start + 60_000)  # 1 min
    assert narrow.height < full.height
    assert narrow["ts"].max() < start + 60_000
