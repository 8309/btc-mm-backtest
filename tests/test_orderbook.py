"""Tests for orderbook replay.

Unit tests use synthetic `Event`s to pin down semantics.
Integration tests stream the ingested day-01 parquet; they skip if missing.
"""
from __future__ import annotations

from itertools import islice
from pathlib import Path

import pytest

from btc_mm.orderbook import (
    Event,
    OrderBook,
    SNAPSHOT,
    UPDATE,
    iter_events,
    replay,
    snapshot_at,
)

PROJ = Path(__file__).resolve().parents[1]
OB_DAY1 = PROJ / "data" / "processed" / "ob" / "2026-01-01.parquet"

requires_ingested_day1 = pytest.mark.skipif(
    not OB_DAY1.exists(),
    reason="requires day-01 parquet (run `python -m btc_mm.ingest ob --day 2026-01-01`)",
)


# ---------- OrderBook.apply ----------

def test_snapshot_replaces_existing_book():
    ob = OrderBook()
    ob.apply(Event(ts=1, seq=0, action=SNAPSHOT,
                   bids=[(100.0, 5.0, 2)], asks=[(101.0, 3.0, 1)]))
    ob.apply(Event(ts=2, seq=1, action=SNAPSHOT,
                   bids=[(99.0, 7.0, 4)], asks=[(102.0, 2.0, 1)]))
    assert ob.bids == {99.0: (7.0, 4)}
    assert ob.asks == {102.0: (2.0, 1)}
    assert ob.ts == 2 and ob.seq == 1


def test_update_adds_and_modifies_levels():
    ob = OrderBook()
    ob.apply(Event(1, 0, SNAPSHOT,
                   bids=[(100.0, 5.0, 2)], asks=[(101.0, 3.0, 1)]))
    ob.apply(Event(2, 1, UPDATE,
                   bids=[(100.0, 8.0, 3), (99.5, 4.0, 1)], asks=[]))
    assert ob.bids == {100.0: (8.0, 3), 99.5: (4.0, 1)}
    assert ob.asks == {101.0: (3.0, 1)}


def test_update_with_size_zero_removes_level():
    ob = OrderBook()
    ob.apply(Event(1, 0, SNAPSHOT,
                   bids=[(100.0, 5.0, 2), (99.0, 3.0, 1)],
                   asks=[(101.0, 3.0, 1)]))
    ob.apply(Event(2, 1, UPDATE,
                   bids=[(99.0, 0.0, 0)], asks=[]))
    assert ob.bids == {100.0: (5.0, 2)}


def test_update_size_zero_on_missing_level_is_noop():
    ob = OrderBook()
    ob.apply(Event(1, 0, SNAPSHOT, bids=[(100.0, 5.0, 2)], asks=[(101.0, 3.0, 1)]))
    ob.apply(Event(2, 1, UPDATE, bids=[(50.0, 0.0, 0)], asks=[]))
    assert ob.bids == {100.0: (5.0, 2)}


# ---------- derived quantities ----------

def test_best_bid_ask_none_when_empty():
    ob = OrderBook()
    assert ob.best_bid is None
    assert ob.best_ask is None
    assert ob.mid is None
    assert ob.spread is None
    assert ob.microprice() is None


def test_best_bid_is_max_best_ask_is_min():
    ob = OrderBook()
    ob.apply(Event(1, 0, SNAPSHOT,
                   bids=[(100.0, 1.0, 1), (99.0, 1.0, 1), (98.0, 1.0, 1)],
                   asks=[(102.0, 1.0, 1), (101.0, 1.0, 1), (103.0, 1.0, 1)]))
    assert ob.best_bid == 100.0
    assert ob.best_ask == 101.0
    assert ob.mid == 100.5
    assert ob.spread == 1.0


def test_microprice_weights_toward_heavier_side():
    # Heavy ask -> microprice pulled toward bid side (the ask has more to absorb,
    # so fair price is closer to bid).
    ob = OrderBook()
    ob.apply(Event(1, 0, SNAPSHOT,
                   bids=[(100.0, 1.0, 1)],
                   asks=[(102.0, 9.0, 1)]))
    # formula: (bb * ask_sz + ba * bid_sz) / (bid_sz + ask_sz)
    #        = (100 * 9 + 102 * 1) / 10 = 100.2
    assert ob.microprice() == pytest.approx(100.2)


def test_microprice_equals_mid_when_sides_balanced():
    ob = OrderBook()
    ob.apply(Event(1, 0, SNAPSHOT,
                   bids=[(100.0, 5.0, 1)], asks=[(102.0, 5.0, 1)]))
    assert ob.microprice() == pytest.approx(101.0) == ob.mid


def test_top_returns_sorted_levels():
    ob = OrderBook()
    ob.apply(Event(1, 0, SNAPSHOT,
                   bids=[(100.0, 1.0, 1), (99.0, 2.0, 2), (98.0, 3.0, 3)],
                   asks=[(101.0, 1.0, 1), (102.0, 2.0, 2), (103.0, 3.0, 3)]))
    assert ob.top(2, "bid") == [(100.0, 1.0, 1), (99.0, 2.0, 2)]
    assert ob.top(2, "ask") == [(101.0, 1.0, 1), (102.0, 2.0, 2)]


def test_top_invalid_side_raises():
    ob = OrderBook()
    with pytest.raises(ValueError):
        ob.top(1, "middle")


# ---------- integration: real parquet ----------

@requires_ingested_day1
def test_iter_events_first_event_is_400_by_400_snapshot():
    first = next(iter_events(OB_DAY1))
    assert first.seq == 0
    assert first.action == SNAPSHOT
    assert len(first.bids) == 400
    assert len(first.asks) == 400


@requires_ingested_day1
def test_book_non_crossed_after_first_100_events():
    it = iter_events(OB_DAY1)
    book = OrderBook()
    for event in islice(it, 100):
        book.apply(event)
    assert book.best_bid is not None
    assert book.best_ask is not None
    assert book.best_bid < book.best_ask


@requires_ingested_day1
def test_snapshot_at_matches_first_snapshot_ts():
    first = next(iter_events(OB_DAY1))
    book = snapshot_at(OB_DAY1, first.ts)
    assert book.seq == 0
    assert len(book.bids) == 400
    assert len(book.asks) == 400


@requires_ingested_day1
def test_replay_yields_same_book_reference():
    """Caller contract: the yielded book is mutated in place."""
    gen = replay(OB_DAY1)
    _, b1 = next(gen)
    _, b2 = next(gen)
    assert b1 is b2
