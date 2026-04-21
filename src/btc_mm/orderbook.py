"""Replay L2 book events to reconstruct the order book at any instant.

The long-format parquet written by `ingest.ob` stores one row per price
level per event. Rows are grouped by `seq` (the event id) to recover the
original WS messages, then applied to a mutable `OrderBook`.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

if os.environ.get("BTC_MM_DISABLE_CYTHON") == "1":
    _apply_event_fast = None
    _build_events_batch_fast = None
else:
    try:
        from btc_mm._cy_orderbook import apply_event as _apply_event_fast
    except ImportError:
        _apply_event_fast = None
    try:
        from btc_mm._cy_orderbook import build_events_batch as _build_events_batch_fast
    except ImportError:
        _build_events_batch_fast = None

# (price, size, num_orders). size == 0.0 means "remove this level".
LevelUpdate = tuple[float, float, int]

SNAPSHOT = "snapshot"
UPDATE = "update"


@dataclass(slots=True)
class Event:
    ts: int
    seq: int
    action: str
    bids: list[LevelUpdate]
    asks: list[LevelUpdate]


@dataclass(slots=True)
class OrderBook:
    bids: dict[float, tuple[float, int]] = field(default_factory=dict)
    asks: dict[float, tuple[float, int]] = field(default_factory=dict)
    ts: int = 0
    seq: int = -1
    # Cached BBO; recomputed in apply(). Callers must go through apply()
    # for dict mutations (verified: no external writers in repo).
    _best_bid: float | None = None
    _best_ask: float | None = None

    def apply(self, event: Event) -> None:
        if _apply_event_fast is not None:
            self._best_bid, self._best_ask = _apply_event_fast(
                self.bids,
                self.asks,
                event.action,
                event.bids,
                event.asks,
                self._best_bid,
                self._best_ask,
            )
        else:
            if event.action == SNAPSHOT:
                self.bids.clear()
                self.asks.clear()
            _apply_side(self.bids, event.bids)
            _apply_side(self.asks, event.asks)
            self._best_bid = max(self.bids) if self.bids else None
            self._best_ask = min(self.asks) if self.asks else None
        self.ts = event.ts
        self.seq = event.seq

    @property
    def best_bid(self) -> float | None:
        return self._best_bid

    @property
    def best_ask(self) -> float | None:
        return self._best_ask

    @property
    def mid(self) -> float | None:
        bb, ba = self.best_bid, self.best_ask
        if bb is None or ba is None:
            return None
        return (bb + ba) / 2

    @property
    def spread(self) -> float | None:
        bb, ba = self.best_bid, self.best_ask
        if bb is None or ba is None:
            return None
        return ba - bb

    def microprice(self) -> float | None:
        bb, ba = self.best_bid, self.best_ask
        if bb is None or ba is None:
            return None
        bid_sz = self.bids[bb][0]
        ask_sz = self.asks[ba][0]
        total = bid_sz + ask_sz
        if total == 0:
            return (bb + ba) / 2
        return (bb * ask_sz + ba * bid_sz) / total

    def top(self, n: int, side: str) -> list[tuple[float, float, int]]:
        if side == "bid":
            prices = sorted(self.bids, reverse=True)[:n]
            book = self.bids
        elif side == "ask":
            prices = sorted(self.asks)[:n]
            book = self.asks
        else:
            raise ValueError(f"side must be 'bid' or 'ask', got {side!r}")
        return [(p, *book[p]) for p in prices]


def _apply_side(
    book: dict[float, tuple[float, int]],
    updates: list[LevelUpdate],
) -> None:
    for price, size, num_orders in updates:
        if size == 0.0:
            book.pop(price, None)
        else:
            book[price] = (size, num_orders)


def iter_events(
    parquet_path: Path | str,
    batch_size: int = 20_000,
    start_ts: int | None = None,
    end_ts: int | None = None,
) -> Iterator[Event]:
    """Stream `Event`s from a long-format OB parquet.

    Rows are expected to be sorted by `seq` (true for output of `ingest.ob`).

    If `start_ts`/`end_ts` are given, uses row-group-level metadata to skip
    non-overlapping groups, then streams batches via `iter_batches` and
    applies the ts mask per batch. This keeps peak per-process memory
    bounded (vs `read_table` which would load the entire filtered table
    into memory at once).
    """
    cols = ["ts", "seq", "action", "side", "price", "size", "num_orders"]
    pf = pq.ParquetFile(str(parquet_path))

    if start_ts is not None or end_ts is not None:
        # Prune whole row groups whose ts range doesn't overlap window.
        ts_col_idx = pf.schema_arrow.get_field_index("ts")
        keep_groups: list[int] = []
        for g in range(pf.num_row_groups):
            stats = pf.metadata.row_group(g).column(ts_col_idx).statistics
            if stats is None:
                keep_groups.append(g)
                continue
            lo = stats.min
            hi = stats.max
            if end_ts is not None and lo >= end_ts:
                continue
            if start_ts is not None and hi < start_ts:
                continue
            keep_groups.append(g)

        def _batches():
            for g in keep_groups:
                sub = pf.read_row_group(g, columns=cols)
                for b in sub.to_batches(max_chunksize=batch_size):
                    ts_arr = b.column("ts").to_numpy(zero_copy_only=False)
                    if start_ts is not None and end_ts is not None:
                        mask = (ts_arr >= start_ts) & (ts_arr < end_ts)
                    elif start_ts is not None:
                        mask = ts_arr >= start_ts
                    else:
                        mask = ts_arr < end_ts
                    if mask.all():
                        yield b
                    elif mask.any():
                        yield b.filter(pa.array(mask))

        batches = _batches()
    else:
        batches = pf.iter_batches(batch_size=batch_size, columns=cols)

    cur_seq = -1
    cur_ts = 0
    cur_action = ""
    cur_bids: list[LevelUpdate] = []
    cur_asks: list[LevelUpdate] = []

    if _build_events_batch_fast is not None:
        for batch in batches:
            tss = batch.column("ts").to_numpy(zero_copy_only=False)
            seqs = batch.column("seq").to_numpy(zero_copy_only=False)
            prices = batch.column("price").to_numpy(zero_copy_only=False)
            sizes = batch.column("size").to_numpy(zero_copy_only=False)
            orders = batch.column("num_orders").to_numpy(zero_copy_only=False)
            actions = batch.column("action").to_pylist()
            sides_is_bid = pc.equal(batch.column("side"), "bid").to_numpy(
                zero_copy_only=False
            ).astype(np.uint8)

            out_events: list[Event] = []
            cur_seq, cur_ts, cur_action, cur_bids, cur_asks = _build_events_batch_fast(
                tss, seqs, actions, sides_is_bid, prices, sizes, orders,
                cur_seq, cur_ts, cur_action, cur_bids, cur_asks, out_events, Event,
            )
            yield from out_events
    else:
        for batch in batches:
            tss = batch.column("ts").to_pylist()
            seqs = batch.column("seq").to_pylist()
            actions = batch.column("action").to_pylist()
            sides = batch.column("side").to_pylist()
            prices = batch.column("price").to_pylist()
            sizes = batch.column("size").to_pylist()
            orders = batch.column("num_orders").to_pylist()
            for i in range(len(seqs)):
                s = seqs[i]
                if s != cur_seq:
                    if cur_seq != -1:
                        yield Event(cur_ts, cur_seq, cur_action, cur_bids, cur_asks)
                    cur_seq = s
                    cur_ts = tss[i]
                    cur_action = actions[i]
                    cur_bids = []
                    cur_asks = []
                tup = (prices[i], sizes[i], orders[i])
                if sides[i] == "bid":
                    cur_bids.append(tup)
                else:
                    cur_asks.append(tup)

    if cur_seq != -1:
        yield Event(cur_ts, cur_seq, cur_action, cur_bids, cur_asks)


def replay(parquet_path: Path | str) -> Iterator[tuple[int, OrderBook]]:
    """Replay a day; yield (ts, book) after applying each event.

    The yielded `OrderBook` is the same mutable instance on every iteration —
    callers must not retain references across iterations.
    """
    book = OrderBook()
    for event in iter_events(parquet_path):
        book.apply(event)
        yield event.ts, book


def snapshot_at(parquet_path: Path | str, ts: int) -> OrderBook:
    """Replay until the last event with ts <= target; return the book state."""
    book = OrderBook()
    for event in iter_events(parquet_path):
        if event.ts > ts:
            break
        book.apply(event)
    return book
