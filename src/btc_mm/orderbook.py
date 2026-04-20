"""Replay L2 book events to reconstruct the order book at any instant.

The long-format parquet written by `ingest.ob` stores one row per price
level per event. Rows are grouped by `seq` (the event id) to recover the
original WS messages, then applied to a mutable `OrderBook`.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq

# (price, size, num_orders). size == 0.0 means "remove this level".
LevelUpdate = tuple[float, float, int]

SNAPSHOT = "snapshot"
UPDATE = "update"


@dataclass
class Event:
    ts: int
    seq: int
    action: str
    bids: list[LevelUpdate]
    asks: list[LevelUpdate]


@dataclass
class OrderBook:
    bids: dict[float, tuple[float, int]] = field(default_factory=dict)
    asks: dict[float, tuple[float, int]] = field(default_factory=dict)
    ts: int = 0
    seq: int = -1

    def apply(self, event: Event) -> None:
        if event.action == SNAPSHOT:
            self.bids.clear()
            self.asks.clear()
        _apply_side(self.bids, event.bids)
        _apply_side(self.asks, event.asks)
        self.ts = event.ts
        self.seq = event.seq

    @property
    def best_bid(self) -> float | None:
        return max(self.bids) if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return min(self.asks) if self.asks else None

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
    batch_size: int = 100_000,
    start_ts: int | None = None,
    end_ts: int | None = None,
) -> Iterator[Event]:
    """Stream `Event`s from a long-format OB parquet.

    Rows are expected to be sorted by `seq` (true for output of `ingest.ob`).

    If `start_ts`/`end_ts` are given, applies a parquet-level predicate
    pushdown: row groups whose [ts_min, ts_max] don't overlap [start_ts, end_ts)
    are skipped entirely without being read from disk. This is a ~10-20× speedup
    for windowed queries on large daily files.
    """
    cols = ["ts", "seq", "action", "side", "price", "size", "num_orders"]

    if start_ts is not None or end_ts is not None:
        # Pyarrow DNF filter: outer list = OR, inner list = AND.
        clause: list[tuple] = []
        if start_ts is not None:
            clause.append(("ts", ">=", start_ts))
        if end_ts is not None:
            clause.append(("ts", "<", end_ts))
        table = pq.read_table(str(parquet_path), columns=cols, filters=[clause])
        batches = table.to_batches(max_chunksize=batch_size)
    else:
        pf = pq.ParquetFile(str(parquet_path))
        batches = pf.iter_batches(batch_size=batch_size, columns=cols)

    cur_seq = -1
    cur_ts = 0
    cur_action = ""
    cur_bids: list[LevelUpdate] = []
    cur_asks: list[LevelUpdate] = []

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
