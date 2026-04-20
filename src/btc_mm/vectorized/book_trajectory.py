"""Build a book-state-at-each-event DataFrame from a long-format OB parquet.

Input schema (from `ingest.ob`):
    ts (i64), seq (i64), action (str), side (str), price (f64),
    size (f64), num_orders (i64)

Rows are grouped by `seq` to recover WS messages. For each event we apply
its bid/ask level updates and emit a row with the resulting BBO state.

Output schema:
    ts        i64   event timestamp (ms)
    seq       i64   event id (monotonic)
    best_bid  f64   highest bid price, or NaN if no bids
    best_ask  f64   lowest ask price, or NaN if no asks
    bb_sz     f64   size at best_bid
    ba_sz     f64   size at best_ask
    mid       f64   (best_bid + best_ask) / 2
    spread    f64   best_ask - best_bid
    microprice f64  size-weighted: (bb*ba_sz + ba*bb_sz) / (bb_sz + ba_sz)

Why this is faster than the legacy per-event OrderBook replay:
  1. `SortedDict` keys()[0/-1] is O(log N) vs `max(dict)` O(N) —
     typical N=500 levels → ~55× speedup on BBO lookup alone.
  2. Output is a polars DataFrame, so downstream strategy logic / OFI /
     fill matching get vectorized column ops instead of per-event callbacks.
  3. Trajectory is built ONCE per window and can be shared across
     multiple strategy configs (the main win for sweeps).

Correctness: this module does NOT alter fill semantics. It just rebuilds
the book state that the legacy `OrderBook` produces, and exposes it as a
DataFrame. Validated by `tests/test_book_trajectory.py` against the legacy
`iter_events` + `OrderBook.apply` pipeline (must match every BBO tick).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
from sortedcontainers import SortedDict

_COLS = ["ts", "seq", "action", "side", "price", "size", "num_orders"]


def build_book_trajectory(
    ob_path: str | Path,
    start_ts: int | None = None,
    end_ts: int | None = None,
) -> pl.DataFrame:
    """Replay an OB parquet into a row-per-event polars DataFrame of book state.

    `start_ts` / `end_ts` invoke pyarrow predicate pushdown (row-group skip)
    — same mechanism as `orderbook.iter_events` (§20.4).
    """
    if start_ts is not None or end_ts is not None:
        clause: list[tuple] = []
        if start_ts is not None:
            clause.append(("ts", ">=", start_ts))
        if end_ts is not None:
            clause.append(("ts", "<", end_ts))
        table = pq.read_table(str(ob_path), columns=_COLS, filters=[clause])
    else:
        table = pq.read_table(str(ob_path), columns=_COLS)

    # Pull columns as python lists — faster than per-row iter_rows for this
    # workload because we need sequential access for the group-by-seq loop.
    tss = table.column("ts").to_pylist()
    seqs = table.column("seq").to_pylist()
    actions = table.column("action").to_pylist()
    sides = table.column("side").to_pylist()
    prices = table.column("price").to_pylist()
    sizes = table.column("size").to_pylist()

    bids: SortedDict = SortedDict()   # price → size   (ascending key order)
    asks: SortedDict = SortedDict()

    # Output columns (collected as lists; polars DF built at end)
    out_ts: list[int] = []
    out_seq: list[int] = []
    out_bb: list[float] = []
    out_ba: list[float] = []
    out_bb_sz: list[float] = []
    out_ba_sz: list[float] = []

    n = len(seqs)
    if n == 0:
        return _empty_trajectory()

    # Loop over events, grouped by seq. Emit one output row at the end of
    # each seq group with the resulting BBO state.
    i = 0
    while i < n:
        ev_seq = seqs[i]
        ev_ts = tss[i]
        ev_action = actions[i]
        j = i
        while j < n and seqs[j] == ev_seq:
            j += 1
        # Apply all level updates in [i, j)
        if ev_action == "snapshot":
            bids.clear()
            asks.clear()
        for k in range(i, j):
            price = prices[k]
            size = sizes[k]
            book = bids if sides[k] == "bid" else asks
            if size == 0.0:
                book.pop(price, None)
            else:
                book[price] = size
        # Emit BBO state after this event
        if bids:
            bb = bids.keys()[-1]      # O(log N) on SortedDict
            bb_sz = bids[bb]
        else:
            bb = float("nan")
            bb_sz = 0.0
        if asks:
            ba = asks.keys()[0]
            ba_sz = asks[ba]
        else:
            ba = float("nan")
            ba_sz = 0.0
        out_ts.append(ev_ts)
        out_seq.append(ev_seq)
        out_bb.append(bb)
        out_ba.append(ba)
        out_bb_sz.append(bb_sz)
        out_ba_sz.append(ba_sz)
        i = j

    df = pl.DataFrame(
        {
            "ts": out_ts,
            "seq": out_seq,
            "best_bid": out_bb,
            "best_ask": out_ba,
            "bb_sz": out_bb_sz,
            "ba_sz": out_ba_sz,
        }
    ).with_columns(
        [
            ((pl.col("best_bid") + pl.col("best_ask")) / 2.0).alias("mid"),
            (pl.col("best_ask") - pl.col("best_bid")).alias("spread"),
            # microprice: size-weighted fair. Falls back to mid when
            # either side is empty or total size is 0 (avoid div-by-zero).
            pl.when((pl.col("bb_sz") + pl.col("ba_sz")) > 0)
            .then(
                (
                    pl.col("best_bid") * pl.col("ba_sz")
                    + pl.col("best_ask") * pl.col("bb_sz")
                )
                / (pl.col("bb_sz") + pl.col("ba_sz"))
            )
            .otherwise((pl.col("best_bid") + pl.col("best_ask")) / 2.0)
            .alias("microprice"),
        ]
    )
    return df


def _empty_trajectory() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "ts": pl.Int64,
            "seq": pl.Int64,
            "best_bid": pl.Float64,
            "best_ask": pl.Float64,
            "bb_sz": pl.Float64,
            "ba_sz": pl.Float64,
            "mid": pl.Float64,
            "spread": pl.Float64,
            "microprice": pl.Float64,
        }
    )
