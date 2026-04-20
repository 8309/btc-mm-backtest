"""Event-driven backtest loop: merge ob + trades, dispatch to simulator + strategy."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from heapq import merge
from pathlib import Path

import polars as pl

from btc_mm.orderbook import iter_events as iter_book_events
from btc_mm.simulator import MakerSimulator, TradeEvent
from btc_mm.strategy import Strategy


@dataclass(frozen=True)
class _Event:
    ts: int
    sort_key: int     # 0 = trade, 1 = book  (trade wins on tie)
    kind: str
    payload: object


def _event_key(ev: _Event) -> tuple[int, int]:
    return (ev.ts, ev.sort_key)


def merged_events(
    ob_path: str | Path,
    trades_paths: str | Path | list[str | Path],
    start_ts: int | None = None,
    end_ts: int | None = None,
) -> Iterator[_Event]:
    """Yield merged book + trade events in ts order.

    `trades_paths` accepts one path or a list (needed when one UTC day spans
    two SGT trade files — see docs/setup-log.md §8).
    """
    if not isinstance(trades_paths, (list, tuple)):
        trades_paths = [trades_paths]

    lf = pl.concat([pl.scan_parquet(str(p)) for p in trades_paths]).sort("ts")
    if start_ts is not None:
        lf = lf.filter(pl.col("ts") >= start_ts)
    if end_ts is not None:
        lf = lf.filter(pl.col("ts") < end_ts)
    trade_df = lf.collect()

    def trade_iter() -> Iterator[_Event]:
        for row in trade_df.iter_rows(named=True):
            yield _Event(
                row["ts"], 0, "trade",
                TradeEvent(row["ts"], row["side"], row["price"], row["size"]),
            )

    def book_iter() -> Iterator[_Event]:
        # Push ts predicate down into parquet read (row group skip).
        for be in iter_book_events(ob_path, start_ts=start_ts, end_ts=end_ts):
            yield _Event(be.ts, 1, "book", be)

    yield from merge(trade_iter(), book_iter(), key=_event_key)


def run_backtest(
    sim: MakerSimulator,
    strategy: Strategy,
    ob_path: str | Path,
    trades_paths: str | Path | list[str | Path],
    start_ts: int | None = None,
    end_ts: int | None = None,
    pnl_snapshot_ms: int = 60_000,
    progress_every: int | None = 500_000,
) -> dict:
    """Run a maker backtest.

    Returns summary dict with totals plus a `pnl_samples` list — one record
    per `pnl_snapshot_ms` of simulation time — for downstream Sharpe /
    drawdown calculations.
    """
    n_events = 0
    n_trades = 0
    n_book = 0
    pnl_samples: list[dict] = []
    next_snapshot_ts: int | None = None

    def _snapshot(at_ts: int) -> None:
        mid = sim.book.mid
        pnl_samples.append({
            "ts": at_ts,
            "cash": sim.cash,
            "inventory": sim.inventory,
            "mid": mid,
            "pnl": sim.mark_to_market(mid),
        })

    for ev in merged_events(ob_path, trades_paths, start_ts, end_ts):
        sim.current_ts = ev.ts
        sim.step_to(ev.ts)
        if ev.kind == "book":
            sim.on_book_event(ev.payload)
            n_book += 1
        else:
            sim.on_trade(ev.payload)
            n_trades += 1
        strategy.on_event(ev.ts, sim)
        n_events += 1

        if pnl_snapshot_ms:
            if next_snapshot_ts is None:
                next_snapshot_ts = (ev.ts // pnl_snapshot_ms + 1) * pnl_snapshot_ms
            while ev.ts >= next_snapshot_ts:
                _snapshot(next_snapshot_ts)
                next_snapshot_ts += pnl_snapshot_ms

        if progress_every and n_events % progress_every == 0:
            print(f"  ... {n_events:,} events, {len(sim.fills):,} fills, "
                  f"inv={sim.inventory:+.1f}, cash={sim.cash:+.2f}")

    # final snapshot at last event ts
    if pnl_samples and sim.current_ts > pnl_samples[-1]["ts"]:
        _snapshot(sim.current_ts)

    final_mid = sim.book.mid
    return {
        "n_events": n_events,
        "n_book_events": n_book,
        "n_trade_events": n_trades,
        "n_fills": len(sim.fills),
        "final_inventory_contracts": sim.inventory,
        "final_cash_usdt": sim.cash,
        "final_mid": final_mid,
        "final_pnl_usdt": sim.mark_to_market(final_mid),
        "total_rebate_usdt": sum(f.rebate for f in sim.fills),
        "pnl_samples": pnl_samples,
        "fills": sim.fills,
        "pnl_snapshot_ms": pnl_snapshot_ms,
    }
