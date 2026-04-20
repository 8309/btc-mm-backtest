"""Vectorized backtest for MidPriceStrategy (baseline only).

Scope (per §20.10 scope A):
  Supports MidPriceStrategy with the same latency/fee/queue semantics as
  the legacy `MakerSimulator`. Does NOT support Phase 5 variants (OFI,
  inventory skew, multi-level, inside-spread) — those stay on legacy.

Algorithm:
  1. Build BBO trajectory once via `build_book_trajectory`.
  2. Iterate merged book+trade events, emit decisions when requote_ms
     gates open (mirrors `MidPriceStrategy.on_event`).
  3. Materialize orders: 2 per decision (bid, ask) with
       (eff_ts = decision_ts + total_latency_ms,
        cancel_ts = next_decision_ts + total_latency_ms,
        price = BBO-at-decision,
        queue_ahead = bb_sz/ba_sz at eff_ts IF my price still at BBO else 0).
  4. Fill matching: iterate trades in ts order, binary-search for active
     order on the relevant side, consume queue_ahead then fill. O(T log D).
  5. Snapshot PnL at `pnl_snapshot_ms` intervals via asof join against
     book trajectory for mid price.

Known approximation: queue_ahead uses BBO-size-at-effective-ts only.
  If my quoted price ≠ BBO at effective_ts (i.e. BBO moved during the
  1.5ms latency window), we treat queue_ahead = 0 rather than looking up
  deeper book levels. Impact: we may over-count fills by 1-5% in windows
  with very fast BBO oscillation. Validated in Stage 5 vs legacy.

Output contract:
  Returns a dict with the same keys as `backtest.run_backtest`, so it
  plugs directly into `metrics.compute_report`.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl

from btc_mm.simulator import Fill
from btc_mm.vectorized.book_trajectory import build_book_trajectory


def run_vectorized_midprice(
    ob_path: str | Path,
    trades_paths: str | Path | list,
    start_ts: int | None = None,
    end_ts: int | None = None,
    *,
    size: float = 1.0,
    requote_ms: int = 100,
    md_latency_ms: float = 0.25,
    logic_latency_ms: float = 1.0,
    network_up_latency_ms: float = 0.25,
    fee_rate_bps: float = -0.5,
    contract_size: float = 0.01,
    pnl_snapshot_ms: int = 60_000,
) -> dict:
    """Run a MidPriceStrategy backtest via vectorized path.

    Returns a dict with the same shape as `backtest.run_backtest`:
        n_events, n_book_events, n_trade_events, n_fills,
        final_inventory_contracts, final_cash_usdt, final_mid,
        final_pnl_usdt, total_rebate_usdt,
        pnl_samples: list[dict], fills: list[Fill], pnl_snapshot_ms
    """
    latency_ms = md_latency_ms + logic_latency_ms + network_up_latency_ms
    fee_rate = fee_rate_bps / 10_000.0

    # ---- 1. Load book trajectory + trades ----
    book_df = build_book_trajectory(ob_path, start_ts=start_ts, end_ts=end_ts)
    if book_df.height == 0:
        return _empty_result(pnl_snapshot_ms)

    trades_df = _load_trades(trades_paths, start_ts, end_ts)

    # ---- 2. Generate decisions by merging event streams ----
    # Legacy: strategy.on_event fires on every event (book + trade), requotes
    # if (ts - last_decision_ts) >= requote_ms. We replicate that here by
    # merging book and trade event timestamps.
    book_ts = book_df["ts"].to_numpy()
    book_bb = book_df["best_bid"].to_numpy()
    book_ba = book_df["best_ask"].to_numpy()
    book_bb_sz = book_df["bb_sz"].to_numpy()
    book_ba_sz = book_df["ba_sz"].to_numpy()

    if trades_df.height > 0:
        trade_ts = trades_df["ts"].to_numpy()
    else:
        trade_ts = np.array([], dtype=np.int64)

    # Merged event ts (sorted). Tie-break: trade first (kind=0), book second (1).
    # For decision-timing purposes we just need ts order; tie-break doesn't
    # affect which ts triggers a requote.
    merged_ts = np.sort(np.concatenate([book_ts, trade_ts]))

    decisions_ts, decisions_bb, decisions_ba = _generate_decisions(
        merged_ts, book_ts, book_bb, book_ba, requote_ms
    )
    n_dec = len(decisions_ts)

    # ---- 3. Materialize orders ----
    # Each decision → 1 bid + 1 ask order.
    # eff_ts: when order becomes live.
    # cancel_ts: next decision's eff_ts (since next decision cancels this one).
    eff_ts = decisions_ts.astype(np.float64) + latency_ms
    cancel_ts = np.empty_like(eff_ts)
    cancel_ts[:-1] = eff_ts[1:]
    cancel_ts[-1] = np.inf   # last order alive until end of window

    # queue_ahead lookup: find book row with ts <= eff_ts (asof backward).
    # np.searchsorted returns insertion point; use side='right' then -1.
    # Effective ts is float; book_ts is int. np.searchsorted handles mixed types.
    # We want the largest i such that book_ts[i] <= eff_ts. That's
    # searchsorted(book_ts, eff_ts, side='right') - 1.
    qa_idx = np.searchsorted(book_ts, eff_ts, side="right") - 1
    qa_idx = np.clip(qa_idx, 0, len(book_ts) - 1)

    bb_at_eff = book_bb[qa_idx]
    ba_at_eff = book_ba[qa_idx]
    bb_sz_at_eff = book_bb_sz[qa_idx]
    ba_sz_at_eff = book_ba_sz[qa_idx]

    # queue_ahead approximation: size at effective_ts IF my decision-time
    # price still matches BBO there; else 0 (see module docstring).
    # Use allclose for float comparison (decision price is float from book).
    bid_queue_ahead = np.where(
        np.isclose(decisions_bb, bb_at_eff, atol=1e-9),
        bb_sz_at_eff,
        0.0,
    )
    ask_queue_ahead = np.where(
        np.isclose(decisions_ba, ba_at_eff, atol=1e-9),
        ba_sz_at_eff,
        0.0,
    )

    # ---- 4. Fill simulation ----
    fills, final_inv, final_cash = _simulate_fills(
        decisions_ts=decisions_ts,
        eff_ts=eff_ts,
        cancel_ts=cancel_ts,
        bid_price=decisions_bb,
        ask_price=decisions_ba,
        bid_queue_ahead=bid_queue_ahead,
        ask_queue_ahead=ask_queue_ahead,
        order_size=size,
        trades_df=trades_df,
        fee_rate=fee_rate,
        contract_size=contract_size,
    )

    # ---- 5. PnL snapshots ----
    pnl_samples = _build_pnl_samples(
        fills=fills,
        book_df=book_df,
        pnl_snapshot_ms=pnl_snapshot_ms,
        contract_size=contract_size,
    )

    final_mid = float(book_df["mid"].tail(1)[0])
    if math.isnan(final_mid):
        final_mid = 0.0

    final_pnl = final_cash + final_inv * final_mid * contract_size
    total_rebate = sum(f.rebate for f in fills)

    return {
        "n_events": int(len(merged_ts)),
        "n_book_events": int(len(book_ts)),
        "n_trade_events": int(len(trade_ts)),
        "n_fills": len(fills),
        "final_inventory_contracts": float(final_inv),
        "final_cash_usdt": float(final_cash),
        "final_mid": final_mid,
        "final_pnl_usdt": float(final_pnl),
        "total_rebate_usdt": float(total_rebate),
        "pnl_samples": pnl_samples,
        "fills": fills,
        "pnl_snapshot_ms": pnl_snapshot_ms,
    }


# ---------------- helpers ----------------


def _load_trades(
    trades_paths, start_ts: int | None, end_ts: int | None
) -> pl.DataFrame:
    if not isinstance(trades_paths, (list, tuple)):
        trades_paths = [trades_paths]
    lf = pl.concat([pl.scan_parquet(str(p)) for p in trades_paths]).sort("ts")
    if start_ts is not None:
        lf = lf.filter(pl.col("ts") >= start_ts)
    if end_ts is not None:
        lf = lf.filter(pl.col("ts") < end_ts)
    return lf.select(["ts", "side", "price", "size"]).collect()


def _generate_decisions(
    merged_ts: np.ndarray,
    book_ts: np.ndarray,
    book_bb: np.ndarray,
    book_ba: np.ndarray,
    requote_ms: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each event ts, emit a decision if requote gate open and BBO finite.

    Matches legacy MidPriceStrategy.on_event behavior: fires on every event,
    requotes when (ts - last_quote_ts) >= requote_ms AND bb/ba both finite.
    Price used is the BBO at that event ts (via asof-backward lookup on
    book trajectory).
    """
    # Asof backward: for each merged ts, find largest book_ts[i] <= ts.
    # For trade events this gives the most recent book state (before or at
    # the trade, consistent with legacy where trades don't update book).
    idx = np.searchsorted(book_ts, merged_ts, side="right") - 1
    valid = idx >= 0
    idx = np.clip(idx, 0, len(book_ts) - 1)

    bb = book_bb[idx]
    ba = book_ba[idx]

    # Apply "BBO finite" filter
    bbo_ok = np.isfinite(bb) & np.isfinite(ba) & valid

    # Greedy: walk event stream, emit at each event where the requote_ms
    # gate is open AND BBO finite. This is sequential but O(N), fast.
    out_ts: list[int] = []
    out_bb: list[float] = []
    out_ba: list[float] = []
    last = -10**18
    for i in range(len(merged_ts)):
        t = int(merged_ts[i])
        if t - last < requote_ms:
            continue
        if not bbo_ok[i]:
            continue
        out_ts.append(t)
        out_bb.append(float(bb[i]))
        out_ba.append(float(ba[i]))
        last = t

    return (
        np.asarray(out_ts, dtype=np.int64),
        np.asarray(out_bb, dtype=np.float64),
        np.asarray(out_ba, dtype=np.float64),
    )


def _simulate_fills(
    *,
    decisions_ts: np.ndarray,
    eff_ts: np.ndarray,
    cancel_ts: np.ndarray,
    bid_price: np.ndarray,
    ask_price: np.ndarray,
    bid_queue_ahead: np.ndarray,
    ask_queue_ahead: np.ndarray,
    order_size: float,
    trades_df: pl.DataFrame,
    fee_rate: float,
    contract_size: float,
) -> tuple[list[Fill], float, float]:
    """Sequentially match trades against bid+ask order sequences.

    For MidPriceStrategy, each side has a contiguous sequence of orders:
    order[i] is active in [eff_ts[i], cancel_ts[i]) = [eff_ts[i], eff_ts[i+1]).
    So for a trade at t, at most 1 bid and 1 ask order are active, found via
    binary search.
    """
    n = len(eff_ts)
    bid_remaining = np.full(n, order_size, dtype=np.float64)
    ask_remaining = np.full(n, order_size, dtype=np.float64)
    bid_qa = bid_queue_ahead.astype(np.float64).copy()
    ask_qa = ask_queue_ahead.astype(np.float64).copy()

    fills: list[Fill] = []
    inventory = 0.0
    cash = 0.0
    order_id_counter = 0

    if trades_df.height == 0:
        return fills, inventory, cash

    trade_ts = trades_df["ts"].to_numpy()
    trade_side = trades_df["side"].to_list()
    trade_price = trades_df["price"].to_numpy()
    trade_size = trades_df["size"].to_numpy()

    for i in range(len(trade_ts)):
        t = int(trade_ts[i])
        p = float(trade_price[i])
        remaining_trade = float(trade_size[i])
        side = trade_side[i]

        if side == "buy":
            # Taker bought → my ask may fill
            idx = int(np.searchsorted(eff_ts, t, side="right") - 1)
            if idx < 0 or idx >= n:
                continue
            if t >= cancel_ts[idx]:
                continue  # order has been cancelled
            if ask_remaining[idx] <= 0:
                continue
            px = float(ask_price[idx])
            if p < px:
                continue  # trade didn't reach my ask
            # Consume queue_ahead
            if ask_qa[idx] > 0:
                eat = min(ask_qa[idx], remaining_trade)
                ask_qa[idx] -= eat
                remaining_trade -= eat
                if remaining_trade <= 0:
                    continue
            # Fill
            fs = min(ask_remaining[idx], remaining_trade)
            if fs <= 0:
                continue
            ask_remaining[idx] -= fs
            inventory -= fs
            notional = px * fs * contract_size
            cash += notional
            rebate = -fee_rate * notional
            cash += rebate
            fills.append(
                Fill(
                    order_id=order_id_counter,
                    ts=t,
                    side="ask",
                    price=px,
                    size=fs,
                    rebate=rebate,
                )
            )
            order_id_counter += 1
        elif side == "sell":
            idx = int(np.searchsorted(eff_ts, t, side="right") - 1)
            if idx < 0 or idx >= n:
                continue
            if t >= cancel_ts[idx]:
                continue
            if bid_remaining[idx] <= 0:
                continue
            px = float(bid_price[idx])
            if p > px:
                continue
            if bid_qa[idx] > 0:
                eat = min(bid_qa[idx], remaining_trade)
                bid_qa[idx] -= eat
                remaining_trade -= eat
                if remaining_trade <= 0:
                    continue
            fs = min(bid_remaining[idx], remaining_trade)
            if fs <= 0:
                continue
            bid_remaining[idx] -= fs
            inventory += fs
            notional = px * fs * contract_size
            cash -= notional
            rebate = -fee_rate * notional
            cash += rebate
            fills.append(
                Fill(
                    order_id=order_id_counter,
                    ts=t,
                    side="bid",
                    price=px,
                    size=fs,
                    rebate=rebate,
                )
            )
            order_id_counter += 1
        # else: unknown side, skip

    return fills, inventory, cash


def _build_pnl_samples(
    *,
    fills: list[Fill],
    book_df: pl.DataFrame,
    pnl_snapshot_ms: int,
    contract_size: float,
) -> list[dict]:
    """Emit PnL snapshots at pnl_snapshot_ms intervals from first event to last.

    Mirrors backtest.run_backtest snapshotting: snapshot_ts aligned to
    `(first_event.ts // snap + 1) * snap`, emitted when event.ts >= that ts.
    """
    if book_df.height == 0:
        return []

    start_ts = int(book_df["ts"][0])
    end_ts = int(book_df["ts"][-1])

    snap_grid = np.arange(
        (start_ts // pnl_snapshot_ms + 1) * pnl_snapshot_ms,
        end_ts + 1,
        pnl_snapshot_ms,
        dtype=np.int64,
    )
    if len(snap_grid) == 0:
        return []

    # For each snap_ts, find cash+inventory by replaying fills up to snap_ts,
    # and mid by asof lookup on book_df.
    fill_ts = np.array([f.ts for f in fills], dtype=np.int64) if fills else np.array([], dtype=np.int64)
    # Running cash / inventory is computed by sequential pass over fills.
    # For each snap_ts, bisect into fills to find how many have happened.
    # Build running arrays of cash_after_fill and inv_after_fill.
    if len(fills) > 0:
        sides = np.array([1.0 if f.side == "bid" else -1.0 for f in fills])
        sizes = np.array([f.size for f in fills])
        prices = np.array([f.price for f in fills])
        rebates = np.array([f.rebate for f in fills])
        # cash change per fill: -notional + rebate for bid, +notional + rebate for ask
        notionals = prices * sizes * contract_size
        cash_deltas = np.where(sides > 0, -notionals, notionals) + rebates
        inv_deltas = sides * sizes
        cash_running = np.cumsum(cash_deltas)
        inv_running = np.cumsum(inv_deltas)
    else:
        cash_running = np.array([], dtype=np.float64)
        inv_running = np.array([], dtype=np.float64)

    # Look up mid at each snap_ts
    book_ts = book_df["ts"].to_numpy()
    book_mid = book_df["mid"].to_numpy()
    mid_idx = np.searchsorted(book_ts, snap_grid, side="right") - 1
    mid_idx = np.clip(mid_idx, 0, len(book_ts) - 1)
    snap_mid = book_mid[mid_idx]

    # For each snap_ts, bisect into fill_ts to get running cash/inv
    samples = []
    for i in range(len(snap_grid)):
        st = int(snap_grid[i])
        if len(fill_ts) > 0:
            k = int(np.searchsorted(fill_ts, st, side="right"))
            cash_at = float(cash_running[k - 1]) if k > 0 else 0.0
            inv_at = float(inv_running[k - 1]) if k > 0 else 0.0
        else:
            cash_at, inv_at = 0.0, 0.0
        mid = float(snap_mid[i]) if not math.isnan(snap_mid[i]) else 0.0
        pnl = cash_at + inv_at * mid * contract_size
        samples.append(
            {"ts": st, "cash": cash_at, "inventory": inv_at, "mid": mid, "pnl": pnl}
        )

    # Final snapshot at end_ts (matches legacy behavior)
    if samples and end_ts > samples[-1]["ts"]:
        if len(fill_ts) > 0:
            k = int(len(fill_ts))  # all fills happened by end_ts
            cash_at = float(cash_running[k - 1]) if k > 0 else 0.0
            inv_at = float(inv_running[k - 1]) if k > 0 else 0.0
        else:
            cash_at, inv_at = 0.0, 0.0
        final_mid = float(book_df["mid"][-1]) if not math.isnan(book_df["mid"][-1]) else 0.0
        pnl = cash_at + inv_at * final_mid * contract_size
        samples.append(
            {"ts": end_ts, "cash": cash_at, "inventory": inv_at, "mid": final_mid, "pnl": pnl}
        )

    return samples


def _empty_result(pnl_snapshot_ms: int) -> dict:
    return {
        "n_events": 0,
        "n_book_events": 0,
        "n_trade_events": 0,
        "n_fills": 0,
        "final_inventory_contracts": 0.0,
        "final_cash_usdt": 0.0,
        "final_mid": 0.0,
        "final_pnl_usdt": 0.0,
        "total_rebate_usdt": 0.0,
        "pnl_samples": [],
        "fills": [],
        "pnl_snapshot_ms": pnl_snapshot_ms,
    }
