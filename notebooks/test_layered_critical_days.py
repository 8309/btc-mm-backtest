"""LayeredQuoteStrategy — D14 + D30 critical day test.

D14 (2026-01-14) and D30 (2026-01-30) are the two trend days that caused
inventory blow-up in the §20.13 full-month run. This script runs both
strategies for the full 24h UTC day to check:
  1. Does LayeredQuoteStrategy avoid the inventory accumulation that killed MidPrice?
  2. Does PnL survive?

Strategies compared:
  - Baseline  : MidPriceStrategy(size=20)  — §20.12 SR-king, §20.13 blow-up victim
  - Layered flat20 : LayeredQuoteStrategy defaults (q_step=50)
  - Layered fast30 : faster taper (q_step=30, natural cap q=150)
  - Layered decay  : non-uniform base_sizes=[20,14,10,7,5]

Capital = $500k (§20.12 首选).
"""
from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

CAPITAL = 500_000.0
CONTRACT_SIZE = 0.01
LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

CRITICAL_DAYS = [
    ("2026-01-14", "D14 trend day"),
    ("2026-01-30", "D30 trend day"),
]


def _day_bounds_ms(iso_date: str) -> tuple[int, int]:
    d = dt.date.fromisoformat(iso_date)
    start = int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
    return start, start + 24 * 60 * 60 * 1000


def _data_paths(iso_date: str) -> tuple[Path, list[Path]]:
    """ob file (UTC-named) + two SGT trades files covering the full UTC day."""
    d = dt.date.fromisoformat(iso_date)
    ob = Path(f"data/processed/ob/{iso_date}.parquet")
    trades = [
        Path(f"data/processed/trades/{(d + dt.timedelta(days=i)).isoformat()}.parquet")
        for i in (0, 1)
    ]
    return ob, [p for p in trades if p.exists()]


def _make_strategies() -> list[tuple[str, object]]:
    from btc_mm.strategy import LayeredQuoteStrategy, MidPriceStrategy

    return [
        ("Baseline s=20",
         MidPriceStrategy(size=20.0, requote_ms=100)),

        ("Layered flat20",
         LayeredQuoteStrategy(
             n_levels=5, base_size=20.0, level_spacing_ticks=1.0,
             q_step=50.0, q_width=50.0, requote_ms=100,
         )),

        ("Layered fast30",
         LayeredQuoteStrategy(
             n_levels=5, base_size=20.0, level_spacing_ticks=1.0,
             q_step=30.0, q_width=30.0, requote_ms=100,
         )),

        ("Layered decay",
         LayeredQuoteStrategy(
             n_levels=5, base_sizes=[20.0, 14.0, 10.0, 7.0, 5.0],
             level_spacing_ticks=1.0,
             q_step=50.0, q_width=50.0, requote_ms=100,
         )),
    ]


def run_one(iso_date: str, strat_name: str, strat) -> dict:
    from btc_mm.backtest import run_backtest
    from btc_mm.metrics import compute_report
    from btc_mm.simulator import MakerSimulator

    ob, trades = _data_paths(iso_date)
    if not ob.exists() or not trades:
        print(f"  [SKIP] data missing for {iso_date}", flush=True)
        return {}

    start, end = _day_bounds_ms(iso_date)
    sim = MakerSimulator(
        fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS
    )
    t0 = time.time()
    summary = run_backtest(
        sim, strat, ob, trades,
        start_ts=start, end_ts=end,
        pnl_snapshot_ms=60_000,
        progress_every=None,
    )
    elapsed = time.time() - t0
    r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)

    sr_str = f"{r.sharpe:+.3f}" if r.sharpe is not None else "  n/a"
    print(
        f"  {iso_date}  {strat_name:<22}"
        f"  PnL={r.total_pnl_usdt:+10.2f}"
        f"  DD={r.max_dd_usdt:8.2f}"
        f"  peak_inv={r.inventory['peak_abs_inv']:7.1f}"
        f"  lvg={r.inventory['peak_leverage_x']:5.2f}x"
        f"  fills={r.fills['n_fills']:6}"
        f"  SR={sr_str}"
        f"  ({elapsed:.0f}s)",
        flush=True,
    )
    return {
        "date": iso_date,
        "strategy": strat_name,
        "pnl": r.total_pnl_usdt,
        "max_dd": r.max_dd_usdt,
        "peak_inv": r.inventory["peak_abs_inv"],
        "peak_lvg": r.inventory["peak_leverage_x"],
        "n_fills": r.fills["n_fills"],
        "sharpe": r.sharpe,
    }


def main():
    rows = []

    for iso_date, day_label in CRITICAL_DAYS:
        print(f"\n=== {day_label} ({iso_date}) ===", flush=True)
        # Re-instantiate every strategy fresh for each day (reset internal state)
        for strat_name, strat in _make_strategies():
            row = run_one(iso_date, strat_name, strat)
            if row:
                rows.append(row)

    if not rows:
        print("\nNo results.", flush=True)
        return

    hdr = f"{'date':<12}  {'strategy':<22}  {'PnL':>10}  {'max_DD':>8}  {'peak_inv':>9}  {'lvg':>6}  {'fills':>7}  {'SR':>7}"
    sep = "-" * len(hdr)
    print(f"\n\n=== SUMMARY ===\n{hdr}\n{sep}", flush=True)
    for r in rows:
        sr_str = f"{r['sharpe']:+.3f}" if r.get("sharpe") is not None else "   n/a"
        print(
            f"{r['date']:<12}  {r['strategy']:<22}  {r['pnl']:>+10.2f}  "
            f"{r['max_dd']:>8.2f}  {r['peak_inv']:>9.1f}  {r['peak_lvg']:>5.2f}x  "
            f"{r['n_fills']:>7}  {sr_str:>7}",
            flush=True,
        )


if __name__ == "__main__":
    main()
