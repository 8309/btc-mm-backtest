"""Baseline size sweep: size ∈ {1, 3, 10, 30} contracts, requote=100ms, 1h window.

Goal: understand the shape of the rebate vs adverse-selection tradeoff in the
low-latency regime. Expect rough linearity for small size (rebate-dominated);
deviations at large size indicate adverse cost starting to bite.
"""
from __future__ import annotations

import time

from btc_mm.backtest import run_backtest
from btc_mm.metrics import compute_report
from btc_mm.simulator import MakerSimulator
from btc_mm.strategy import MidPriceStrategy

OB_PATH = "data/processed/ob/2026-01-01.parquet"
TRADES_PATHS = [
    "data/processed/trades/2026-01-01.parquet",
    "data/processed/trades/2026-01-02.parquet",
]
BBO_PATH = "data/processed/eda/bbo_1s_2026-01-01.parquet"

CAPITAL = 10_000.0
CONTRACT_SIZE = 0.01
START = 1_767_225_600_000
END = START + 60 * 60 * 1000
SIZES = [1.0, 3.0, 10.0, 30.0]

rows = []
print("Running baseline sweep (latency=1.5ms, requote=100ms, window=1h)...\n")
for size in SIZES:
    sim = MakerSimulator(
        md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25,
        fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE,
    )
    strategy = MidPriceStrategy(size=size, requote_ms=100)
    t0 = time.time()
    summary = run_backtest(
        sim, strategy, OB_PATH, TRADES_PATHS,
        start_ts=START, end_ts=END,
        pnl_snapshot_ms=60_000, progress_every=None,
    )
    dt = time.time() - t0
    r = compute_report(
        summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE,
        bbo_path=BBO_PATH, adverse_horizons_ms=(1_000, 10_000),
    )
    rows.append({
        "size": size,
        "n_fills": r.fills["n_fills"],
        "turnover": r.turnover["notional_usdt"],
        "turnover_x": r.turnover["turnover_x"],
        "rebate": r.fills["rebate_usdt"],
        "total_pnl": r.total_pnl_usdt,
        "trading_pnl": r.total_pnl_usdt - r.fills["rebate_usdt"],
        "sharpe": r.sharpe,
        "max_dd": r.max_dd_usdt,
        "peak_leverage": r.inventory["peak_leverage_x"],
        "final_inv": r.inventory["final_inv"],
        "adv_1s": r.adverse.get("1000ms", {}).get("all_mean"),
        "adv_10s": r.adverse.get("10000ms", {}).get("all_mean"),
        "elapsed_s": dt,
    })
    print(f"  size={size:>5.0f}: fills={r.fills['n_fills']:>5}, "
          f"turnover={r.turnover['notional_usdt']:>10,.0f} USDT, "
          f"PnL={r.total_pnl_usdt:+7.2f}, Sharpe={r.sharpe:+.2f} ({dt:.0f}s)")

print()
print("=" * 110)
print(f"{'size':>5} | {'fills':>6} | {'notional':>12} | {'turn×':>7} | "
      f"{'rebate':>8} | {'trade PnL':>10} | {'total PnL':>10} | "
      f"{'Sharpe':>7} | {'peak lvg':>8} | {'adv 1s':>7} | {'adv 10s':>7}")
print("-" * 110)
for r in rows:
    print(f"{r['size']:>5.0f} | {r['n_fills']:>6} | "
          f"{r['turnover']:>12,.0f} | {r['turnover_x']:>7.1f}× | "
          f"{r['rebate']:>+8.2f} | {r['trading_pnl']:>+10.2f} | "
          f"{r['total_pnl']:>+10.2f} | "
          f"{r['sharpe']:>+7.2f} | {r['peak_leverage']:>8.2f}× | "
          f"{r['adv_1s']:>+7.3f} | {r['adv_10s']:>+7.3f}")
print("=" * 110)
print()

# Linearity check: are rebate, turnover, PnL scaling with size?
print("Linearity check (vs size=1 baseline):")
base = rows[0]
print(f"{'size':>5} | {'fills ratio':>12} | {'turnover ratio':>15} | "
      f"{'rebate ratio':>13} | {'trade PnL ratio':>16} | {'adv_1s ratio':>14}")
for r in rows:
    s_ratio = r["size"] / base["size"]
    print(f"{r['size']:>5.0f} | "
          f"{r['n_fills']/base['n_fills']:>7.2f}x ({s_ratio:>1.0f}x nominal) | "
          f"{r['turnover']/base['turnover']:>11.2f}x     | "
          f"{r['rebate']/base['rebate']:>9.2f}x     | "
          f"{r['trading_pnl']/base['trading_pnl']:>11.2f}x        | "
          f"{r['adv_1s']/base['adv_1s']:>10.2f}x")
