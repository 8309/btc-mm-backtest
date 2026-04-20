"""Compare Phase 2 baseline (mid, time-driven) vs Phase 3 (microprice, event-driven).

Same 1 hour window, same latency (1.5ms colo), same size. Different strategies.
"""
from __future__ import annotations

import time

from btc_mm.backtest import run_backtest
from btc_mm.metrics import compute_report
from btc_mm.simulator import MakerSimulator
from btc_mm.strategy import MicropriceEventDrivenStrategy, MidPriceStrategy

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

LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

configs = [
    ("Phase 2 (mid, time-driven)",
     MidPriceStrategy(size=1.0, requote_ms=100)),
    ("Phase 3 (micro, event-driven, thresh=0.3 tick)",
     MicropriceEventDrivenStrategy(size=1.0, fair_move_threshold_ticks=0.3,
                                   spread_filter_ticks=3, tick_size=0.1)),
    ("Phase 3 (micro, event-driven, thresh=0.1 tick)",
     MicropriceEventDrivenStrategy(size=1.0, fair_move_threshold_ticks=0.1,
                                   spread_filter_ticks=3, tick_size=0.1)),
]

reports = []
for name, strat in configs:
    sim = MakerSimulator(
        fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS,
    )
    t0 = time.time()
    summary = run_backtest(
        sim, strat, OB_PATH, TRADES_PATHS,
        start_ts=START, end_ts=END,
        pnl_snapshot_ms=60_000, progress_every=None,
    )
    r = compute_report(
        summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE,
        bbo_path=BBO_PATH, adverse_horizons_ms=(1_000, 10_000, 60_000),
    )
    reports.append((name, r, time.time() - t0))
    print(f"  [{name}]  fills={r.fills['n_fills']}  PnL={r.total_pnl_usdt:+.2f}  "
          f"Sharpe={r.sharpe:+.2f}  adv1s={r.adverse['1000ms']['all_mean']:+.3f}bps  "
          f"({time.time()-t0:.0f}s)")

print()
print("=" * 100)
print(f"{'metric':<28} | " + " | ".join(f"{n[:30]:>30}" for n, _, _ in reports))
print("-" * 100)

def row(label, fmt, getter):
    vals = [fmt.format(getter(r)) for _, r, _ in reports]
    print(f"{label:<28} | " + " | ".join(f"{v:>30}" for v in vals))

row("fills",              "{:,}",       lambda r: r.fills["n_fills"])
row("turnover (USDT)",    "{:,.0f}",    lambda r: r.turnover["notional_usdt"])
row("turnover × capital", "{:.1f}×",    lambda r: r.turnover["turnover_x"])
row("rebate (USDT)",      "{:+.2f}",    lambda r: r.fills["rebate_usdt"])
row("trading PnL (ex reb)","{:+.2f}",   lambda r: r.total_pnl_usdt - r.fills["rebate_usdt"])
row("total PnL (USDT)",   "{:+.2f}",    lambda r: r.total_pnl_usdt)
row("return (%)",         "{:+.4f}%",   lambda r: r.return_pct)
row("Sharpe (annl.)",     "{:+.2f}",    lambda r: r.sharpe if r.sharpe else 0)
row("max drawdown",       "{:.2f}",     lambda r: r.max_dd_usdt)
row("peak leverage",      "{:.2f}×",    lambda r: r.inventory["peak_leverage_x"])
row("final inv",          "{:+.1f}",    lambda r: r.inventory["final_inv"])
row("adverse 1s (bps)",   "{:+.3f}",    lambda r: r.adverse["1000ms"]["all_mean"])
row("adverse 10s (bps)",  "{:+.3f}",    lambda r: r.adverse["10000ms"]["all_mean"])
row("adverse 60s (bps)",  "{:+.3f}",    lambda r: r.adverse["60000ms"]["all_mean"])
print("=" * 100)

# Cost decomposition
print("\nCost decomposition (bps per USDT traded):")
for name, r, _ in reports:
    notional = r.turnover["notional_usdt"]
    if notional == 0: continue
    rebate_bps = r.fills["rebate_usdt"] / notional * 10_000
    trading_bps = (r.total_pnl_usdt - r.fills["rebate_usdt"]) / notional * 10_000
    net_bps = r.total_pnl_usdt / notional * 10_000
    print(f"  {name[:50]:<50}  rebate {rebate_bps:+.2f} / adverse {trading_bps:+.2f} / net {net_bps:+.2f}")
