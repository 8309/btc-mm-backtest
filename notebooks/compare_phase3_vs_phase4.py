"""Phase 3 vs Phase 4 comparison.

Key question: does inventory management let us scale size up without blowing
leverage / PnL? size=3 killed baseline (peak leverage 4x, PnL -$2.86).
Phase 4 should hold leverage near MAX_POS boundary.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

from btc_mm.backtest import run_backtest
from btc_mm.metrics import compute_report
from btc_mm.plots import plot_comparison
from btc_mm.simulator import MakerSimulator
from btc_mm.strategy import InventoryAwareStrategy, MicropriceEventDrivenStrategy

OB_PATH = "data/processed/ob/2026-01-01.parquet"
TRADES_PATHS = [
    "data/processed/trades/2026-01-01.parquet",
    "data/processed/trades/2026-01-02.parquet",
]
BBO_PATH = "data/processed/eda/bbo_1s_2026-01-01.parquet"

CAPITAL = 10_000.0
CONTRACT_SIZE = 0.01
START = 1_767_225_600_000
END = START + 60 * 60 * 1000   # 1 hour

LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

configs = [
    ("Phase 3       size=1, no inv cap",
     MicropriceEventDrivenStrategy(size=1.0, fair_move_threshold_ticks=0.1,
                                   spread_filter_ticks=3, tick_size=0.1)),
    ("Phase 4 hard  size=1, max=10",
     InventoryAwareStrategy(size=1.0, max_position_contracts=10.0,
                            skew_mode="hard", fair_move_threshold_ticks=0.1)),
    ("Phase 4 hard  size=3, max=10   ← baseline 炸掉的配置",
     InventoryAwareStrategy(size=3.0, max_position_contracts=10.0,
                            skew_mode="hard", fair_move_threshold_ticks=0.1)),
    ("Phase 4 hard  size=3, max=20",
     InventoryAwareStrategy(size=3.0, max_position_contracts=20.0,
                            skew_mode="hard", fair_move_threshold_ticks=0.1)),
    ("Phase 4 hard  size=5, max=20",
     InventoryAwareStrategy(size=5.0, max_position_contracts=20.0,
                            skew_mode="hard", fair_move_threshold_ticks=0.1)),
    ("Phase 4 linear size=1, max=10 (上次结果)",
     InventoryAwareStrategy(size=1.0, max_position_contracts=10.0,
                            skew_mode="linear", fair_move_threshold_ticks=0.1)),
]

OUT_DIR = Path("results/phase3_vs_phase4_1h")
OUT_DIR.mkdir(parents=True, exist_ok=True)

reports = []
summaries: dict[str, dict] = {}
for name, strat in configs:
    sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
    t0 = time.time()
    summary = run_backtest(sim, strat, OB_PATH, TRADES_PATHS,
                           start_ts=START, end_ts=END,
                           pnl_snapshot_ms=60_000, progress_every=None)
    r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE,
                       bbo_path=BBO_PATH, adverse_horizons_ms=(1_000, 10_000))
    reports.append((name, r, time.time() - t0))
    # Short label (strip the "← ..." annotation) for plot legend
    short = name.split("   ←")[0].strip()
    summaries[short] = summary
    print(f"  {name}")
    print(f"     fills={r.fills['n_fills']}  "
          f"turn={r.turnover['turnover_x']:.1f}×  "
          f"PnL={r.total_pnl_usdt:+.2f}  "
          f"Sharpe={r.sharpe:+.1f}  "
          f"lvg={r.inventory['peak_leverage_x']:.2f}×  "
          f"adv_10s={r.adverse['10000ms']['all_mean']:+.2f}bps  "
          f"({time.time()-t0:.0f}s)")

print()
print("=" * 130)
print(f"{'config':<42} | {'fills':>5} | {'turn×':>6} | {'rebate':>7} | "
      f"{'trade PnL':>9} | {'tot PnL':>8} | {'Sharpe':>7} | {'peak lvg':>9} | {'adv 10s':>7}")
print("-" * 130)
for name, r, _ in reports:
    print(f"{name:<42} | "
          f"{r.fills['n_fills']:>5,} | "
          f"{r.turnover['turnover_x']:>5.1f}× | "
          f"{r.fills['rebate_usdt']:>+7.2f} | "
          f"{r.total_pnl_usdt - r.fills['rebate_usdt']:>+9.2f} | "
          f"{r.total_pnl_usdt:>+8.2f} | "
          f"{r.sharpe:>+7.1f} | "
          f"{r.inventory['peak_leverage_x']:>8.2f}× | "
          f"{r.adverse['10000ms']['all_mean']:>+7.2f}")
print("=" * 130)

print("\nBps-per-dollar decomposition:")
for name, r, _ in reports:
    notional = r.turnover["notional_usdt"]
    if notional == 0: continue
    rebate_bps = r.fills["rebate_usdt"] / notional * 10_000
    trading_bps = (r.total_pnl_usdt - r.fills["rebate_usdt"]) / notional * 10_000
    net_bps = r.total_pnl_usdt / notional * 10_000
    print(f"  {name:<42}  rebate {rebate_bps:+.2f} / adverse {trading_bps:+.2f} / net {net_bps:+.2f} bps/$")


# Persist summaries first (so we don't lose data on plot crash)
for short_name, summary in summaries.items():
    slug = short_name.lower().replace(" ", "_").replace("=", "").replace(",", "").replace("(", "").replace(")", "")
    with (OUT_DIR / f"{slug}.pkl").open("wb") as f:
        pickle.dump(summary, f)
print(f"\nsummaries saved: {OUT_DIR}/")

# 4-panel overlay plot
out_png = plot_comparison(
    summaries,
    out_path=OUT_DIR / "comparison.png",
    title="Phase 3 vs Phase 4 variants — 1 hour UTC 2026-01-01 00:00",
    bucket_ms=60_000,   # 1-min buckets (1 hour window)
)
print(f"plot saved: {out_png}")
