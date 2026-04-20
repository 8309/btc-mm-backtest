"""Full-day Phase 4 hard (size=1, max=10) to confirm risk cap works all day.

Saves pickle + plot same as fullday_phase2_vs_phase3.py.
Expected: PnL small-negative to slightly positive, peak leverage ≤ 1.0×.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

from btc_mm.backtest import run_backtest
from btc_mm.metrics import compute_report
from btc_mm.plots import plot_summary
from btc_mm.simulator import MakerSimulator
from btc_mm.strategy import InventoryAwareStrategy

OB_PATH = "data/processed/ob/2026-01-01.parquet"
TRADES_PATHS = [
    "data/processed/trades/2026-01-01.parquet",
    "data/processed/trades/2026-01-02.parquet",
]
BBO_PATH = "data/processed/eda/bbo_1s_2026-01-01.parquet"
OUT_DIR = Path("results/summaries")
PLOT_DIR = Path("results/fullday")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

CAPITAL = 10_000.0
CONTRACT_SIZE = 0.01
START = 1_767_225_600_000
END = START + 24 * 60 * 60 * 1000

LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

name = "Phase 4 hard (size=1, max=10)"
strat = InventoryAwareStrategy(
    size=1.0, max_position_contracts=10.0, skew_mode="hard",
    fair_move_threshold_ticks=0.1, spread_filter_ticks=3, tick_size=0.1,
)
sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)

print(f"### {name} — full day 2026-01-01 UTC", flush=True)
t0 = time.time()
summary = run_backtest(
    sim, strat, OB_PATH, TRADES_PATHS,
    start_ts=START, end_ts=END,
    pnl_snapshot_ms=60_000, progress_every=1_000_000,
)
print(f"  elapsed {(time.time()-t0)/60:.1f} min", flush=True)

pkl = OUT_DIR / "phase4_hard_s1_m10.pkl"
with pkl.open("wb") as f:
    pickle.dump(summary, f)
print(f"  saved {pkl}", flush=True)

r = compute_report(
    summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE,
    bbo_path=BBO_PATH, adverse_horizons_ms=(1_000, 10_000, 60_000),
)
print(r.pretty(), flush=True)

png = plot_summary(summary, PLOT_DIR / "phase4_hard_s1_m10.png",
                   title=name, bucket_ms=300_000)
print(f"  plot: {png}", flush=True)
