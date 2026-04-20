"""Full-day Phase 2 vs Phase 3 comparison with auto-save + plots.

Runs baseline + Phase 3 on full UTC day 2026-01-01, saves each summary to
pickle under results/summaries/, prints metrics, and renders a 4-panel
comparison PNG at the end.

Re-plot without re-running: `notebooks/replot_fullday.py` reads the pickled
summaries and regenerates figures.

Start with: `caffeinate -i bash -c '.venv/bin/python -u notebooks/fullday_phase2_vs_phase3.py' > logs/fullday.log 2>&1 &`

Estimated runtime: 60–90 min total.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

from btc_mm.backtest import run_backtest
from btc_mm.metrics import compute_report
from btc_mm.plots import plot_comparison, plot_summary
from btc_mm.simulator import MakerSimulator
from btc_mm.strategy import MicropriceEventDrivenStrategy, MidPriceStrategy

OB_PATH = "data/processed/ob/2026-01-01.parquet"
TRADES_PATHS = [
    "data/processed/trades/2026-01-01.parquet",
    "data/processed/trades/2026-01-02.parquet",
]
BBO_PATH = "data/processed/eda/bbo_1s_2026-01-01.parquet"
OUT_DIR = Path("results/summaries")
PLOT_DIR = Path("results/fullday")

CAPITAL = 10_000.0
CONTRACT_SIZE = 0.01
START = 1_767_225_600_000                  # UTC 2026-01-01 00:00:00
END = START + 24 * 60 * 60 * 1000          # +24 hours

LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

configs = [
    ("phase2_baseline",
     "Phase 2 baseline (mid, time-driven)",
     MidPriceStrategy(size=1.0, requote_ms=100)),
    ("phase3_micro_thresh01",
     "Phase 3 micro (event-driven, thresh=0.1)",
     MicropriceEventDrivenStrategy(size=1.0, fair_move_threshold_ticks=0.1,
                                   spread_filter_ticks=3, tick_size=0.1)),
]

OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

saved_summaries: dict[str, dict] = {}

for slug, name, strat in configs:
    print(f"\n### {name} — full day 2026-01-01 UTC", flush=True)
    sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
    t0 = time.time()
    summary = run_backtest(
        sim, strat, OB_PATH, TRADES_PATHS,
        start_ts=START, end_ts=END,
        pnl_snapshot_ms=60_000, progress_every=1_000_000,
    )
    dt = time.time() - t0
    print(f"  elapsed {dt/60:.1f} min", flush=True)

    # Persist summary for replotting / re-analysis without rerunning.
    summary_path = OUT_DIR / f"{slug}.pkl"
    with summary_path.open("wb") as f:
        pickle.dump(summary, f)
    print(f"  saved {summary_path}", flush=True)

    r = compute_report(
        summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE,
        bbo_path=BBO_PATH, adverse_horizons_ms=(1_000, 10_000, 60_000),
    )
    print(r.pretty(), flush=True)

    # Per-strategy 4-panel PNG.
    plot_summary(summary, PLOT_DIR / f"{slug}.png",
                 title=name, bucket_ms=300_000)
    print(f"  plot: {PLOT_DIR / f'{slug}.png'}", flush=True)

    saved_summaries[name] = summary

# Overlay comparison.
if len(saved_summaries) >= 2:
    cmp_path = plot_comparison(
        saved_summaries,
        out_path=PLOT_DIR / "comparison.png",
        title="Phase 2 vs Phase 3 — full day 2026-01-01 UTC",
        bucket_ms=300_000,
    )
    print(f"\ncomparison plot: {cmp_path}", flush=True)
