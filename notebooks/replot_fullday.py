"""Regenerate full-day plots from pickled summaries.

Use this to iterate on plot styles / bucket sizes / titles WITHOUT re-running
the 60-90 minute backtest.

Summaries are written by `fullday_phase2_vs_phase3.py` under
results/summaries/<slug>.pkl.
"""
from __future__ import annotations

import pickle
from pathlib import Path

from btc_mm.metrics import compute_report
from btc_mm.plots import plot_comparison, plot_summary

SUMMARIES_DIR = Path("results/summaries")
PLOT_DIR = Path("results/fullday")
BBO_PATH = "data/processed/eda/bbo_1s_2026-01-01.parquet"
CAPITAL = 10_000.0
CONTRACT_SIZE = 0.01

# (slug, pretty name) — extend as we save more strategies
NAMES = {
    "phase2_baseline": "Phase 2 baseline (mid)",
    "phase3_micro_thresh01": "Phase 3 micro (thresh=0.1)",
}

PLOT_DIR.mkdir(parents=True, exist_ok=True)

loaded: dict[str, dict] = {}
for slug, name in NAMES.items():
    pkl = SUMMARIES_DIR / f"{slug}.pkl"
    if not pkl.exists():
        print(f"  skip {slug} (missing {pkl})")
        continue
    with pkl.open("rb") as f:
        summary = pickle.load(f)
    loaded[name] = summary

    # Per-strategy plot + pretty report
    print(f"\n### {name}")
    r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE,
                       bbo_path=BBO_PATH, adverse_horizons_ms=(1_000, 10_000, 60_000))
    print(r.pretty())
    out = plot_summary(summary, PLOT_DIR / f"{slug}.png",
                       title=name, bucket_ms=300_000)
    print(f"  -> {out}")

if len(loaded) >= 2:
    out = plot_comparison(
        loaded, out_path=PLOT_DIR / "comparison.png",
        title="Phase 2 vs Phase 3 — full day 2026-01-01 UTC",
        bucket_ms=300_000,
    )
    print(f"\ncomparison: {out}")
else:
    print("\nNeed ≥2 summaries for comparison plot.")
