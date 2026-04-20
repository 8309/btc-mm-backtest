"""Vectorized backtest components using polars + SortedDict.

Scope (Phase 5.2+): MidPriceStrategy baseline only. Phase 5 family (OFI /
inventory skew / multi-level) remains on the legacy sim in `simulator.py`.

Rationale: §20.10 showed baseline s=5 / s=15 @ 100k-200k dominates Phase 5
variants on SR, so the valuable remaining experiments (size × capital ×
latency sensitivity) are all baseline-based. Porting only baseline keeps
the rewrite tractable (~4h work) and correctness-risk low.

Public API:
    build_book_trajectory(ob_path, start_ts, end_ts) -> pl.DataFrame
    run_vectorized_midprice(...) -> dict (compatible with compute_report)
"""
from btc_mm.vectorized.book_trajectory import build_book_trajectory
from btc_mm.vectorized.simulator_vec import run_vectorized_midprice

__all__ = ["build_book_trajectory", "run_vectorized_midprice"]
