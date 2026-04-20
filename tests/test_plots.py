"""Smoke tests for plotting — we only verify functions don't crash on
minimal / empty / realistic inputs. Visual regression is manual."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from btc_mm import plots
from btc_mm.simulator import Fill


def _mini_summary(n_samples: int = 10, n_fills: int = 5) -> dict:
    samples = [
        {"ts": i * 60_000 + 1_767_225_600_000,
         "cash": i * 0.1,
         "inventory": (-1) ** i * 2.0,
         "mid": 87_500.0 + i,
         "pnl": i * 0.05}
        for i in range(n_samples)
    ]
    fills = [
        Fill(order_id=i, ts=i * 30_000 + 1_767_225_600_000,
             side="bid" if i % 2 == 0 else "ask",
             price=87_500.0, size=1.0, rebate=0.004)
        for i in range(n_fills)
    ]
    return {"pnl_samples": samples, "fills": fills}


def test_plot_summary_writes_png(tmp_path: Path):
    out = plots.plot_summary(_mini_summary(), tmp_path / "out.png",
                             title="smoke")
    assert out.exists()
    assert out.stat().st_size > 1000  # some real bytes


def test_plot_comparison_writes_png(tmp_path: Path):
    summaries = {
        "strat A": _mini_summary(n_samples=15, n_fills=8),
        "strat B": _mini_summary(n_samples=20, n_fills=12),
    }
    out = plots.plot_comparison(summaries, tmp_path / "cmp.png",
                                title="compare")
    assert out.exists()
    assert out.stat().st_size > 1000


def test_plot_single_panel_on_ax():
    fig, ax = plt.subplots()
    plots.plot_pnl_curve(_mini_summary(), ax=ax, label="one")
    plots.plot_drawdown(_mini_summary(), ax=ax, label="one")
    plt.close(fig)


def test_empty_samples_does_not_crash(tmp_path: Path):
    empty = {"pnl_samples": [], "fills": []}
    out = plots.plot_summary(empty, tmp_path / "empty.png")
    assert out.exists()
