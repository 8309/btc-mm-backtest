"""Plotting utilities for backtest output.

Consumes `run_backtest` output (dict with `pnl_samples`, `fills`, ...) and
renders PnL / drawdown / inventory / fill-density to matplotlib axes, or
one-shot PNG files.

All functions are headless-safe (the caller controls the backend).

Two entry points:
    plot_summary(summary, out_path)                 — single backtest, 4 panels
    plot_comparison({"P2": s1, "P3": s2}, out_path) — overlay multiple
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


# ────────────────────────── helpers ──────────────────────────

def _hours_utc(ts_ms: Iterable[int]) -> np.ndarray:
    """Convert ms-epoch array to 'hour of UTC day' floats (0–24)."""
    arr = np.asarray(list(ts_ms), dtype=np.int64)
    return np.array(
        [
            datetime.fromtimestamp(t / 1000, tz=timezone.utc).hour
            + datetime.fromtimestamp(t / 1000, tz=timezone.utc).minute / 60
            + datetime.fromtimestamp(t / 1000, tz=timezone.utc).second / 3600
            for t in arr
        ]
    )


def _samples_to_arrays(samples: list[dict]) -> dict[str, np.ndarray]:
    """Extract time series from pnl_samples list (drops None pnl rows)."""
    if not samples:
        empty = np.array([])
        return {"ts": empty, "hours": empty, "pnl": empty, "inv": empty, "mid": empty}
    ts = np.array([s["ts"] for s in samples], dtype=np.int64)
    pnl = np.array([s["pnl"] if s["pnl"] is not None else np.nan for s in samples])
    inv = np.array([s["inventory"] for s in samples])
    mid = np.array([s["mid"] if s["mid"] is not None else np.nan for s in samples])
    return {"ts": ts, "hours": _hours_utc(ts), "pnl": pnl, "inv": inv, "mid": mid}


def _drawdown(pnl: np.ndarray) -> np.ndarray:
    """Running max − current (positive = drawdown depth)."""
    if pnl.size == 0:
        return pnl
    return np.maximum.accumulate(np.where(np.isnan(pnl), -np.inf, pnl)) - pnl


def _fills_to_buckets(
    fills: list,
    bucket_ms: int,
    t_start: int | None = None,
    t_end: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (bucket_hours, n_fills_per_bucket, notional_per_bucket)."""
    if not fills:
        return np.array([]), np.array([]), np.array([])
    fill_ts = np.array([f.ts for f in fills], dtype=np.int64)
    fill_prices = np.array([f.price for f in fills])
    fill_sizes = np.array([f.size for f in fills])
    # Expand window to include all fills (samples may start after first fill).
    t0 = min(t_start, fill_ts.min()) if t_start is not None else fill_ts.min()
    t1 = max(t_end, fill_ts.max()) if t_end is not None else fill_ts.max()
    edges = np.arange(t0, t1 + bucket_ms, bucket_ms, dtype=np.int64)
    idx = np.clip(np.searchsorted(edges, fill_ts, side="right") - 1, 0, len(edges) - 1)
    n_buckets = len(edges)
    counts = np.bincount(idx, minlength=n_buckets)[:n_buckets]
    notionals = np.bincount(idx, weights=fill_prices * fill_sizes, minlength=n_buckets)[:n_buckets]
    bucket_centers = edges + bucket_ms / 2
    return _hours_utc(bucket_centers), counts, notionals


# ────────────────────────── single-panel plots ──────────────────────────

def plot_pnl_curve(summary: dict, ax=None, label: str | None = None,
                   color=None) -> plt.Axes:
    ax = ax or plt.gca()
    a = _samples_to_arrays(summary["pnl_samples"])
    ax.plot(a["hours"], a["pnl"], linewidth=1.2, label=label, color=color)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)
    ax.set(xlabel="Hour (UTC)", ylabel="PnL (USDT)")
    ax.grid(True, alpha=0.3)
    if label:
        ax.legend(loc="best")
    return ax


def plot_drawdown(summary: dict, ax=None, label: str | None = None,
                  color=None) -> plt.Axes:
    ax = ax or plt.gca()
    a = _samples_to_arrays(summary["pnl_samples"])
    dd = _drawdown(a["pnl"])
    ax.fill_between(a["hours"], 0, -dd, alpha=0.5, label=label, color=color)
    ax.set(xlabel="Hour (UTC)", ylabel="Drawdown (USDT)")
    ax.grid(True, alpha=0.3)
    if label:
        ax.legend(loc="best")
    return ax


def plot_inventory(summary: dict, ax=None, label: str | None = None,
                   color=None, contract_size: float = 0.01) -> plt.Axes:
    ax = ax or plt.gca()
    a = _samples_to_arrays(summary["pnl_samples"])
    ax.plot(a["hours"], a["inv"], linewidth=1.2, label=label, color=color)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)
    ax.set(xlabel="Hour (UTC)", ylabel=f"Inventory (contracts, 1 = {contract_size} BTC)")
    ax.grid(True, alpha=0.3)
    if label:
        ax.legend(loc="best")
    return ax


def plot_fill_density(summary: dict, ax=None, label: str | None = None,
                      color=None, bucket_ms: int = 60_000) -> plt.Axes:
    ax = ax or plt.gca()
    samples = summary["pnl_samples"]
    t0 = samples[0]["ts"] if samples else None
    t1 = samples[-1]["ts"] if samples else None
    hours, counts, _ = _fills_to_buckets(summary["fills"], bucket_ms, t0, t1)
    if hours.size > 0:
        ax.plot(hours, counts, linewidth=1.0, label=label, color=color)
    ax.set(xlabel="Hour (UTC)", ylabel=f"Fills / {bucket_ms / 1000:.0f}s")
    ax.grid(True, alpha=0.3)
    if label:
        ax.legend(loc="best")
    return ax


# ────────────────────────── multi-panel layouts ──────────────────────────

def plot_summary(
    summary: dict,
    out_path: Path | str,
    title: str | None = None,
    bucket_ms: int = 60_000,
) -> Path:
    """4-panel overview for a single backtest."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    plot_pnl_curve(summary, ax=axes[0, 0]);     axes[0, 0].set_title("Cumulative PnL")
    plot_drawdown(summary, ax=axes[0, 1]);      axes[0, 1].set_title("Drawdown (peak−current)")
    plot_inventory(summary, ax=axes[1, 0]);     axes[1, 0].set_title("Inventory")
    plot_fill_density(summary, ax=axes[1, 1], bucket_ms=bucket_ms)
    axes[1, 1].set_title(f"Fills per {bucket_ms / 1000:.0f}s bucket")

    if title:
        fig.suptitle(title, y=1.00, fontsize=13)
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_comparison(
    summaries: dict[str, dict],
    out_path: Path | str,
    title: str | None = None,
    bucket_ms: int = 60_000,
) -> Path:
    """4-panel overlay of multiple strategies. `summaries` = {label: summary, ...}"""
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    cmap = plt.get_cmap("tab10")
    for i, (label, summary) in enumerate(summaries.items()):
        c = cmap(i % 10)
        plot_pnl_curve(summary, ax=axes[0, 0], label=label, color=c)
        plot_drawdown(summary, ax=axes[0, 1], label=label, color=c)
        plot_inventory(summary, ax=axes[1, 0], label=label, color=c)
        plot_fill_density(summary, ax=axes[1, 1], label=label, color=c, bucket_ms=bucket_ms)
    axes[0, 0].set_title("Cumulative PnL")
    axes[0, 1].set_title("Drawdown (peak−current)")
    axes[1, 0].set_title("Inventory")
    axes[1, 1].set_title(f"Fills per {bucket_ms / 1000:.0f}s bucket")

    if title:
        fig.suptitle(title, y=1.00, fontsize=13)
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return out
