"""Analyze intraday PnL curves and simulate daily-stop levels post-hoc.

Input:  results/intraday_baseline/pnl_{day}.parquet (from dump_intraday_pnl.py)
Output: stdout — per-day drawdown shape + stop-level table

Stop-loss model (simple upper-bound):
    If min(pnl) over the day <= -threshold → day_pnl_with_stop = -threshold
    Else                                   → day_pnl_with_stop = final_pnl

This approximates "halt + flatten at mid" without modeling the flatten
cost itself. Real implementation loses a bit more on the flatten (crosses
spread on exit inventory), so these are best-case numbers.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import polars as pl

DAYS = [f"2026-01-{d:02d}" for d in range(1, 32)]
STOP_LEVELS = [10_000, 15_000, 20_000, 25_000, 30_000, 40_000, 50_000]
IN_DIR = Path("results/intraday_baseline")


def _load(day: str) -> pl.DataFrame:
    p = IN_DIR / f"pnl_{day}.parquet"
    return pl.read_parquet(p)


def _fmt_ts(ts: int) -> str:
    return datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%H:%M")


def per_day_shape(day: str) -> dict:
    df = _load(day).with_columns(
        pl.col("pnl").cum_max().alias("peak"),
    ).with_columns(
        (pl.col("pnl") - pl.col("peak")).alias("drawdown"),
    )
    final_pnl = df["pnl"][-1]
    min_pnl = df["pnl"].min()
    min_idx = df["pnl"].arg_min()
    trough_ts = df["ts"][min_idx]
    max_pnl = df["pnl"].max()
    max_idx = df["pnl"].arg_max()
    peak_ts = df["ts"][max_idx]
    max_dd = df["drawdown"].min()
    max_dd_idx = df["drawdown"].arg_min()
    max_dd_ts = df["ts"][max_dd_idx]

    # Time-quantile PnL checkpoints (UTC minute-of-day)
    q_idx = [0, 360, 720, 1080, 1439]  # 00:00, 06:00, 12:00, 18:00, 23:59
    q_idx = [i for i in q_idx if i < len(df)]
    checkpoints = [(df["ts"][i], df["pnl"][i]) for i in q_idx]

    return {
        "day": day,
        "final_pnl": final_pnl,
        "max_pnl": max_pnl,
        "peak_utc": _fmt_ts(peak_ts),
        "min_pnl": min_pnl,
        "trough_utc": _fmt_ts(trough_ts),
        "max_dd_peak_to_trough": max_dd,
        "max_dd_utc": _fmt_ts(max_dd_ts),
        "checkpoints": checkpoints,
    }


def simulate_stop(day: str, threshold: float) -> tuple[float, str | None]:
    """Return (realized_day_pnl, hit_time_utc or None)."""
    df = _load(day)
    breach_mask = df["pnl"] <= -threshold
    if breach_mask.any():
        breach_idx = breach_mask.arg_true()[0]
        hit_ts = df["ts"][breach_idx]
        return -threshold, _fmt_ts(hit_ts)
    return df["pnl"][-1], None


def main():
    print("=" * 100)
    print("Intraday PnL shape — baseline (skew=0, base_size=20, cap 1500/2500)")
    print("=" * 100)
    for day in DAYS:
        s = per_day_shape(day)
        print(
            f"\n{day}  final=${s['final_pnl']:+10.2f}  "
            f"peak=${s['max_pnl']:+10.2f} @ {s['peak_utc']}  "
            f"trough=${s['min_pnl']:+10.2f} @ {s['trough_utc']}  "
            f"peak→trough=${s['max_dd_peak_to_trough']:+10.2f} @ {s['max_dd_utc']}"
        )
        cps = "  ".join(
            f"{_fmt_ts(ts)}=${pnl:+9.0f}" for ts, pnl in s["checkpoints"]
        )
        print(f"  curve:  {cps}")

    print("\n" + "=" * 100)
    print("Daily-stop simulation (halt on min pnl ≤ −threshold; assume flatten at −threshold)")
    print("=" * 100)

    rows = []
    for thr in STOP_LEVELS:
        per_day = []
        total = 0.0
        for day in DAYS:
            pnl, hit = simulate_stop(day, thr)
            per_day.append((day, pnl, hit))
            total += pnl
        rows.append((thr, total, per_day))

    # Header
    header = f"\n{'threshold':>10}  {'7-day sum':>12}  " + "  ".join(
        f"{d[-5:]:>11}" for d in DAYS
    )
    print(header)
    print("-" * len(header))
    # Baseline row (no stop)
    baseline_days = []
    baseline_total = 0.0
    for day in DAYS:
        df = _load(day)
        fp = df["pnl"][-1]
        baseline_days.append((day, fp, None))
        baseline_total += fp
    base_str = "  ".join(
        f"${pnl:+9.0f} " for _, pnl, _ in baseline_days
    )
    print(f"{'no stop':>10}  ${baseline_total:+11.0f}  {base_str}")
    for thr, total, per_day in rows:
        day_str = "  ".join(
            f"${pnl:+9.0f}{'*' if hit else ' '}" for _, pnl, hit in per_day
        )
        print(f"${thr:>9,}  ${total:+11.0f}  {day_str}")

    print("\n* = stop triggered that day")

    # Hit-time detail for stop that most improves sum
    best_thr, best_total, best_days = max(rows, key=lambda r: r[1])
    print(f"\nBest stop: -${best_thr:,}  → 7-day sum = ${best_total:+,.0f}  "
          f"(baseline ${baseline_total:+,.0f}, improvement ${best_total - baseline_total:+,.0f})")
    print("  Hit times at this threshold:")
    for day, pnl, hit in best_days:
        marker = f" HIT at {hit}" if hit else ""
        print(f"    {day}: realized ${pnl:+,.0f}{marker}")


if __name__ == "__main__":
    main()
