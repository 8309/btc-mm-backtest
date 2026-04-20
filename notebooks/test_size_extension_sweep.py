"""Baseline size extension sweep: does SR keep climbing past s=15?

§20.11 showed SR climbs monotonically from 0.65 (s=1) → 0.91 (s=15) with
no visible saturation. But fill rate per contract decays to 18% at s=15,
suggesting book depth will eventually kill SR. This sweep extends to
s∈{3, 5, 10, 20, 30, 50} to find the actual saturation point.

Key insight: capital only affects post-hoc leverage / ROI reporting, NOT
sim behavior. So we run ONE sim per size, then report metrics across
multiple capital levels {50k, 100k, 200k, 500k, 1M}.

Design: 6 sizes × 8 windows = 48 configs, ~7-8 min parallel.
Post-processing: 5 capital levels × 6 sizes = 30 (SR, lvg, ROI) cells.
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool, cpu_count
from pathlib import Path

import polars as pl

CONTRACT_SIZE = 0.01
LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

WINDOWS = [
    ("2026-01-01T00:00:00Z", "D1 00:00 calm"),
    ("2026-01-01T17:00:00Z", "D1 17:00 spike"),
    ("2026-01-07T08:00:00Z", "D7 handover"),
    ("2026-01-11T14:00:00Z", "D11 Sun"),
    ("2026-01-14T20:00:00Z", "D14 US eve"),
    ("2026-01-21T02:00:00Z", "D21 Asia AM"),
    ("2026-01-25T12:00:00Z", "D25 Sun mid"),
    ("2026-01-30T16:00:00Z", "D30 EOM"),
]

SIZES = [3, 5, 10, 20, 30, 50]
CAPITAL_LEVELS = [50_000, 100_000, 200_000, 500_000, 1_000_000]


def _parse_iso(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)


def _paths_for_window(start_ts: int):
    d = datetime.fromtimestamp(start_ts / 1000, tz=timezone.utc).date()
    ob = Path(f"data/processed/ob/{d.isoformat()}.parquet")
    trades = [Path(f"data/processed/trades/{(d + timedelta(days=i)).isoformat()}.parquet")
              for i in (0, 1)]
    trades = [p for p in trades if p.exists()]
    return ob, trades


def run_one_window(window_idx: int) -> list[dict]:
    from btc_mm.backtest import run_backtest
    from btc_mm.simulator import MakerSimulator
    from btc_mm.strategy import MidPriceStrategy

    iso, desc = WINDOWS[window_idx]
    start = _parse_iso(iso)
    end = start + 60 * 60 * 1000
    ob, trades = _paths_for_window(start)
    if not ob.exists() or not trades:
        print(f"[w{window_idx}] skip {desc}", flush=True)
        return []

    rows = []
    for size in SIZES:
        sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
        t0 = time.time()
        strat = MidPriceStrategy(size=float(size), requote_ms=100)
        summary = run_backtest(
            sim, strat, ob, trades,
            start_ts=start, end_ts=end,
            pnl_snapshot_ms=60_000, progress_every=None,
        )
        dt = time.time() - t0
        # Extract metrics WITHOUT compute_report (we need raw for multi-capital view)
        fills = summary["fills"]
        pnl_samples = summary["pnl_samples"]
        final_mid = summary.get("final_mid", 0.0) or 0.0

        total_pnl = float(pnl_samples[-1]["pnl"]) if pnl_samples else 0.0

        # Peak absolute inventory (in contracts)
        if pnl_samples:
            inv_series = [s["inventory"] for s in pnl_samples]
            peak_abs_inv = max(abs(i) for i in inv_series)
        else:
            peak_abs_inv = 0.0
        peak_notional = peak_abs_inv * final_mid * CONTRACT_SIZE

        # Max drawdown
        if pnl_samples:
            pnl_seq = [s["pnl"] for s in pnl_samples]
            running_max = 0.0
            max_dd = 0.0
            for p in pnl_seq:
                if p > running_max:
                    running_max = p
                dd = running_max - p
                if dd > max_dd:
                    max_dd = dd
        else:
            max_dd = 0.0

        rows.append({
            "window": desc, "size": size,
            "fills": len(fills),
            "total_pnl": total_pnl,
            "peak_notional_usdt": peak_notional,   # capital-agnostic
            "peak_abs_inv": peak_abs_inv,
            "max_dd": max_dd,
            "final_mid": final_mid,
        })
        print(
            f"[w{window_idx}] {desc:<18} s={size:<3}  "
            f"fills={len(fills):>5}  "
            f"PnL={total_pnl:+9.2f}  "
            f"notional=${peak_notional:>9.0f}  "
            f"dd=${max_dd:7.0f}  ({dt:.0f}s)",
            flush=True,
        )
    return rows


def _post_process(all_rows: list[dict]) -> None:
    """Produce SR × ROI × Lvg tables for multiple capital levels."""
    df = pl.DataFrame(all_rows)

    print("\n" + "=" * 120, flush=True)
    print("Per-size summary (capital-agnostic metrics)", flush=True)
    print("=" * 120, flush=True)
    per_size = df.group_by("size").agg([
        pl.sum("total_pnl").alias("sum_pnl"),
        pl.mean("total_pnl").alias("mean_pnl"),
        pl.std("total_pnl").alias("std_pnl"),
        (pl.col("total_pnl") > 0).sum().alias("wins"),
        pl.max("peak_notional_usdt").alias("max_notional"),
        pl.max("peak_abs_inv").alias("max_inv"),
        pl.max("max_dd").alias("max_dd"),
        pl.mean("fills").alias("avg_fills"),
    ]).with_columns([
        (pl.col("mean_pnl") / pl.col("std_pnl") * math.sqrt(8)).alias("SR_proxy"),
        (pl.col("avg_fills") / pl.col("size").cast(pl.Float64)).alias("fills_per_contract"),
    ]).sort("size")
    pl.Config.set_float_precision(2)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_width_chars(220)
    print(per_size, flush=True)

    # Cross-capital view: for each (size, capital) pair, compute lvg% and ROI%
    print("\n" + "=" * 120, flush=True)
    print("Cross-capital leverage (peak_notional / capital)", flush=True)
    print("=" * 120, flush=True)
    lvg_cells = []
    for row in per_size.iter_rows(named=True):
        sz = row["size"]
        notional = row["max_notional"]
        sum_pnl = row["sum_pnl"]
        sr = row["SR_proxy"]
        cell = {"size": sz, "SR": sr, "sum_pnl": sum_pnl, "max_notional": notional}
        for cap in CAPITAL_LEVELS:
            cell[f"lvg_{cap//1000}k"] = notional / cap
            cell[f"roi%_{cap//1000}k"] = sum_pnl / cap * 100
        lvg_cells.append(cell)

    lvg_df = pl.DataFrame(lvg_cells)
    # Leverage matrix
    print("\nLvg matrix (size × capital):", flush=True)
    lvg_cols = ["size", "SR", "max_notional"] + [f"lvg_{c//1000}k" for c in CAPITAL_LEVELS]
    print(lvg_df.select(lvg_cols), flush=True)

    # ROI matrix
    print("\nROI%/8h matrix (size × capital):", flush=True)
    roi_cols = ["size", "SR", "sum_pnl"] + [f"roi%_{c//1000}k" for c in CAPITAL_LEVELS]
    print(lvg_df.select(roi_cols), flush=True)

    # Production sweet spot: SR ranked, lvg ≤ 10× at some capital
    print("\n" + "=" * 120, flush=True)
    print("Production-acceptable configs (lvg ≤ 10× at reported capital)", flush=True)
    print("=" * 120, flush=True)
    prod_rows = []
    for row in lvg_cells:
        for cap in CAPITAL_LEVELS:
            lvg = row[f"lvg_{cap//1000}k"]
            roi = row[f"roi%_{cap//1000}k"]
            if lvg <= 10.0:
                prod_rows.append({
                    "size": row["size"], "capital": cap,
                    "SR": row["SR"], "lvg": lvg, "roi%/8h": roi,
                    "sum_pnl": row["sum_pnl"],
                })
    if prod_rows:
        prod_df = pl.DataFrame(prod_rows).sort("SR", descending=True)
        print(prod_df, flush=True)


def main():
    t0 = time.time()
    n_workers = min(len(WINDOWS), cpu_count())
    n_configs = len(WINDOWS) * len(SIZES)
    print(
        f"### Baseline size extension sweep "
        f"({n_workers} workers, {len(WINDOWS)} win × {len(SIZES)} sizes = {n_configs} configs)",
        flush=True,
    )

    all_rows: list[dict] = []
    with Pool(processes=n_workers) as pool:
        for rows in pool.imap_unordered(run_one_window, range(len(WINDOWS))):
            all_rows.extend(rows)
            if all_rows:
                Path("results/size_extension").mkdir(parents=True, exist_ok=True)
                pl.DataFrame(all_rows).write_parquet(
                    "results/size_extension/size_sweep_extended.parquet",
                    compression="zstd",
                )

    print(f"\nTotal runtime: {(time.time() - t0) / 60:.1f} min", flush=True)
    _post_process(all_rows)


if __name__ == "__main__":
    main()
