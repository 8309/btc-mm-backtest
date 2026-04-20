"""Baseline MidPriceStrategy size stress test @ 100k capital.

Phase 5.2 scale sweep (§20) revealed R5 (base size=5) has SR 0.80 > original
R1 size=1 SR 0.65 — baseline's first real improvement since §17. Question:
does SR keep climbing with size, or saturate / degrade?

Hypothesis: SR peaks around size 5-10, then declines due to:
  (a) lvg grows linearly → at size 15/20 even 100k can't hold
  (b) adverse selection scales nonlinearly (bigger quote = more picked off)
  (c) market liquidity at touch limits us (OKX BTC-USDT-SWAP has ~2k
      contracts at touch typically, size=20 is 1% of book)

Design: 6 sizes × 8 windows = 48 configs (~7 min parallel 8-worker)

  sizes = [1, 3, 5, 8, 10, 15]

Capital fixed at 100k for comparable leverage reporting.
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool, cpu_count
from pathlib import Path

import polars as pl

CAPITAL = 100_000.0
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

SIZES = [1, 3, 5, 8, 10, 15]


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
    from btc_mm.metrics import compute_report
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
        sim = MakerSimulator(
            fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS
        )
        t0 = time.time()
        strat = MidPriceStrategy(size=float(size), requote_ms=100)
        summary = run_backtest(
            sim, strat, ob, trades,
            start_ts=start, end_ts=end,
            pnl_snapshot_ms=60_000, progress_every=None,
        )
        dt = time.time() - t0
        r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)
        rows.append({
            "window": desc, "size": size,
            "fills": r.fills["n_fills"],
            "total_pnl": r.total_pnl_usdt,
            "peak_lvg": r.inventory["peak_leverage_x"],
            "max_dd": r.max_dd_usdt,
            "peak_inv": r.inventory.get("peak_abs_inv", 0.0),
        })
        print(
            f"[w{window_idx}] {desc:<18} s={size:<3}  "
            f"fills={r.fills['n_fills']:>5}  "
            f"PnL={r.total_pnl_usdt:+9.2f}  "
            f"lvg={r.inventory['peak_leverage_x']:5.2f}x  "
            f"dd=${r.max_dd_usdt:6.0f}  ({dt:.0f}s)",
            flush=True,
        )
    return rows


def main():
    t0 = time.time()
    n_workers = min(len(WINDOWS), cpu_count())
    n_configs = len(WINDOWS) * len(SIZES)
    print(
        f"### Baseline size stress test @ ${CAPITAL:,.0f}  "
        f"({n_workers} workers, {len(WINDOWS)} win × {len(SIZES)} sizes = {n_configs} configs)",
        flush=True,
    )

    all_rows: list[dict] = []
    with Pool(processes=n_workers) as pool:
        for rows in pool.imap_unordered(run_one_window, range(len(WINDOWS))):
            all_rows.extend(rows)
            if all_rows:
                Path("results/baseline_size").mkdir(parents=True, exist_ok=True)
                pl.DataFrame(all_rows).write_parquet(
                    "results/baseline_size/size_sweep_100k.parquet",
                    compression="zstd",
                )

    print(f"\nTotal runtime: {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pl.DataFrame(all_rows)

    print("\n" + "=" * 100, flush=True)
    print(f"Baseline size sweep @ ${CAPITAL:,.0f} — sorted by SR proxy", flush=True)
    print("=" * 100, flush=True)
    agg = df.group_by("size").agg([
        pl.sum("total_pnl").alias("sum"),
        pl.mean("total_pnl").alias("mean"),
        pl.median("total_pnl").alias("median"),
        pl.std("total_pnl").alias("std"),
        (pl.col("total_pnl") > 0).sum().alias("wins"),
        pl.mean("peak_lvg").alias("avg_lvg"),
        pl.max("peak_lvg").alias("max_lvg"),
        pl.max("max_dd").alias("max_dd"),
        pl.mean("fills").alias("avg_fills"),
    ]).with_columns([
        (pl.col("mean") / pl.col("std") * math.sqrt(8)).alias("SR_proxy"),
        (pl.col("sum") / CAPITAL * 100).alias("total_roi_pct"),
    ]).sort("size")   # natural order for curve reading
    pl.Config.set_float_precision(2)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_width_chars(200)
    print(agg, flush=True)

    print("\nPnL matrix ($):", flush=True)
    print(df.pivot(values="total_pnl", index="window", on="size"), flush=True)

    print("\nPeak leverage matrix (×):", flush=True)
    print(df.pivot(values="peak_lvg", index="window", on="size"), flush=True)

    # Saturation analysis: PnL scaling vs size
    print("\n" + "=" * 100, flush=True)
    print("PnL scaling vs size (vs linear expectation)", flush=True)
    print("=" * 100, flush=True)
    base_sum = agg.filter(pl.col("size") == 1).select("sum").item()
    print(f"Base (size=1) sum: ${base_sum:.2f}", flush=True)
    scale = agg.select([
        pl.col("size"),
        pl.col("sum"),
        (pl.col("sum") / base_sum).alias("pnl_ratio"),
        (pl.col("size").cast(pl.Float64)).alias("linear_expected_ratio"),
        ((pl.col("sum") / base_sum) / pl.col("size").cast(pl.Float64)).alias("efficiency"),
        pl.col("SR_proxy"),
    ])
    print(scale, flush=True)


if __name__ == "__main__":
    main()
