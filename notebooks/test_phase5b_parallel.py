"""Phase 5.0b 8-window backtest, parallelized via multiprocessing.Pool.

Each worker handles one window (all strategies on that window), then returns
rows. Main process merges and saves a single parquet. Expected ~3× speedup
vs sequential (bottleneck = D14/D30 ~ 12 min each, now run in parallel).

Notes on pickling:
  - Workers can't receive lambdas → strategy definitions are plain dicts of
    MultiLevelSkewStrategy kwargs. Each worker instantiates its own.
  - On macOS, `spawn` is the default start method; guarded by
    `if __name__ == "__main__"` to avoid re-import side effects.
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool, cpu_count
from pathlib import Path

import polars as pl

CAPITAL = 10_000.0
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

# Strategies as (name, kwargs) — pickleable. Workers instantiate themselves.
STRATEGIES = [
    ("P5b n=1", dict(base_size=1.0, n_levels=1)),
    ("P5b n=2", dict(base_size=1.0, n_levels=2,
                     level_spacing_ticks=1.0, size_multiplier=1.5)),
]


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
    """Worker: run all strategies on a single window, return rows."""
    # Re-import inside worker (safest on spawn)
    from btc_mm.backtest import run_backtest
    from btc_mm.metrics import compute_report
    from btc_mm.simulator import MakerSimulator
    from btc_mm.strategy import MultiLevelSkewStrategy

    iso, desc = WINDOWS[window_idx]
    start = _parse_iso(iso)
    end = start + 60 * 60 * 1000
    ob, trades = _paths_for_window(start)
    if not ob.exists() or not trades:
        print(f"[worker {window_idx}] !!! skip {desc}: missing data", flush=True)
        return []

    rows = []
    for name, kwargs in STRATEGIES:
        sim = MakerSimulator(
            fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS
        )
        t0 = time.time()
        strat = MultiLevelSkewStrategy(**kwargs)
        summary = run_backtest(
            sim, strat, ob, trades,
            start_ts=start, end_ts=end,
            pnl_snapshot_ms=60_000, progress_every=None,
        )
        dt = time.time() - t0
        r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)
        rows.append({
            "window": desc, "strategy": name,
            "fills": r.fills["n_fills"],
            "total_pnl": r.total_pnl_usdt,
            "peak_lvg": r.inventory["peak_leverage_x"],
            "max_dd": r.max_dd_usdt,
        })
        print(
            f"[worker {window_idx}] {desc:<18} {name:<10}  "
            f"fills={r.fills['n_fills']:>5}  "
            f"PnL={r.total_pnl_usdt:+8.2f}  "
            f"lvg={r.inventory['peak_leverage_x']:.2f}x  "
            f"dd=${r.max_dd_usdt:.0f}  ({dt:.0f}s)",
            flush=True,
        )
    return rows


def main():
    t_global = time.time()
    n_workers = min(len(WINDOWS), cpu_count())
    print(f"### Phase 5.0b parallel backtest ({n_workers} workers, "
          f"{len(WINDOWS)} windows × {len(STRATEGIES)} strategies)", flush=True)

    all_rows: list[dict] = []
    with Pool(processes=n_workers) as pool:
        for rows in pool.imap_unordered(run_one_window, range(len(WINDOWS))):
            all_rows.extend(rows)
            # Incremental save after each window completes
            if all_rows:
                Path("results/phase5b").mkdir(parents=True, exist_ok=True)
                pl.DataFrame(all_rows).write_parquet(
                    "results/phase5b/comparison_phase5b_8win.parquet",
                    compression="zstd",
                )

    elapsed = (time.time() - t_global) / 60
    print(f"\nTotal runtime: {elapsed:.1f} min", flush=True)

    df = pl.DataFrame(all_rows)
    df.write_parquet(
        "results/phase5b/comparison_phase5b_8win.parquet", compression="zstd"
    )

    # Aggregate (sorted by SR proxy)
    print("\n" + "=" * 100, flush=True)
    print("Phase 5.0b aggregate (8 windows)", flush=True)
    print("=" * 100, flush=True)
    agg = df.group_by("strategy").agg([
        pl.sum("total_pnl").alias("sum"),
        pl.mean("total_pnl").alias("mean"),
        pl.median("total_pnl").alias("median"),
        pl.std("total_pnl").alias("std"),
        (pl.col("total_pnl") > 0).sum().alias("wins"),
        pl.mean("peak_lvg").alias("avg_lvg"),
        pl.max("peak_lvg").alias("max_lvg"),
        pl.max("max_dd").alias("max_dd"),
    ]).with_columns(
        (pl.col("mean") / pl.col("std") * math.sqrt(8)).alias("SR_proxy")
    ).sort("SR_proxy", descending=True)
    pl.Config.set_float_precision(2)
    pl.Config.set_tbl_cols(12)
    print(agg, flush=True)

    print("\nPnL matrix:", flush=True)
    print(df.pivot(values="total_pnl", index="window", on="strategy"), flush=True)

    # Head-to-head vs baseline / P4v2 / Phase 5.0 MVP
    print("\n" + "=" * 100, flush=True)
    print("Head-to-head vs baseline / P4v2 / Phase 5.0 (from earlier runs)", flush=True)
    print("=" * 100, flush=True)
    p4_path = Path("results/phase4_v2/comparison_3strat_8win.parquet")
    p5_path = Path("results/phase5/comparison_phase5_8win.parquet")
    dfs = [df.select("window", "strategy", "total_pnl", "peak_lvg", "max_dd")]
    if p4_path.exists():
        dfs.append(pl.read_parquet(p4_path).select(
            "window", "strategy", "total_pnl", "peak_lvg", "max_dd"))
    if p5_path.exists():
        dfs.append(pl.read_parquet(p5_path).select(
            "window", "strategy", "total_pnl", "peak_lvg", "max_dd"))
    all_df = pl.concat(dfs)

    agg_all = all_df.group_by("strategy").agg([
        pl.sum("total_pnl").alias("sum"),
        pl.mean("total_pnl").alias("mean"),
        pl.std("total_pnl").alias("std"),
        (pl.col("total_pnl") > 0).sum().alias("wins"),
        pl.max("peak_lvg").alias("max_lvg"),
        pl.max("max_dd").alias("max_dd"),
    ]).with_columns(
        (pl.col("mean") / pl.col("std") * math.sqrt(8)).alias("SR_proxy")
    ).sort("SR_proxy", descending=True)
    print(agg_all, flush=True)


if __name__ == "__main__":
    main()
