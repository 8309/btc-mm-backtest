"""Phase 5.1 parameter sweep (post predicate-pushdown speedup).

5 variants × 8 windows = 40 configs. With pushdown, D14/D30 now ~50s each.
Parallel 8 workers → max per worker = 5 × ~50s = ~4 min.

Hypothesis: Phase 5.1 A (cap 15/25, OFI 0.3) broke even (+$0). Previous data
suggests two levers to unlock more PnL:
  - Looser cap (30/50): let strategy ride D14/D30 trends longer
  - Stronger OFI (0.6): more aggressive signal-driven center bias

Sweep:
  R : P5b reference (no OFI, cap 15/25)
  A : OFI 0.3, cap 15/25                (= previous P5.1 A)
  B : OFI 0.6, cap 15/25                (stronger OFI only)
  C : OFI 0.3, cap 30/50                (looser cap only)
  D : OFI 0.6, cap 30/50                (both — expect highest PnL, higher lvg)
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

STRATEGIES = [
    ("R (no OFI)",   dict(enable_ofi=False)),
    ("A ofi=.3 c=25", dict(enable_ofi=True, ofi_bias_coef_ticks=0.3,
                           max_pos_soft_contracts=15, max_pos_hard_contracts=25)),
    ("B ofi=.6 c=25", dict(enable_ofi=True, ofi_bias_coef_ticks=0.6,
                           max_pos_soft_contracts=15, max_pos_hard_contracts=25)),
    ("C ofi=.3 c=50", dict(enable_ofi=True, ofi_bias_coef_ticks=0.3,
                           max_pos_soft_contracts=30, max_pos_hard_contracts=50)),
    ("D ofi=.6 c=50", dict(enable_ofi=True, ofi_bias_coef_ticks=0.6,
                           max_pos_soft_contracts=30, max_pos_hard_contracts=50)),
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
    from btc_mm.backtest import run_backtest
    from btc_mm.metrics import compute_report
    from btc_mm.simulator import MakerSimulator
    from btc_mm.strategy import MultiLevelSkewStrategy

    iso, desc = WINDOWS[window_idx]
    start = _parse_iso(iso)
    end = start + 60 * 60 * 1000
    ob, trades = _paths_for_window(start)
    if not ob.exists() or not trades:
        print(f"[w{window_idx}] skip {desc}", flush=True)
        return []

    rows = []
    for name, kwargs in STRATEGIES:
        sim = MakerSimulator(
            fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS
        )
        t0 = time.time()
        strat = MultiLevelSkewStrategy(base_size=1.0, n_levels=1, **kwargs)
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
            f"[w{window_idx}] {desc:<18} {name:<16}  "
            f"fills={r.fills['n_fills']:>5}  "
            f"PnL={r.total_pnl_usdt:+8.2f}  "
            f"lvg={r.inventory['peak_leverage_x']:.2f}x  "
            f"dd=${r.max_dd_usdt:.0f}  ({dt:.0f}s)",
            flush=True,
        )
    return rows


def main():
    t0 = time.time()
    n_workers = min(len(WINDOWS), cpu_count())
    print(f"### Phase 5.1 sweep ({n_workers} workers, {len(WINDOWS)} win × {len(STRATEGIES)} strat)",
          flush=True)

    all_rows: list[dict] = []
    with Pool(processes=n_workers) as pool:
        for rows in pool.imap_unordered(run_one_window, range(len(WINDOWS))):
            all_rows.extend(rows)
            if all_rows:
                Path("results/phase51_sweep").mkdir(parents=True, exist_ok=True)
                pl.DataFrame(all_rows).write_parquet(
                    "results/phase51_sweep/comparison_sweep_8win.parquet",
                    compression="zstd",
                )

    print(f"\nTotal runtime: {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pl.DataFrame(all_rows)

    print("\n" + "=" * 100, flush=True)
    print("Phase 5.1 sweep (sorted by SR proxy)", flush=True)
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

    # Combined ranking with baseline + other historical runs
    print("\n" + "=" * 100, flush=True)
    print("Full ranking vs baseline / P4v2 / previous phases", flush=True)
    print("=" * 100, flush=True)
    dfs = [df.select("window", "strategy", "total_pnl", "peak_lvg", "max_dd")]
    for p in ["results/phase4_v2/comparison_3strat_8win.parquet",
              "results/phase5/comparison_phase5_8win.parquet",
              "results/phase5b/comparison_phase5b_8win.parquet",
              "results/phase51/comparison_phase51_8win.parquet"]:
        if Path(p).exists():
            dfs.append(pl.read_parquet(p).select(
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
