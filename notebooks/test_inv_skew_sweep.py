"""Inventory-skew sweep on consecutive days: find the clean AS-lite answer.

Context / hypothesis (see setup-log §20 + §21.3):
  The "SR 王" MidPrice s=20 @ $500k carries no directional alpha — it wins
  rebate vs adverse only on calm windows. On trending days inventory runs
  away, producing 14-day = -$211k (-42%) in the PARTIAL full-month run.

  test_full_month_capped.py added a hard cap (1500/2500) but explicitly
  set skew_coef_ticks=0 — never actually tested inventory skew.

  This script runs the first CLEAN inventory-skew test:
    - base_size=20, OFI OFF, multi-level OFF, inside-spread OFF
    - cap soft=1500 hard=2500 (scaled to s=20 at $500k)
    - sweep skew_coef_ticks ∈ {0.0, 0.005, 0.02, 0.05}

  Interpretation of coef (at inv=1000 contracts):
    0.000  → no skew, = capped baseline (cap-only fallback)
    0.005  → quote shifted 5  ticks = $0.50 from mid
    0.020  → quote shifted 20 ticks = $2.00 from mid
    0.050  → quote shifted 50 ticks = $5.00 from mid (hits max_skew_ticks)

Expected shape of result:
  - skew=0 should roughly replicate the 14-day PARTIAL blowup, minus the
    inventory overshoot the cap prevents — still likely negative.
  - Some skew level should flip daily PnL distribution to ≥ 50% winners
    with bounded DD. If NO coef works, inventory skew alone is not enough
    and we need toxicity filter / full AS (σ²·inv).
"""
from __future__ import annotations

import argparse
import math
import socket
import time
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool, cpu_count
from pathlib import Path

import polars as pl

CAPITAL = 500_000.0
CONTRACT_SIZE = 0.01
LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

# Parameters shared across all skew configs
BASE_STRAT_KWARGS = dict(
    base_size=20.0,
    enable_ofi=False,
    n_levels=1,
    inside_threshold_ticks=999,
    requote_ms=100,
    fair_move_threshold_ticks=0.0,
    max_pos_soft_contracts=1500.0,
    max_pos_hard_contracts=2500.0,
    spread_filter_ticks=100,
    max_skew_ticks=50.0,
)

ALL_DAYS = [f"2026-01-{d:02d}" for d in range(1, 32)]


def _parse_day_range(spec: str) -> list[str]:
    if not spec or spec == "all":
        return list(ALL_DAYS)
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [f"2026-01-{d:02d}" for d in sorted(set(out)) if 1 <= d <= 31]


def _paths_for_day(day_str: str):
    from datetime import date as _date
    d = _date.fromisoformat(day_str)
    ob = Path(f"data/processed/ob/{d.isoformat()}.parquet")
    trades = [
        Path(f"data/processed/trades/{(d + timedelta(days=i)).isoformat()}.parquet")
        for i in (0, 1)
    ]
    trades = [p for p in trades if p.exists()]
    return ob, trades


def run_one(args: tuple[str, float]) -> dict | None:
    day_str, skew_coef = args
    from btc_mm.backtest import run_backtest
    from btc_mm.metrics import compute_report
    from btc_mm.simulator import MakerSimulator
    from btc_mm.strategy import MultiLevelSkewStrategy

    iso = f"{day_str}T00:00:00+00:00"
    start = int(datetime.fromisoformat(iso).timestamp() * 1000)
    end = start + 24 * 60 * 60 * 1000

    ob, trades = _paths_for_day(day_str)
    if not ob.exists() or not trades:
        print(f"[skew={skew_coef:.3f} {day_str}] SKIP (missing data)", flush=True)
        return None

    t0 = time.time()
    sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
    strat = MultiLevelSkewStrategy(skew_coef_ticks=skew_coef, **BASE_STRAT_KWARGS)
    summary = run_backtest(
        sim, strat, ob, trades,
        start_ts=start, end_ts=end,
        pnl_snapshot_ms=60_000, progress_every=None,
    )
    dt = time.time() - t0
    r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)

    print(
        f"[skew={skew_coef:.3f} {day_str}]  fills={r.fills['n_fills']:>6}  "
        f"PnL=${r.total_pnl_usdt:+10.2f}  "
        f"lvg={r.inventory['peak_leverage_x']:5.2f}x  "
        f"inv={r.inventory['peak_abs_inv']:>6.0f}  "
        f"dd=${r.max_dd_usdt:7.0f}  "
        f"turn={r.turnover['turnover_x']:5.1f}x  "
        f"SR={r.sharpe:+5.2f}  "
        f"({dt:.0f}s)",
        flush=True,
    )

    return {
        "skew_coef": skew_coef,
        "day": day_str,
        "fills": r.fills["n_fills"],
        "total_pnl": r.total_pnl_usdt,
        "return_pct": r.return_pct,
        "peak_lvg": r.inventory["peak_leverage_x"],
        "peak_abs_inv": r.inventory["peak_abs_inv"],
        "final_inv": r.inventory["final_inv"],
        "max_dd_usdt": r.max_dd_usdt,
        "turnover_x": r.turnover["turnover_x"],
        "notional_usdt": r.turnover["notional_usdt"],
        "rebate_usdt": r.fills["rebate_usdt"],
        "intraday_sharpe": r.sharpe,
        "runtime_s": dt,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=str, default="1-7")
    parser.add_argument(
        "--skews",
        type=str,
        default="0.0,0.005,0.02,0.05",
        help="Comma-separated skew_coef_ticks values",
    )
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    days = _parse_day_range(args.days)
    skews = [float(s) for s in args.skews.split(",")]
    host = socket.gethostname()
    jobs = [(d, s) for s in skews for d in days]
    n_workers = args.workers if args.workers > 0 else min(len(jobs), cpu_count())

    t0 = time.time()
    print(
        f"### Inventory-skew sweep  base_size=20 cap=1500/2500 @ ${CAPITAL:,.0f}",
        flush=True,
    )
    print(f"    Host: {host}  days: {args.days} ({len(days)})", flush=True)
    print(f"    Skews: {skews}", flush=True)
    print(f"    Total sims: {len(jobs)}  workers: {n_workers}", flush=True)
    print("", flush=True)

    out_dir = Path("results/inv_skew_sweep")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"sweep_{host}.parquet"

    rows: list[dict] = []
    with Pool(processes=n_workers) as pool:
        for row in pool.imap_unordered(run_one, jobs):
            if row is not None:
                rows.append(row)
                pl.DataFrame(rows).write_parquet(out_path, compression="zstd")

    wall = time.time() - t0
    print(f"\nTotal wallclock: {wall/60:.1f} min", flush=True)

    if not rows:
        return

    df = pl.DataFrame(rows).sort(["skew_coef", "day"])

    # Per-skew aggregate
    print("\n" + "=" * 100, flush=True)
    print(f"Per-skew aggregate ({len(days)} days)", flush=True)
    print("=" * 100, flush=True)

    agg = (
        df.group_by("skew_coef")
        .agg([
            pl.col("total_pnl").sum().alias("sum_pnl"),
            pl.col("total_pnl").mean().alias("mean_daily_pnl"),
            pl.col("total_pnl").std().alias("std_daily_pnl"),
            (pl.col("total_pnl") > 0).sum().alias("wins"),
            pl.col("peak_lvg").max().alias("max_lvg"),
            pl.col("peak_abs_inv").max().alias("max_inv"),
            pl.col("max_dd_usdt").max().alias("worst_dd"),
            pl.col("turnover_x").sum().alias("sum_turnover_x"),
            pl.col("fills").sum().alias("sum_fills"),
        ])
        .with_columns(
            (pl.col("mean_daily_pnl") / pl.col("std_daily_pnl")
             * math.sqrt(365)).alias("ann_sr"),
        )
        .sort("skew_coef")
    )
    pl.Config.set_float_precision(2)
    pl.Config.set_tbl_cols(12)
    pl.Config.set_tbl_rows(20)
    pl.Config.set_tbl_width_chars(220)
    print(agg, flush=True)

    print("\nPer-day detail:", flush=True)
    print(
        df.select([
            "skew_coef", "day", "fills", "total_pnl", "peak_lvg",
            "peak_abs_inv", "max_dd_usdt", "turnover_x", "intraday_sharpe",
        ]),
        flush=True,
    )

    print(f"\nResults: {out_path}", flush=True)


if __name__ == "__main__":
    main()
