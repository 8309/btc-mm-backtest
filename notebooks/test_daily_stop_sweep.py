"""Daily-stop sweep: real-sim verification of post-hoc findings.

Post-hoc analysis on intraday PnL (baseline skew=0) showed daily stop at
−$15k turns 7-day sum from +$18,207 to +$63,052 by truncating day 06 and
day 07. This script implements the stop as a real strategy kwarg
(halt + emergency-flatten at opposite BBO + taker fee) and re-runs the
7-day sweep to verify.

Baseline config matches §20.12 SR-king: base_size=20, cap 1500/2500,
skew_coef=0, OFI off, σ-adaptive off, toxicity off.

Expected outcome: real sim ≈ post-hoc upper bound. Any gap comes from
emergency flatten crossing spread (2 bps taker fee) and the exact tick
at which the halt fires (snapshot resolution vs real per-event).
"""
from __future__ import annotations

import argparse
import math
import socket
import time
from datetime import datetime, timedelta
from multiprocessing import Pool, cpu_count
from pathlib import Path

import polars as pl

CAPITAL = 500_000.0
CONTRACT_SIZE = 0.01
LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

BASE_STRAT_KWARGS = dict(
    base_size=20.0,
    skew_coef_ticks=0.0,
    enable_ofi=False,
    n_levels=1,
    inside_threshold_ticks=999,
    requote_ms=100,
    fair_move_threshold_ticks=0.0,
    max_pos_soft_contracts=1500.0,
    max_pos_hard_contracts=2500.0,
    spread_filter_ticks=100,
    max_skew_ticks=50.0,
    enable_sigma_adaptive=False,
    enable_toxicity=False,
    enable_daily_stop=True,
    daily_stop_taker_fee_bps=2.0,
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
    day_str, stop_usdt = args
    from btc_mm.backtest import run_backtest
    from btc_mm.metrics import compute_report
    from btc_mm.simulator import MakerSimulator
    from btc_mm.strategy import MultiLevelSkewStrategy

    iso = f"{day_str}T00:00:00+00:00"
    start = int(datetime.fromisoformat(iso).timestamp() * 1000)
    end = start + 24 * 60 * 60 * 1000

    ob, trades = _paths_for_day(day_str)
    if not ob.exists() or not trades:
        print(f"[stop=${stop_usdt:.0f} {day_str}] SKIP (missing data)", flush=True)
        return None

    t0 = time.time()
    sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
    # stop_usdt=0 means "no stop" (disable the feature entirely for that run)
    kwargs = dict(BASE_STRAT_KWARGS)
    if stop_usdt <= 0:
        kwargs["enable_daily_stop"] = False
        kwargs["daily_stop_usdt"] = 15_000.0  # dummy, not used
    else:
        kwargs["daily_stop_usdt"] = stop_usdt
    strat = MultiLevelSkewStrategy(**kwargs)
    summary = run_backtest(
        sim, strat, ob, trades,
        start_ts=start, end_ts=end,
        pnl_snapshot_ms=60_000, progress_every=None,
    )
    dt = time.time() - t0
    r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)

    halted = bool(strat._halted)
    tag = f"stop=${stop_usdt:.0f}" if stop_usdt > 0 else "no-stop"
    print(
        f"[{tag:>12} {day_str}]  fills={r.fills['n_fills']:>6}  "
        f"PnL=${r.total_pnl_usdt:+10.2f}  "
        f"halted={'Y' if halted else 'N'}  "
        f"lvg={r.inventory['peak_leverage_x']:5.2f}x  "
        f"inv={r.inventory['peak_abs_inv']:>6.0f}  "
        f"dd=${r.max_dd_usdt:7.0f}  "
        f"turn={r.turnover['turnover_x']:5.1f}x  "
        f"SR={r.sharpe:+5.2f}  "
        f"({dt:.0f}s)",
        flush=True,
    )

    return {
        "daily_stop_usdt": stop_usdt,
        "day": day_str,
        "halted": halted,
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
        "--stops",
        type=str,
        default="0,10000,15000,20000,25000,30000",
        help="Comma-separated daily_stop_usdt values; 0 = no stop (baseline control).",
    )
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    days = _parse_day_range(args.days)
    stops = [float(s) for s in args.stops.split(",")]
    host = socket.gethostname()
    jobs = [(d, s) for s in stops for d in days]
    n_workers = args.workers if args.workers > 0 else min(len(jobs), cpu_count())

    t0 = time.time()
    print(
        f"### daily-stop sweep  base_size=20 cap=1500/2500 @ ${CAPITAL:,.0f}",
        flush=True,
    )
    print(f"    Taker fee: {BASE_STRAT_KWARGS['daily_stop_taker_fee_bps']} bps (for flatten)", flush=True)
    print(f"    Host: {host}  days: {args.days} ({len(days)})", flush=True)
    print(f"    Stop levels ($): {[int(s) for s in stops]}  (0 = no stop)", flush=True)
    print(f"    Total sims: {len(jobs)}  workers: {n_workers}", flush=True)
    print("", flush=True)

    out_dir = Path("results/daily_stop_sweep")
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

    df = pl.DataFrame(rows).sort(["daily_stop_usdt", "day"])

    print("\n" + "=" * 100, flush=True)
    print(f"daily-stop per-level aggregate ({len(days)} days)", flush=True)
    print("=" * 100, flush=True)

    agg = (
        df.group_by("daily_stop_usdt")
        .agg([
            pl.col("total_pnl").sum().alias("sum_pnl"),
            pl.col("total_pnl").mean().alias("mean_daily_pnl"),
            pl.col("total_pnl").std().alias("std_daily_pnl"),
            (pl.col("total_pnl") > 0).sum().alias("wins"),
            pl.col("halted").sum().alias("n_halts"),
            pl.col("peak_lvg").max().alias("max_lvg"),
            pl.col("max_dd_usdt").max().alias("worst_dd"),
            pl.col("turnover_x").sum().alias("sum_turnover_x"),
            pl.col("fills").sum().alias("sum_fills"),
        ])
        .with_columns(
            (pl.col("mean_daily_pnl") / pl.col("std_daily_pnl")
             * math.sqrt(365)).alias("ann_sr"),
        )
        .sort("daily_stop_usdt")
    )
    pl.Config.set_float_precision(2)
    pl.Config.set_tbl_cols(12)
    pl.Config.set_tbl_rows(20)
    pl.Config.set_tbl_width_chars(220)
    print(agg, flush=True)

    print("\nPer-day detail:", flush=True)
    print(
        df.select([
            "daily_stop_usdt", "day", "halted", "fills", "total_pnl",
            "peak_abs_inv", "max_dd_usdt", "turnover_x", "intraday_sharpe",
        ]),
        flush=True,
    )

    print(f"\nResults: {out_path}", flush=True)


if __name__ == "__main__":
    main()
