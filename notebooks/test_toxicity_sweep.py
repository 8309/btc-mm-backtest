"""Toxicity-filter sweep: does backing off from informed flow save day 05/07?

Follow-up to the Phase 5.3 σ-adaptive sweep, which failed: every σ coef lost
money and breached the $73k DD threshold. Diagnosis: on trending days, the
real problem is adverse selection from informed flow, not inventory per se.
Inventory pins at the 2500 cap either way; σ just gates fills.

Design (Phase 5.4, aligned with user 2026-04-21):
    - EWMA of signed taker volume (+ buys, − sells), halflife 30s
    - tox = tox_signed / tox_abs, clamped to [-1, +1]
    - When tox > threshold → widen asks by `toxicity_widen_ticks`
    - When tox < -threshold → widen bids by same amount
    - skew_coef=0 (baseline winner from both prior sweeps); cap 1500/2500 kept
    - OFI off, σ-adaptive off, n_levels=1, inside-spread off

Baseline to beat (linear skew=0 over 7 days):
    sum_pnl = +$18,207, worst_dd = $73,029, 5/7 wins

Verdict:
    A toxicity threshold wins iff it beats +$18,207 in sum_pnl AND has
    ≤$73k worst_dd. If NO threshold beats baseline, toxicity-widen also
    fails as written and we escalate to asymmetric cap or a different
    toxicity trigger (e.g. microprice drift).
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
    enable_toxicity=True,
    toxicity_halflife_ms=30_000,
    toxicity_widen_ticks=5.0,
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
    day_str, thr = args
    from btc_mm.backtest import run_backtest
    from btc_mm.metrics import compute_report
    from btc_mm.simulator import MakerSimulator
    from btc_mm.strategy import MultiLevelSkewStrategy

    iso = f"{day_str}T00:00:00+00:00"
    start = int(datetime.fromisoformat(iso).timestamp() * 1000)
    end = start + 24 * 60 * 60 * 1000

    ob, trades = _paths_for_day(day_str)
    if not ob.exists() or not trades:
        print(f"[tox={thr:.2f} {day_str}] SKIP (missing data)", flush=True)
        return None

    t0 = time.time()
    sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
    strat = MultiLevelSkewStrategy(toxicity_threshold=thr, **BASE_STRAT_KWARGS)
    summary = run_backtest(
        sim, strat, ob, trades,
        start_ts=start, end_ts=end,
        pnl_snapshot_ms=60_000, progress_every=None,
    )
    dt = time.time() - t0
    r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)

    print(
        f"[tox={thr:.2f} {day_str}]  fills={r.fills['n_fills']:>6}  "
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
        "toxicity_threshold": thr,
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
        "--thresholds",
        type=str,
        default="0.0,0.3,0.5,0.7",
        help="Comma-separated toxicity_threshold values in [0, 1]",
    )
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    days = _parse_day_range(args.days)
    thresholds = [float(s) for s in args.thresholds.split(",")]
    host = socket.gethostname()
    jobs = [(d, t) for t in thresholds for d in days]
    n_workers = args.workers if args.workers > 0 else min(len(jobs), cpu_count())

    t0 = time.time()
    print(
        f"### toxicity-filter sweep  base_size=20 cap=1500/2500 @ ${CAPITAL:,.0f}",
        flush=True,
    )
    print(
        f"    toxicity halflife = {BASE_STRAT_KWARGS['toxicity_halflife_ms']/1000:.0f}s  "
        f"widen = {BASE_STRAT_KWARGS['toxicity_widen_ticks']:.1f} ticks  "
        f"skew_coef = {BASE_STRAT_KWARGS['skew_coef_ticks']}",
        flush=True,
    )
    print(f"    Host: {host}  days: {args.days} ({len(days)})", flush=True)
    print(f"    Thresholds: {thresholds}", flush=True)
    print(f"    Total sims: {len(jobs)}  workers: {n_workers}", flush=True)
    print("", flush=True)

    out_dir = Path("results/toxicity_sweep")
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

    df = pl.DataFrame(rows).sort(["toxicity_threshold", "day"])

    print("\n" + "=" * 100, flush=True)
    print(f"toxicity per-threshold aggregate ({len(days)} days)", flush=True)
    print("=" * 100, flush=True)

    agg = (
        df.group_by("toxicity_threshold")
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
        .sort("toxicity_threshold")
    )
    pl.Config.set_float_precision(2)
    pl.Config.set_tbl_cols(12)
    pl.Config.set_tbl_rows(20)
    pl.Config.set_tbl_width_chars(220)
    print(agg, flush=True)

    print("\nPer-day detail:", flush=True)
    print(
        df.select([
            "toxicity_threshold", "day", "fills", "total_pnl", "peak_lvg",
            "peak_abs_inv", "max_dd_usdt", "turnover_x", "intraday_sharpe",
        ]),
        flush=True,
    )

    print(f"\nResults: {out_path}", flush=True)


if __name__ == "__main__":
    main()
