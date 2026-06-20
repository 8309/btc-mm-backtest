"""TrendTakerOverlayStrategy validation sweep.

Default sweep:
  entry_score={0.65,0.75}
  max_taker_pos={300,600}
  per_trade_risk_usdt={500,1000}

Use --days all for the 31-day pass after a 7-day winner is identified.
Outputs go to results/trend_taker_overlay/.
"""
from __future__ import annotations

import argparse
import math
import socket
import time
from datetime import date, datetime, timedelta
from multiprocessing import Pool, cpu_count
from pathlib import Path

import polars as pl

CAPITAL = 500_000.0
CONTRACT_SIZE = 0.01
LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)
ALL_DAYS = [f"2026-01-{d:02d}" for d in range(1, 32)]


def _parse_day_range(spec: str) -> list[str]:
    if not spec or spec == "all":
        return list(ALL_DAYS)
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            out.extend(range(int(start), int(end) + 1))
        else:
            out.append(int(part))
    return [f"2026-01-{d:02d}" for d in sorted(set(out)) if 1 <= d <= 31]


def _paths_for_day(day_str: str) -> tuple[Path, list[Path]]:
    d = date.fromisoformat(day_str)
    ob = Path(f"data/processed/ob/{day_str}.parquet")
    trades = [
        Path(f"data/processed/trades/{(d + timedelta(days=i)).isoformat()}.parquet")
        for i in (0, 1)
    ]
    return ob, [p for p in trades if p.exists()]


def _parse_float_list(spec: str) -> list[float]:
    return [float(x.strip()) for x in spec.split(",") if x.strip()]


def run_one(args: tuple[str, float, float, float]) -> dict | None:
    day_str, entry_score, max_taker_pos, per_trade_risk = args
    from btc_mm.backtest import run_backtest
    from btc_mm.metrics import compute_report
    from btc_mm.simulator import MakerSimulator
    from btc_mm.strategy import TrendTakerOverlayStrategy

    start = int(datetime.fromisoformat(f"{day_str}T00:00:00+00:00").timestamp() * 1000)
    end = start + 24 * 60 * 60 * 1000
    ob, trades = _paths_for_day(day_str)
    if not ob.exists() or not trades:
        print(f"[skip] missing data for {day_str}", flush=True)
        return None

    strat = TrendTakerOverlayStrategy(
        entry_score=entry_score,
        max_taker_pos=max_taker_pos,
        per_trade_risk_usdt=per_trade_risk,
    )
    sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
    t0 = time.time()
    summary = run_backtest(
        sim, strat, ob, trades,
        start_ts=start, end_ts=end,
        pnl_snapshot_ms=60_000,
        progress_every=None,
    )
    elapsed = time.time() - t0
    r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)
    config = f"entry={entry_score:.2f}|pos={max_taker_pos:.0f}|risk={per_trade_risk:.0f}"
    print(
        f"[{config} {day_str}]"
        f" pnl={r.total_pnl_usdt:+10.2f}"
        f" dd={r.max_dd_usdt:9.2f}"
        f" inv={r.inventory['peak_abs_inv']:8.1f}"
        f" maker={r.fills['n_fills']:7}"
        f" taker={r.taker['n_taker_fills']:5}"
        f" fee={r.taker['fee_usdt']:8.2f}"
        f" ({elapsed:.0f}s)",
        flush=True,
    )
    return {
        "config": config,
        "entry_score": entry_score,
        "max_taker_pos": max_taker_pos,
        "per_trade_risk_usdt": per_trade_risk,
        "day": day_str,
        "total_pnl": r.total_pnl_usdt,
        "return_pct": r.return_pct,
        "max_dd_usdt": r.max_dd_usdt,
        "peak_abs_inv": r.inventory["peak_abs_inv"],
        "peak_lvg": r.inventory["peak_leverage_x"],
        "maker_fills": r.fills["n_fills"],
        "taker_fills": r.taker["n_taker_fills"],
        "taker_fee_usdt": r.taker["fee_usdt"],
        "turnover_x": r.turnover["turnover_x"],
        "intraday_sharpe": r.sharpe,
        "runtime_s": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", default="1-7")
    parser.add_argument("--entry-scores", default="0.65,0.75")
    parser.add_argument("--max-pos", default="300,600")
    parser.add_argument("--risks", default="500,1000")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    days = _parse_day_range(args.days)
    entry_scores = _parse_float_list(args.entry_scores)
    max_positions = _parse_float_list(args.max_pos)
    risks = _parse_float_list(args.risks)
    jobs = [
        (day, entry, max_pos, risk)
        for entry in entry_scores
        for max_pos in max_positions
        for risk in risks
        for day in days
    ]
    workers = args.workers if args.workers > 0 else min(len(jobs), cpu_count())
    host = socket.gethostname()

    print(
        f"### trend-taker overlay sweep days={args.days} "
        f"configs={len(entry_scores) * len(max_positions) * len(risks)} "
        f"sims={len(jobs)} workers={workers}",
        flush=True,
    )

    out_dir = Path("results/trend_taker_overlay")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"sweep_{host}.parquet"

    rows: list[dict] = []
    t0 = time.time()
    with Pool(processes=workers) as pool:
        for row in pool.imap_unordered(run_one, jobs):
            if row is not None:
                rows.append(row)
                pl.DataFrame(rows).write_parquet(out_path, compression="zstd")

    print(f"\nTotal wallclock: {(time.time() - t0) / 60:.1f} min", flush=True)
    if not rows:
        return

    df = pl.DataFrame(rows)
    agg = (
        df.group_by("config")
        .agg([
            pl.col("total_pnl").sum().alias("sum_pnl"),
            pl.col("total_pnl").mean().alias("mean_daily_pnl"),
            pl.col("total_pnl").std().alias("std_daily_pnl"),
            (pl.col("total_pnl") > 0).sum().alias("wins"),
            pl.col("max_dd_usdt").max().alias("worst_dd"),
            pl.col("peak_lvg").max().alias("max_lvg"),
            pl.col("taker_fills").sum().alias("sum_taker_fills"),
            pl.col("taker_fee_usdt").sum().alias("sum_taker_fee"),
        ])
        .with_columns(
            (pl.col("mean_daily_pnl") / pl.col("std_daily_pnl") * math.sqrt(365)).alias("ann_sr")
        )
        .sort("sum_pnl", descending=True)
    )
    pl.Config.set_tbl_width_chars(220)
    pl.Config.set_tbl_cols(12)
    pl.Config.set_float_precision(2)
    print("\nAggregate:", flush=True)
    print(agg, flush=True)
    print(f"\nResults: {out_path}", flush=True)


if __name__ == "__main__":
    main()
