"""Dump per-minute PnL + per-fill rows for days 01-07 baseline.

Purpose: see exactly when the −$61k on day 07 bleeds out (and the −$14k on
day 06), so we can size a daily-loss-stop correctly without trial and error.

Baseline config matches §20.12 SR-king: MidPrice-like quoting via
MultiLevelSkewStrategy with skew_coef=0, base_size=20, cap 1500/2500, no
OFI, no σ-adaptive, no toxicity. (This is the config that produced the
+$18,207 / $73k-DD 7-day baseline we keep trying to beat.)

Outputs (per day):
    results/intraday_baseline/pnl_{day}.parquet   — one row per 60s snapshot
    results/intraday_baseline/fills_{day}.parquet — one row per fill
"""
from __future__ import annotations

import argparse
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


def run_one(day_str: str) -> dict | None:
    from btc_mm.backtest import run_backtest
    from btc_mm.simulator import MakerSimulator
    from btc_mm.strategy import MultiLevelSkewStrategy

    iso = f"{day_str}T00:00:00+00:00"
    start = int(datetime.fromisoformat(iso).timestamp() * 1000)
    end = start + 24 * 60 * 60 * 1000

    ob, trades = _paths_for_day(day_str)
    if not ob.exists() or not trades:
        print(f"[{day_str}] SKIP (missing data)", flush=True)
        return None

    t0 = time.time()
    sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
    strat = MultiLevelSkewStrategy(**BASE_STRAT_KWARGS)
    summary = run_backtest(
        sim, strat, ob, trades,
        start_ts=start, end_ts=end,
        pnl_snapshot_ms=60_000, progress_every=None,
    )
    dt = time.time() - t0

    out_dir = Path("results/intraday_baseline")
    out_dir.mkdir(parents=True, exist_ok=True)

    pnl_df = pl.DataFrame(summary["pnl_samples"])
    pnl_df.write_parquet(out_dir / f"pnl_{day_str}.parquet", compression="zstd")

    fills = [
        {
            "order_id": f.order_id,
            "ts": f.ts,
            "side": f.side,
            "price": f.price,
            "size": f.size,
            "rebate": f.rebate,
        }
        for f in summary["fills"]
    ]
    fills_df = pl.DataFrame(fills)
    fills_df.write_parquet(out_dir / f"fills_{day_str}.parquet", compression="zstd")

    final_pnl = pnl_df.select(pl.col("pnl").last()).item() if len(pnl_df) else 0.0
    print(
        f"[{day_str}]  fills={len(fills):>7}  final_pnl=${final_pnl:+10.2f}  "
        f"snapshots={len(pnl_df):>5}  ({dt:.0f}s)",
        flush=True,
    )

    return {"day": day_str, "final_pnl": final_pnl, "n_fills": len(fills),
            "n_snapshots": len(pnl_df), "runtime_s": dt}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=str, default="1-7")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    days = _parse_day_range(args.days)
    host = socket.gethostname()
    n_workers = args.workers if args.workers > 0 else min(len(days), cpu_count())

    t0 = time.time()
    print(f"### intraday PnL dump (baseline skew=0) @ ${CAPITAL:,.0f}", flush=True)
    print(f"    Host: {host}  days: {args.days} ({len(days)})  workers: {n_workers}", flush=True)
    print("", flush=True)

    with Pool(processes=n_workers) as pool:
        for _ in pool.imap_unordered(run_one, days):
            pass

    wall = time.time() - t0
    print(f"\nTotal wallclock: {wall/60:.1f} min", flush=True)
    print(f"Output dir: results/intraday_baseline/", flush=True)


if __name__ == "__main__":
    main()
