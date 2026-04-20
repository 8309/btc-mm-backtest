"""Full-month backtest: MidPriceStrategy s=20 @ $500k on 31 days of 2026-01.

This is the **final production-spec validation** using the winning config
from §20.12:
    MidPriceStrategy(size=20, requote_ms=100) @ $500,000 USDT
    Latency: md=0.25 + logic=1.0 + net=0.25 = 1.5ms colo

Method B (daily independent parallel):
  - 31 independent daily backtests, inventory resets each day
  - Parallelized 8-worker (31/8 ≈ 4 batches)
  - Expected ~30-45 min wall clock

Per-day output: PnL, SR, max DD, peak lvg, fills, turnover.
Aggregate: monthly Sharpe (√365 annualized), total turnover vs 500× target,
           win rate, cumulative PnL curve.

Outputs:
  results/full_month/mid_s20_cap500k_daily.parquet  — daily rows
  logs/full_month.log                               — run log
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool, cpu_count
from pathlib import Path

import polars as pl

CAPITAL = 500_000.0
CONTRACT_SIZE = 0.01
SIZE = 20.0
REQUOTE_MS = 100
LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

DAYS = [f"2026-01-{d:02d}" for d in range(1, 32)]   # 31 days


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


def run_one_day(day_str: str) -> dict | None:
    from btc_mm.backtest import run_backtest
    from btc_mm.metrics import compute_report
    from btc_mm.simulator import MakerSimulator
    from btc_mm.strategy import MidPriceStrategy

    iso = f"{day_str}T00:00:00+00:00"
    start = int(datetime.fromisoformat(iso).timestamp() * 1000)
    end = start + 24 * 60 * 60 * 1000

    ob, trades = _paths_for_day(day_str)
    if not ob.exists() or not trades:
        print(f"[{day_str}] SKIP (missing data)", flush=True)
        return None

    t0 = time.time()
    sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
    strat = MidPriceStrategy(size=SIZE, requote_ms=REQUOTE_MS)
    summary = run_backtest(
        sim, strat, ob, trades,
        start_ts=start, end_ts=end,
        pnl_snapshot_ms=60_000, progress_every=None,
    )
    dt = time.time() - t0
    r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)

    print(
        f"[{day_str}]  fills={r.fills['n_fills']:>6}  "
        f"PnL=${r.total_pnl_usdt:+10.2f}  "
        f"lvg={r.inventory['peak_leverage_x']:5.2f}x  "
        f"dd=${r.max_dd_usdt:7.0f}  "
        f"turnover={r.turnover['turnover_x']:6.1f}x  "
        f"intraSR={r.sharpe:+5.2f}  "
        f"({dt:.0f}s)",
        flush=True,
    )

    return {
        "day": day_str,
        "fills": r.fills["n_fills"],
        "n_bid_fills": r.fills["n_bid_fills"],
        "n_ask_fills": r.fills["n_ask_fills"],
        "total_pnl": r.total_pnl_usdt,
        "return_pct": r.return_pct,
        "peak_lvg": r.inventory["peak_leverage_x"],
        "peak_abs_inv": r.inventory["peak_abs_inv"],
        "final_inv": r.inventory["final_inv"],
        "max_dd_usdt": r.max_dd_usdt,
        "turnover_x": r.turnover["turnover_x"],
        "notional_usdt": r.turnover["notional_usdt"],
        "rebate_usdt": r.fills["rebate_usdt"],
        "duration_h": r.duration_h,
        "intraday_sharpe": r.sharpe,
        "intraday_calmar": r.calmar,
        "annualized_vol": r.annualized_vol,
        "runtime_s": dt,
    }


def main():
    t0 = time.time()
    n_workers = min(len(DAYS), cpu_count())

    print(
        f"### Full-month backtest: MidPrice s={SIZE:.0f} @ ${CAPITAL:,.0f}",
        flush=True,
    )
    print(
        f"    {len(DAYS)} days × 1 strategy = 31 configs, {n_workers} workers",
        flush=True,
    )
    print(
        f"    Latency: md=0.25 + logic=1.0 + net=0.25 = 1.5ms colo",
        flush=True,
    )
    print("", flush=True)

    all_rows: list[dict] = []
    with Pool(processes=n_workers) as pool:
        for row in pool.imap_unordered(run_one_day, DAYS):
            if row is not None:
                all_rows.append(row)
                Path("results/full_month").mkdir(parents=True, exist_ok=True)
                pl.DataFrame(all_rows).write_parquet(
                    "results/full_month/mid_s20_cap500k_daily.parquet",
                    compression="zstd",
                )

    print(
        f"\nTotal runtime: {(time.time() - t0) / 60:.1f} min "
        f"({n_workers} workers)",
        flush=True,
    )

    df = pl.DataFrame(all_rows).sort("day")

    # ---- Monthly aggregate ----
    total_pnl = float(df["total_pnl"].sum())
    mean_daily = float(df["total_pnl"].mean())
    std_daily = float(df["total_pnl"].std()) if df.height > 1 else 0.0
    wins = int((df["total_pnl"] > 0).sum())
    max_lvg = float(df["peak_lvg"].max())
    max_dd = float(df["max_dd_usdt"].max())
    total_fills = int(df["fills"].sum())
    total_rebate = float(df["rebate_usdt"].sum())
    total_notional = float(df["notional_usdt"].sum())
    total_turnover_x = total_notional / CAPITAL
    daily_sharpe = (mean_daily / std_daily * math.sqrt(365)) if std_daily else None

    print("\n" + "=" * 100, flush=True)
    print(
        f"Full-month summary: MidPrice s={SIZE:.0f} @ ${CAPITAL:,.0f}",
        flush=True,
    )
    print("=" * 100, flush=True)
    print(f"  Total PnL:          ${total_pnl:+,.2f}  ({total_pnl/CAPITAL*100:+.3f}% of capital)", flush=True)
    print(f"  Mean daily PnL:     ${mean_daily:+,.2f}", flush=True)
    print(f"  Std daily PnL:      ${std_daily:,.2f}", flush=True)
    print(f"  Wins / days:        {wins} / {df.height}", flush=True)
    sr_str = f"{daily_sharpe:+.2f}" if daily_sharpe is not None else "n/a"
    print(f"  Daily Sharpe (√365): {sr_str}", flush=True)
    print(f"  Max lvg (any day):  {max_lvg:.2f}×", flush=True)
    print(f"  Max DD (any day):   ${max_dd:,.2f}  ({max_dd/CAPITAL*100:.2f}% of capital)", flush=True)
    print(f"  Total fills:        {total_fills:,}", flush=True)
    print(f"  Total rebate:       ${total_rebate:+,.2f}", flush=True)
    print(
        f"  Monthly turnover:   {total_turnover_x:.0f}× capital  "
        f"(target >500× → {'✅ PASS' if total_turnover_x > 500 else '❌ FAIL'})",
        flush=True,
    )
    print(
        f"  Avg daily turnover: {float(df['turnover_x'].mean()):.1f}× ",
        flush=True,
    )

    # ---- Daily detail table ----
    print("\nDaily detail:", flush=True)
    pl.Config.set_float_precision(2)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_width_chars(200)
    print(
        df.select([
            "day", "fills", "total_pnl", "return_pct",
            "peak_lvg", "max_dd_usdt", "turnover_x",
            "intraday_sharpe", "runtime_s",
        ]),
        flush=True,
    )

    # ---- Cumulative curve ----
    cum = df.with_columns(pl.col("total_pnl").cum_sum().alias("cum_pnl"))
    print("\nCumulative PnL trajectory (daily close):", flush=True)
    print(cum.select(["day", "total_pnl", "cum_pnl"]), flush=True)

    # ---- Win / loss day breakdown ----
    wins_df = df.filter(pl.col("total_pnl") > 0).sort("total_pnl", descending=True)
    losses_df = df.filter(pl.col("total_pnl") < 0).sort("total_pnl")
    print(f"\nTop 5 winning days:", flush=True)
    print(wins_df.head(5).select(["day", "total_pnl", "peak_lvg", "max_dd_usdt"]), flush=True)
    print(f"\nTop 5 losing days:", flush=True)
    print(losses_df.head(5).select(["day", "total_pnl", "peak_lvg", "max_dd_usdt"]), flush=True)


if __name__ == "__main__":
    main()
