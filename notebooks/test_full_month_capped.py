"""Full-month backtest: MidPrice s=20 + inventory cap (hard 2500 contracts) @ $500k.

Hypothesis after MidPrice run (14/31 days = -$211k / -42%):
  Runaway inventory on trending days is the fatal flaw. If we add a hard
  cap at 2500 contracts (= 3× lvg at $500k capital), do we salvage the
  strategy without sacrificing too much alpha?

We use `MultiLevelSkewStrategy` configured to exactly mimic MidPrice behavior
EXCEPT for the cap:
  - base_size=20                    (same quote size as MidPrice)
  - skew_coef_ticks=0               (no skew → same price as MidPrice mid)
  - enable_ofi=False                (no OFI bias → same mid)
  - n_levels=1                      (single level quote)
  - inside_threshold_ticks=999      (disable inside-spread → always join BBO)
  - requote_ms=100                  (match MidPrice)
  - max_pos_soft=1500, hard=2500    ★ NEW safety net

Max position analysis at $500k capital:
  peak_lvg = inv × 0.01 × price / capital
          = 2500 × 0.01 × $60k / $500k = 3.0×   (hard cap)
  peak_lvg at soft = 1500 × 0.01 × $60k / $500k = 1.8×

Compare vs MidPrice baseline (14-day partial):
  If this version makes it to end-of-month with better PnL, cap works.
  If still blows up, we need skew/unwind not just cap.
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

# Strategy params: MidPrice-like but with inventory cap
STRAT_KWARGS = dict(
    base_size=20.0,
    skew_coef_ticks=0.0,             # disable skew
    enable_ofi=False,                 # disable OFI
    n_levels=1,
    inside_threshold_ticks=999,       # disable inside-spread (always join BBO)
    requote_ms=100,
    fair_move_threshold_ticks=0.0,    # requote on any mid change (match MidPrice)
    max_pos_soft_contracts=1500.0,
    max_pos_hard_contracts=2500.0,
    spread_filter_ticks=100,          # don't pause for wide spread
)

ALL_DAYS = [f"2026-01-{d:02d}" for d in range(1, 32)]


def _parse_day_range(spec: str) -> list[str]:
    """Parse '--days' spec into list of day strings.

    Formats:
        '1-10'       → days 1..10
        '5,7,15'     → days 5, 7, 15
        '1-5,20-25'  → combined
        'all' or '' → all 31 days
    """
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


def run_one_day(day_str: str) -> dict | None:
    from btc_mm.backtest import run_backtest
    from btc_mm.metrics import compute_report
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
    strat = MultiLevelSkewStrategy(**STRAT_KWARGS)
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
        f"inv={r.inventory['peak_abs_inv']:>6.0f}  "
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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--days",
        type=str,
        default="all",
        help="Day range: 'all', '1-10', '5,7,15', '1-5,20-25'",
    )
    parser.add_argument(
        "--output-suffix",
        type=str,
        default="",
        help="Append to output parquet filename (e.g. '_machine2')",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of workers (0 = auto = cpu_count())",
    )
    args = parser.parse_args()

    days = _parse_day_range(args.days)
    host = socket.gethostname()
    suffix = args.output_suffix or f"_{host}"
    n_workers = args.workers if args.workers > 0 else min(len(days), cpu_count())

    t0 = time.time()
    print(
        f"### Full-month backtest: CAPPED MidPrice s=20 cap=1500/2500 @ ${CAPITAL:,.0f}",
        flush=True,
    )
    print(f"    Host: {host}  days: {args.days}  slice={len(days)} days", flush=True)
    print(
        f"    Strategy: MSK skew=0 ofi=OFF, base_size=20, "
        f"max_pos soft=1500 hard=2500",
        flush=True,
    )
    print(
        f"    {len(days)} days × 1 strategy = {len(days)} configs, {n_workers} workers",
        flush=True,
    )
    print(f"    Max possible lvg at cap=2500: 3.0×")
    print(f"    Output: results/full_month/capped_s20_cap2500_500k_daily{suffix}.parquet")
    print("", flush=True)

    out_path = f"results/full_month/capped_s20_cap2500_500k_daily{suffix}.parquet"

    all_rows: list[dict] = []
    with Pool(processes=n_workers) as pool:
        for row in pool.imap_unordered(run_one_day, days):
            if row is not None:
                all_rows.append(row)
                Path("results/full_month").mkdir(parents=True, exist_ok=True)
                pl.DataFrame(all_rows).write_parquet(out_path, compression="zstd")

    print(
        f"\nTotal runtime: {(time.time() - t0) / 60:.1f} min "
        f"({n_workers} workers)",
        flush=True,
    )

    df = pl.DataFrame(all_rows).sort("day")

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
        f"Full-month summary: CAPPED s=20 cap=1500/2500 @ ${CAPITAL:,.0f}",
        flush=True,
    )
    print("=" * 100, flush=True)
    print(f"  Total PnL:          ${total_pnl:+,.2f}  ({total_pnl/CAPITAL*100:+.3f}% of capital)", flush=True)
    print(f"  Mean daily PnL:     ${mean_daily:+,.2f}", flush=True)
    print(f"  Std daily PnL:      ${std_daily:,.2f}", flush=True)
    print(f"  Wins / days:        {wins} / {df.height}", flush=True)
    sr_str = f"{daily_sharpe:+.2f}" if daily_sharpe is not None else "n/a"
    print(f"  Daily Sharpe (√365): {sr_str}", flush=True)
    print(f"  Max lvg (any day):  {max_lvg:.2f}×  (theoretical cap 3.00×)", flush=True)
    print(f"  Max DD (any day):   ${max_dd:,.2f}  ({max_dd/CAPITAL*100:.2f}% of capital)", flush=True)
    print(f"  Total fills:        {total_fills:,}", flush=True)
    print(f"  Total rebate:       ${total_rebate:+,.2f}", flush=True)
    print(
        f"  Monthly turnover:   {total_turnover_x:.0f}× capital  "
        f"(target >500× → {'✅ PASS' if total_turnover_x > 500 else '❌ FAIL'})",
        flush=True,
    )

    print("\nDaily detail:", flush=True)
    pl.Config.set_float_precision(2)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_width_chars(200)
    print(
        df.select([
            "day", "fills", "total_pnl", "peak_lvg", "peak_abs_inv",
            "max_dd_usdt", "turnover_x", "intraday_sharpe", "runtime_s",
        ]),
        flush=True,
    )


if __name__ == "__main__":
    main()
