"""Multi-hour / multi-day sampler.

Runs Phase 2 baseline + Phase 3 (thresh=0.1) + Phase 4 (hard size=1 max=10) on
a curated set of 1-hour windows spanning the month — different days,
different times-of-day, different activity regimes. Produces a table that
tells us whether Phase 3 > baseline is a robust finding or a single-day fluke.

Adverse analysis is skipped for windows where no BBO cache exists (only day-01
has one). To compare adverse across windows, build BBO caches first.

Output: results/multi_hour/summary.parquet

Runtime: ~6-10 min depending on window activity (Phase 3 is slower in busy hours).
"""
from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from btc_mm.backtest import run_backtest
from btc_mm.metrics import compute_report
from btc_mm.simulator import MakerSimulator
from btc_mm.strategy import (
    InventoryAwareStrategy,
    MicropriceEventDrivenStrategy,
    MidPriceStrategy,
)

CAPITAL = 10_000.0
CONTRACT_SIZE = 0.01
LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

OUT_DIR = Path("results/multi_hour")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Windows: (UTC start, description) — all 1-hour durations
# Picked for regime diversity: quiet/busy, weekday/weekend, different sessions
WINDOWS = [
    ("2026-01-01T00:00:00Z", "day1 midnight (calm, our prior smoke)"),
    ("2026-01-01T17:00:00Z", "day1 17:00 (EDA showed 17:30 spike here)"),
    ("2026-01-07T08:00:00Z", "day7 Asian/Euro handover"),
    ("2026-01-11T14:00:00Z", "day11 Sun (weekend, low activity)"),
    ("2026-01-14T20:00:00Z", "day14 US evening"),
    ("2026-01-21T02:00:00Z", "day21 Asian morning"),
    ("2026-01-25T12:00:00Z", "day25 Sun midday"),
    ("2026-01-30T16:00:00Z", "day30 end-of-month busy"),
]


def parse_iso(s: str) -> int:
    """Return ms-epoch UTC."""
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return int(dt.timestamp() * 1000)


def paths_for_window(start_ts_ms: int, end_ts_ms: int) -> tuple[Path, list[Path]]:
    """Return (ob_path, trades_paths) for a window.

    OB files are UTC-dated → use the UTC day of start.
    Trades files are SGT-dated (UTC+8) → UTC day D is covered by
    SGT files D and D+1. Load both to be safe.
    """
    start = datetime.fromtimestamp(start_ts_ms / 1000, tz=timezone.utc)
    d = start.date()
    ob_path = Path(f"data/processed/ob/{d.isoformat()}.parquet")
    trades = []
    for offset in (0, 1):
        p = Path(f"data/processed/trades/{(d + timedelta(days=offset)).isoformat()}.parquet")
        if p.exists():
            trades.append(p)
    return ob_path, trades


def bbo_path_for_day(start_ts_ms: int) -> Path | None:
    start = datetime.fromtimestamp(start_ts_ms / 1000, tz=timezone.utc)
    p = Path(f"data/processed/eda/bbo_1s_{start.date().isoformat()}.parquet")
    return p if p.exists() else None


STRATEGIES = {
    "P2 baseline": lambda: MidPriceStrategy(size=1.0, requote_ms=100),
    "P3 micro": lambda: MicropriceEventDrivenStrategy(
        size=1.0, fair_move_threshold_ticks=0.1, spread_filter_ticks=3, tick_size=0.1),
    "P4 hard s=1 m=10": lambda: InventoryAwareStrategy(
        size=1.0, max_position_contracts=10.0, skew_mode="hard",
        fair_move_threshold_ticks=0.1, tick_size=0.1),
}


rows = []
for iso_start, desc in WINDOWS:
    start_ts = parse_iso(iso_start)
    end_ts = start_ts + 60 * 60 * 1000
    ob, trades = paths_for_window(start_ts, end_ts)
    bbo = bbo_path_for_day(start_ts)
    if not ob.exists() or not trades:
        print(f"\n[skip] {iso_start} {desc}: missing data files")
        continue
    print(f"\n### {iso_start}  {desc}")

    for strat_name, factory in STRATEGIES.items():
        sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
        strat = factory()
        t0 = time.time()
        summary = run_backtest(
            sim, strat, ob, trades,
            start_ts=start_ts, end_ts=end_ts,
            pnl_snapshot_ms=60_000, progress_every=None,
        )
        dt = time.time() - t0
        r = compute_report(
            summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE,
            bbo_path=bbo, adverse_horizons_ms=(1_000, 10_000) if bbo else (),
        )
        notional = max(r.turnover["notional_usdt"], 1.0)
        row = {
            "window": iso_start,
            "desc": desc,
            "strategy": strat_name,
            "fills": r.fills["n_fills"],
            "turnover_x": r.turnover["turnover_x"],
            "total_pnl": r.total_pnl_usdt,
            "sharpe": r.sharpe if r.sharpe is not None else float("nan"),
            "max_dd": r.max_dd_usdt,
            "peak_lvg": r.inventory["peak_leverage_x"],
            "final_inv": r.inventory["final_inv"],
            "net_bps": r.total_pnl_usdt / notional * 10_000,
            "adv_1s_bps": r.adverse.get("1000ms", {}).get("all_mean") if bbo else None,
            "elapsed_s": dt,
        }
        rows.append(row)
        print(f"  {strat_name:<18}  fills={r.fills['n_fills']:>5}  "
              f"PnL={r.total_pnl_usdt:+8.2f}  Sharpe={r.sharpe if r.sharpe else float('nan'):+6.1f}  "
              f"net={row['net_bps']:+.3f}bps  lvg={r.inventory['peak_leverage_x']:.2f}x  ({dt:.0f}s)")

df = pl.DataFrame(rows)
out = OUT_DIR / "summary.parquet"
df.write_parquet(out, compression="zstd")
print(f"\n\nsaved {out} ({df.height} rows)\n")

pl.Config.set_float_precision(3)
pl.Config.set_tbl_cols(20)

print("=== PnL by window × strategy ===")
print(df.pivot(values="total_pnl", index="desc", on="strategy"))
print()

print("=== Net bps/$ by window × strategy ===")
print(df.pivot(values="net_bps", index="desc", on="strategy"))
print()

print("=== Peak leverage by window × strategy ===")
print(df.pivot(values="peak_lvg", index="desc", on="strategy"))
print()

print("=== Fills per hour by window × strategy ===")
print(df.pivot(values="fills", index="desc", on="strategy"))
