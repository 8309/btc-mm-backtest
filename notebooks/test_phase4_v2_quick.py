"""Phase 4 v2 quick sanity check: 2 light windows only.

Picks windows that minimize iter_events scan overhead:
  - D1 00:00 calm  → scans 1h
  - D21 02:00 Asia → scans 2h

Full 5-strategy comparison. Goal: decide within ~5 min whether
DrawdownStopStrategy has any chance of beating baseline before
committing to the full 8-window run.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from btc_mm.backtest import run_backtest
from btc_mm.metrics import compute_report
from btc_mm.simulator import MakerSimulator
from btc_mm.strategy import DrawdownStopStrategy, InventoryAwareStrategy, MidPriceStrategy

CAPITAL = 10_000.0
CONTRACT_SIZE = 0.01
LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

# Only the 2 lightest windows (minimize iter_events scan cost)
WINDOWS = [
    ("2026-01-01T00:00:00Z", "D1 00:00 calm"),
    ("2026-01-21T02:00:00Z", "D21 Asia AM"),
]

STRATEGIES = {
    "P2 baseline":         lambda: MidPriceStrategy(size=1.0, requote_ms=100),
    "P4 hard m=10":        lambda: InventoryAwareStrategy(
                                size=1.0, max_position_contracts=10.0, skew_mode="hard",
                                fair_move_threshold_ticks=0.1),
    "P4v2 dd=25/12":       lambda: DrawdownStopStrategy(
                                size=1.0, trigger_drawdown_usdt=25.0,
                                resume_drawdown_usdt=12.0, fair_move_threshold_ticks=0.1),
    "P4v2 dd=50/25":       lambda: DrawdownStopStrategy(
                                size=1.0, trigger_drawdown_usdt=50.0,
                                resume_drawdown_usdt=25.0, fair_move_threshold_ticks=0.1),
    "P4v2 dd=100/50":      lambda: DrawdownStopStrategy(
                                size=1.0, trigger_drawdown_usdt=100.0,
                                resume_drawdown_usdt=50.0, fair_move_threshold_ticks=0.1),
}


def parse_iso(s): return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)

def paths_for_window(start_ts):
    d = datetime.fromtimestamp(start_ts / 1000, tz=timezone.utc).date()
    ob = Path(f"data/processed/ob/{d.isoformat()}.parquet")
    trades = [Path(f"data/processed/trades/{(d + timedelta(days=i)).isoformat()}.parquet")
              for i in (0, 1)]
    trades = [p for p in trades if p.exists()]
    return ob, trades

rows = []
for iso, desc in WINDOWS:
    start = parse_iso(iso); end = start + 60*60*1000
    ob, trades = paths_for_window(start)
    if not ob.exists() or not trades: continue
    print(f"\n### {desc}", flush=True)
    for name, factory in STRATEGIES.items():
        sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
        t0 = time.time()
        summary = run_backtest(sim, factory(), ob, trades, start_ts=start, end_ts=end,
                               pnl_snapshot_ms=60_000, progress_every=None)
        dt = time.time() - t0
        r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)
        rows.append({
            "window": desc, "strategy": name,
            "fills": r.fills["n_fills"],
            "total_pnl": r.total_pnl_usdt,
            "peak_lvg": r.inventory["peak_leverage_x"],
            "max_dd": r.max_dd_usdt,
        })
        print(f"  {name:<20}  fills={r.fills['n_fills']:>5}  "
              f"PnL={r.total_pnl_usdt:+8.2f}  "
              f"lvg={r.inventory['peak_leverage_x']:.2f}x  "
              f"dd=${r.max_dd_usdt:.0f}  ({dt:.0f}s)", flush=True)

df = pl.DataFrame(rows)
Path("results/phase4_v2").mkdir(parents=True, exist_ok=True)
df.write_parquet("results/phase4_v2/quick_2win.parquet", compression="zstd")

print("\n\n" + "="*100, flush=True)
print("Sum PnL by strategy (2 windows only — SANITY CHECK, small sample)", flush=True)
print("="*100, flush=True)
agg = df.group_by("strategy").agg([
    pl.sum("total_pnl").alias("sum"),
    pl.mean("total_pnl").alias("mean"),
    (pl.col("total_pnl") > 0).sum().alias("wins"),
    pl.mean("peak_lvg").alias("avg_lvg"),
    pl.max("peak_lvg").alias("max_lvg"),
]).sort("sum", descending=True)
pl.Config.set_float_precision(2)
pl.Config.set_tbl_cols(10)
print(agg, flush=True)

print("\nPnL matrix:", flush=True)
print(df.pivot(values="total_pnl", index="window", on="strategy"), flush=True)
