"""Stage 6 benchmark: legacy vs vectorized MidPriceStrategy on D14 US eve.

D14 20:00 UTC is our heaviest window (~500k book events + ~30k trades in
1 hour). If the vectorized path can get ≥2× speedup here AND match PnL
within tolerance, Stage 6 gate passes and we integrate into sweep scripts.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from btc_mm.backtest import run_backtest
from btc_mm.metrics import compute_report
from btc_mm.simulator import MakerSimulator
from btc_mm.strategy import MidPriceStrategy
from btc_mm.vectorized import run_vectorized_midprice

CAPITAL = 100_000.0
CONTRACT_SIZE = 0.01
LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

# D14 US eve — heaviest window
ISO = "2026-01-14T20:00:00Z"


def _parse_iso(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)


def _paths_for(start_ts: int):
    d = datetime.fromtimestamp(start_ts / 1000, tz=timezone.utc).date()
    ob = Path(f"data/processed/ob/{d.isoformat()}.parquet")
    trades = [
        Path(f"data/processed/trades/{(d + timedelta(days=i)).isoformat()}.parquet")
        for i in (0, 1)
    ]
    return ob, [p for p in trades if p.exists()]


def bench_legacy(ob, trades, start, end, size):
    t0 = time.time()
    sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
    strat = MidPriceStrategy(size=size, requote_ms=100)
    summary = run_backtest(
        sim, strat, ob, trades,
        start_ts=start, end_ts=end,
        pnl_snapshot_ms=60_000, progress_every=None,
    )
    dt = time.time() - t0
    r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)
    return dt, r, summary


def bench_vec(ob, trades, start, end, size):
    t0 = time.time()
    summary = run_vectorized_midprice(
        ob, trades,
        start_ts=start, end_ts=end,
        size=size, requote_ms=100,
        fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE,
        pnl_snapshot_ms=60_000,
        **LATENCY_KWARGS,
    )
    dt = time.time() - t0
    r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)
    return dt, r, summary


def main():
    start = _parse_iso(ISO)
    end = start + 60 * 60 * 1000   # 1 hour
    ob, trades = _paths_for(start)

    print("=" * 90)
    print(f"Stage 6 benchmark: D14 US eve (1h heavy window)")
    print(f"  ob: {ob}")
    print(f"  trades: {trades}")
    print("=" * 90)

    for size in [1.0, 5.0]:
        print(f"\n--- size={size} ---")
        lt, lr, ls = bench_legacy(ob, trades, start, end, size)
        vt, vr, vs = bench_vec(ob, trades, start, end, size)
        speedup = lt / vt
        print(f"  legacy: {lt:.2f}s   fills={lr.fills['n_fills']:>5}  PnL={lr.total_pnl_usdt:+8.2f}  "
              f"lvg={lr.inventory['peak_leverage_x']:.2f}x")
        print(f"  vec   : {vt:.2f}s   fills={vr.fills['n_fills']:>5}  PnL={vr.total_pnl_usdt:+8.2f}  "
              f"lvg={vr.inventory['peak_leverage_x']:.2f}x")
        print(f"  SPEEDUP: {speedup:.2f}×   PnL diff: {vr.total_pnl_usdt - lr.total_pnl_usdt:+.2f} "
              f"({(vr.total_pnl_usdt - lr.total_pnl_usdt) / max(abs(lr.total_pnl_usdt), 1) * 100:+.1f}%)")
        print(f"  fills diff: {vr.fills['n_fills'] - lr.fills['n_fills']:+d} "
              f"({(vr.fills['n_fills'] - lr.fills['n_fills']) / lr.fills['n_fills'] * 100:+.1f}%)")

    # Also test on D1 calm (light window) to see absolute numbers
    print("\n--- D1 calm 1h (light window, for comparison) ---")
    iso2 = "2026-01-01T00:00:00Z"
    start2 = _parse_iso(iso2)
    end2 = start2 + 60 * 60 * 1000
    ob2, trades2 = _paths_for(start2)
    lt, lr, _ = bench_legacy(ob2, trades2, start2, end2, 1.0)
    vt, vr, _ = bench_vec(ob2, trades2, start2, end2, 1.0)
    print(f"  legacy: {lt:.2f}s   fills={lr.fills['n_fills']}  PnL={lr.total_pnl_usdt:+.2f}")
    print(f"  vec   : {vt:.2f}s   fills={vr.fills['n_fills']}  PnL={vr.total_pnl_usdt:+.2f}")
    print(f"  SPEEDUP: {lt/vt:.2f}×")


if __name__ == "__main__":
    main()
