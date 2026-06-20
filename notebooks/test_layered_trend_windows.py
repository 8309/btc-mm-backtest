"""LayeredQuoteStrategy — 单边趋势窗口测试。

选 4 个最纯粹的 1h 单边时段，验证 retreat + amp 效果：
  D14 05:00Z  — 亚洲早盘急跌（Δ60m = -570，BTC 95.4k→94.6k）
  D14 14:30Z  — 美市开盘急拉（Δ60m = +1810，BTC 95k→97.7k）
  D30 01:00Z  — 极端急跌（Δ60m = -2503，BTC 84.1k→81.9k）
  D30 19:00Z  — 极端急拉（Δ60m = +2381，BTC 82k→84.5k）

策略对比：
  Baseline   : MidPriceStrategy(s=20)
  DecayOnly  : LayeredQuoteStrategy decay, no retreat/amp
  Retreat3   : + max_retreat_ticks=3, max_front_amp=2.0
  Retreat5   : + max_retreat_ticks=5, max_front_amp=3.0
"""
from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

CAPITAL = 500_000.0
CONTRACT_SIZE = 0.01
LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

WINDOWS = [
    ("2026-01-14T05:00:00Z", "D14 drop  05:00"),
    ("2026-01-14T14:30:00Z", "D14 pump  14:30"),
    ("2026-01-30T01:00:00Z", "D30 drop  01:00"),
    ("2026-01-30T19:00:00Z", "D30 pump  19:00"),
]

DECAY_SIZES = [20.0, 14.0, 10.0, 7.0, 5.0]


def _parse_ms(iso: str) -> int:
    return int(dt.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() * 1000)


def _data_paths(start_ms: int) -> tuple[Path, list[Path]]:
    d = dt.datetime.fromtimestamp(start_ms / 1000, tz=dt.timezone.utc).date()
    ob = Path(f"data/processed/ob/{d.isoformat()}.parquet")
    trades = [
        Path(f"data/processed/trades/{(d + dt.timedelta(days=i)).isoformat()}.parquet")
        for i in (0, 1)
    ]
    return ob, [p for p in trades if p.exists()]


def _make_strategies():
    from btc_mm.strategy import LayeredQuoteStrategy, MidPriceStrategy
    return [
        ("Baseline s=20",
         MidPriceStrategy(size=20.0, requote_ms=100)),

        ("Decay only",
         LayeredQuoteStrategy(
             n_levels=5, base_sizes=DECAY_SIZES, level_spacing_ticks=1.0,
             q_step=50.0, q_width=50.0, requote_ms=100,
         )),

        ("Retreat 3 amp×2",
         LayeredQuoteStrategy(
             n_levels=5, base_sizes=DECAY_SIZES, level_spacing_ticks=1.0,
             q_step=50.0, q_width=50.0,
             max_retreat_ticks=3.0, max_front_amp=2.0,
             fill_halflife_ms=2000, requote_ms=100,
         )),

        ("Retreat 5 amp×3",
         LayeredQuoteStrategy(
             n_levels=5, base_sizes=DECAY_SIZES, level_spacing_ticks=1.0,
             q_step=50.0, q_width=50.0,
             max_retreat_ticks=5.0, max_front_amp=3.0,
             fill_halflife_ms=2000, requote_ms=100,
         )),
    ]


def run_one(iso: str, label: str, strat_name: str, strat) -> dict:
    from btc_mm.backtest import run_backtest
    from btc_mm.metrics import compute_report
    from btc_mm.simulator import MakerSimulator

    start = _parse_ms(iso)
    end = start + 60 * 60 * 1000
    ob, trades = _data_paths(start)
    if not ob.exists() or not trades:
        return {}

    sim = MakerSimulator(
        fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS
    )
    t0 = time.time()
    summary = run_backtest(
        sim, strat, ob, trades,
        start_ts=start, end_ts=end,
        pnl_snapshot_ms=10_000,   # 10s snapshots (finer resolution)
        progress_every=None,
    )
    elapsed = time.time() - t0
    r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)

    print(
        f"  {label:<18}  {strat_name:<18}"
        f"  PnL={r.total_pnl_usdt:>+9.2f}"
        f"  DD={r.max_dd_usdt:>8.2f}"
        f"  peak_inv={r.inventory['peak_abs_inv']:>7.1f}"
        f"  fills={r.fills['n_fills']:>6}"
        f"  ({elapsed:.0f}s)",
        flush=True,
    )
    return {
        "window": label, "strategy": strat_name,
        "pnl": r.total_pnl_usdt, "max_dd": r.max_dd_usdt,
        "peak_inv": r.inventory["peak_abs_inv"],
        "fills": r.fills["n_fills"],
    }


def main():
    rows = []
    for iso, label in WINDOWS:
        print(f"\n=== {label} ===", flush=True)
        for name, strat in _make_strategies():
            row = run_one(iso, label, name, strat)
            if row:
                rows.append(row)

    if not rows:
        return

    hdr = f"{'window':<18}  {'strategy':<18}  {'PnL':>9}  {'max_DD':>8}  {'peak_inv':>9}  {'fills':>7}"
    print(f"\n\n=== SUMMARY ===\n{hdr}\n{'-'*len(hdr)}", flush=True)
    prev_w = ""
    for r in rows:
        if r["window"] != prev_w:
            print("", flush=True)
            prev_w = r["window"]
        print(
            f"{r['window']:<18}  {r['strategy']:<18}  {r['pnl']:>+9.2f}"
            f"  {r['max_dd']:>8.2f}  {r['peak_inv']:>9.1f}  {r['fills']:>7}",
            flush=True,
        )


if __name__ == "__main__":
    main()
