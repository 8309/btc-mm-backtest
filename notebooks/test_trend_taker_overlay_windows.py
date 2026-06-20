"""TrendTakerOverlayStrategy smoke test on four trend-heavy 1h windows.

Compares:
  - MidPriceStrategy(size=20)
  - capped maker baseline + real daily stop
  - TrendTakerOverlayStrategy balanced defaults

Results are written under results/trend_taker_overlay/ and do not overwrite
the historical daily-stop sweep outputs.
"""
from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import polars as pl

CAPITAL = 500_000.0
CONTRACT_SIZE = 0.01
LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

WINDOWS = [
    ("2026-01-14T05:00:00Z", "D14 drop 05:00"),
    ("2026-01-14T14:30:00Z", "D14 pump 14:30"),
    ("2026-01-30T01:00:00Z", "D30 drop 01:00"),
    ("2026-01-30T19:00:00Z", "D30 pump 19:00"),
]


def _parse_ms(iso: str) -> int:
    return int(dt.datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() * 1000)


def _data_paths(start_ms: int) -> tuple[Path, list[Path]]:
    day = dt.datetime.fromtimestamp(start_ms / 1000, tz=dt.timezone.utc).date()
    ob = Path(f"data/processed/ob/{day.isoformat()}.parquet")
    trades = [
        Path(f"data/processed/trades/{(day + dt.timedelta(days=i)).isoformat()}.parquet")
        for i in (0, 1)
    ]
    return ob, [p for p in trades if p.exists()]


def _make_strategies():
    from btc_mm.strategy import MidPriceStrategy, MultiLevelSkewStrategy, TrendTakerOverlayStrategy

    capped_kwargs = dict(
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
        daily_stop_usdt=20_000.0,
        daily_stop_taker_fee_bps=2.0,
    )
    return [
        ("MidPrice s=20", MidPriceStrategy(size=20.0, requote_ms=100)),
        ("Capped stop20k", MultiLevelSkewStrategy(**capped_kwargs)),
        ("TrendTaker balanced", TrendTakerOverlayStrategy()),
    ]


def run_one(iso: str, label: str, strat_name: str, strat) -> dict:
    from btc_mm.backtest import run_backtest
    from btc_mm.metrics import compute_report
    from btc_mm.simulator import MakerSimulator

    start = _parse_ms(iso)
    end = start + 60 * 60 * 1000
    ob, trades = _data_paths(start)
    if not ob.exists() or not trades:
        print(f"[skip] missing data for {label}", flush=True)
        return {}

    sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
    t0 = time.time()
    summary = run_backtest(
        sim, strat, ob, trades,
        start_ts=start, end_ts=end,
        pnl_snapshot_ms=10_000,
        progress_every=None,
    )
    elapsed = time.time() - t0
    r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)

    print(
        f"{label:<16} {strat_name:<22}"
        f" pnl={r.total_pnl_usdt:+10.2f}"
        f" dd={r.max_dd_usdt:9.2f}"
        f" peak_inv={r.inventory['peak_abs_inv']:8.1f}"
        f" maker={r.fills['n_fills']:7}"
        f" taker={r.taker['n_taker_fills']:5}"
        f" fee={r.taker['fee_usdt']:8.2f}"
        f" ({elapsed:.0f}s)",
        flush=True,
    )
    return {
        "window": label,
        "strategy": strat_name,
        "total_pnl": r.total_pnl_usdt,
        "max_dd": r.max_dd_usdt,
        "peak_abs_inv": r.inventory["peak_abs_inv"],
        "maker_fills": r.fills["n_fills"],
        "taker_fills": r.taker["n_taker_fills"],
        "taker_fee_usdt": r.taker["fee_usdt"],
        "runtime_s": elapsed,
    }


def main() -> None:
    rows = []
    for iso, label in WINDOWS:
        print(f"\n=== {label} ===", flush=True)
        for strat_name, strat in _make_strategies():
            row = run_one(iso, label, strat_name, strat)
            if row:
                rows.append(row)

    if not rows:
        return
    out_dir = Path("results/trend_taker_overlay")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "trend_windows.parquet"
    pl.DataFrame(rows).write_parquet(out_path, compression="zstd")
    print(f"\nResults: {out_path}", flush=True)


if __name__ == "__main__":
    main()
