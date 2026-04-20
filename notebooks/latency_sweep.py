"""Latency sweep: {0.5, 1, 1.5, 3, 5, 10} ms × {Phase 2, Phase 3, Phase 4}.

1-hour window (UTC 2026-01-01 00:00-01:00), 10k capital, size=1 where applicable.
Varies total `latency_ms` using the single-knob override (md = network_up = 0,
logic = total). This collapses the 3-stage model into a single parameter for
cleaner sweep curves.

Expected ~12 minutes to run (18 configs × ~40s each).

Output: results/latency_sweep.parquet + printed pivot tables.

Run AFTER the full-day background job completes (disk IO contention otherwise).
"""
from __future__ import annotations

import time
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

OB_PATH = "data/processed/ob/2026-01-01.parquet"
TRADES_PATHS = [
    "data/processed/trades/2026-01-01.parquet",
    "data/processed/trades/2026-01-02.parquet",
]
BBO_PATH = "data/processed/eda/bbo_1s_2026-01-01.parquet"

CAPITAL = 10_000.0
CONTRACT_SIZE = 0.01
START = 1_767_225_600_000
END = START + 60 * 60 * 1000  # 1 hour

LATENCIES_MS = [0.5, 1.0, 1.5, 3.0, 5.0, 10.0]

# Factories so each (strategy, latency) run gets a fresh strategy state.
STRATEGIES: dict[str, callable] = {
    "P2 baseline":      lambda: MidPriceStrategy(size=1.0, requote_ms=100),
    "P3 micro":         lambda: MicropriceEventDrivenStrategy(
                            size=1.0, fair_move_threshold_ticks=0.1,
                            spread_filter_ticks=3, tick_size=0.1),
    "P4 hard size=1":   lambda: InventoryAwareStrategy(
                            size=1.0, max_position_contracts=10.0, skew_mode="hard",
                            fair_move_threshold_ticks=0.1, tick_size=0.1),
}


def run_one(strat_factory, latency_ms: float) -> dict:
    sim = MakerSimulator(
        latency_ms=latency_ms,
        fee_rate_bps=-0.5,
        contract_size=CONTRACT_SIZE,
    )
    strat = strat_factory()
    t0 = time.time()
    summary = run_backtest(
        sim, strat, OB_PATH, TRADES_PATHS,
        start_ts=START, end_ts=END,
        pnl_snapshot_ms=60_000, progress_every=None,
    )
    dt = time.time() - t0
    r = compute_report(
        summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE,
        bbo_path=BBO_PATH, adverse_horizons_ms=(1_000, 10_000),
    )
    notional = max(r.turnover["notional_usdt"], 1.0)
    return {
        "latency_ms": latency_ms,
        "fills": r.fills["n_fills"],
        "turnover_x": r.turnover["turnover_x"],
        "total_pnl": r.total_pnl_usdt,
        "sharpe": r.sharpe if r.sharpe is not None else float("nan"),
        "max_dd": r.max_dd_usdt,
        "peak_lvg": r.inventory["peak_leverage_x"],
        "adv_1s_bps": r.adverse["1000ms"]["all_mean"],
        "adv_10s_bps": r.adverse["10000ms"]["all_mean"],
        "rebate_bps": r.fills["rebate_usdt"] / notional * 10_000,
        "adverse_bps": (r.total_pnl_usdt - r.fills["rebate_usdt"]) / notional * 10_000,
        "net_bps": r.total_pnl_usdt / notional * 10_000,
        "elapsed_s": dt,
    }


def main() -> None:
    Path("results").mkdir(exist_ok=True)
    print(f"Running {len(STRATEGIES) * len(LATENCIES_MS)} configs "
          f"(~{len(STRATEGIES) * len(LATENCIES_MS) * 40} s)\n")

    rows = []
    for strat_name, factory in STRATEGIES.items():
        for lat_ms in LATENCIES_MS:
            row = run_one(factory, lat_ms)
            row["strategy"] = strat_name
            rows.append(row)
            print(f"  {strat_name:<16} lat={lat_ms:>4.1f}ms  "
                  f"PnL={row['total_pnl']:+6.2f}  "
                  f"Sharpe={row['sharpe']:+6.1f}  "
                  f"net={row['net_bps']:+.3f}bps  "
                  f"adv1s={row['adv_1s_bps']:+.2f}  "
                  f"lvg={row['peak_lvg']:.2f}x  "
                  f"({row['elapsed_s']:.0f}s)")

    df = pl.DataFrame(rows).select([
        "strategy", "latency_ms", "fills", "turnover_x",
        "total_pnl", "sharpe", "max_dd", "peak_lvg",
        "adv_1s_bps", "adv_10s_bps",
        "rebate_bps", "adverse_bps", "net_bps",
        "elapsed_s",
    ])
    out_path = Path("results/latency_sweep.parquet")
    df.write_parquet(out_path, compression="zstd")
    print(f"\nSaved {out_path}  ({df.height} rows)\n")

    # Pivot tables: rows = strategy, columns = latency
    pl.Config.set_tbl_cols(20)
    pl.Config.set_float_precision(3)

    print("=== Net bps per USDT (rebate + trading) ===")
    print(df.pivot(values="net_bps", index="strategy", on="latency_ms"))
    print()

    print("=== Total PnL (USDT) ===")
    print(df.pivot(values="total_pnl", index="strategy", on="latency_ms"))
    print()

    print("=== Sharpe (annualized) ===")
    print(df.pivot(values="sharpe", index="strategy", on="latency_ms"))
    print()

    print("=== Adverse 1s (bps) ===")
    print(df.pivot(values="adv_1s_bps", index="strategy", on="latency_ms"))
    print()

    print("=== Peak leverage ===")
    print(df.pivot(values="peak_lvg", index="strategy", on="latency_ms"))


if __name__ == "__main__":
    main()
