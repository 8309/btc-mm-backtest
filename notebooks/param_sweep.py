"""Parameter sweeps for Phase 3 (size × threshold) and Phase 4 (size × max_pos).

Both sweeps run on the same 1-hour window (UTC 2026-01-01 00:00). Results are
saved to results/param_sweep/*.parquet for later analysis / plotting.

Call pattern:
    python notebooks/param_sweep.py p3         # Phase 3 sweep only (12 configs)
    python notebooks/param_sweep.py p4         # Phase 4 sweep only (12 configs)
    python notebooks/param_sweep.py all        # both
    python notebooks/param_sweep.py demo       # tiny 2x2 grid (smoke test)

Estimated runtime:
    demo:  ~3 min (4 configs)
    p3:    ~8 min (12 configs)
    p4:    ~8 min (12 configs)
    all:   ~16 min (24 configs)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import polars as pl

from btc_mm.backtest import run_backtest
from btc_mm.metrics import compute_report
from btc_mm.simulator import MakerSimulator
from btc_mm.strategy import InventoryAwareStrategy, MicropriceEventDrivenStrategy

OB_PATH = "data/processed/ob/2026-01-01.parquet"
TRADES_PATHS = [
    "data/processed/trades/2026-01-01.parquet",
    "data/processed/trades/2026-01-02.parquet",
]
BBO_PATH = "data/processed/eda/bbo_1s_2026-01-01.parquet"
OUT_DIR = Path("results/param_sweep")

CAPITAL = 10_000.0
CONTRACT_SIZE = 0.01
START = 1_767_225_600_000
END = START + 60 * 60 * 1000
LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)


def _run_one(strat, extra_fields: dict) -> dict:
    sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS)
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
        **extra_fields,
        "fills": r.fills["n_fills"],
        "turnover_x": r.turnover["turnover_x"],
        "total_pnl": r.total_pnl_usdt,
        "sharpe": r.sharpe if r.sharpe is not None else float("nan"),
        "max_dd": r.max_dd_usdt,
        "peak_lvg": r.inventory["peak_leverage_x"],
        "final_inv": r.inventory["final_inv"],
        "adv_1s_bps": r.adverse["1000ms"]["all_mean"],
        "adv_10s_bps": r.adverse["10000ms"]["all_mean"],
        "rebate_bps": r.fills["rebate_usdt"] / notional * 10_000,
        "adverse_bps": (r.total_pnl_usdt - r.fills["rebate_usdt"]) / notional * 10_000,
        "net_bps": r.total_pnl_usdt / notional * 10_000,
        "elapsed_s": dt,
    }


def sweep_phase3(sizes: list[float], thresholds_ticks: list[float]) -> pl.DataFrame:
    rows = []
    total = len(sizes) * len(thresholds_ticks)
    i = 0
    for size in sizes:
        for thresh in thresholds_ticks:
            i += 1
            strat = MicropriceEventDrivenStrategy(
                size=size,
                fair_move_threshold_ticks=thresh,
                spread_filter_ticks=3,
                tick_size=0.1,
            )
            row = _run_one(strat, {"size": size, "thresh_ticks": thresh})
            rows.append(row)
            print(f"  [P3 {i}/{total}] size={size} thresh={thresh}  "
                  f"PnL={row['total_pnl']:+6.2f}  "
                  f"Sharpe={row['sharpe']:+6.1f}  "
                  f"net={row['net_bps']:+.3f}  "
                  f"lvg={row['peak_lvg']:.2f}x  "
                  f"({row['elapsed_s']:.0f}s)")
    return pl.DataFrame(rows)


def sweep_phase4(sizes: list[float], max_positions: list[float]) -> pl.DataFrame:
    rows = []
    total = len(sizes) * len(max_positions)
    i = 0
    for size in sizes:
        for max_pos in max_positions:
            i += 1
            strat = InventoryAwareStrategy(
                size=size,
                max_position_contracts=max_pos,
                skew_mode="hard",
                fair_move_threshold_ticks=0.1,
                spread_filter_ticks=3,
                tick_size=0.1,
            )
            row = _run_one(strat, {"size": size, "max_pos": max_pos})
            rows.append(row)
            print(f"  [P4 {i}/{total}] size={size} max={max_pos}  "
                  f"PnL={row['total_pnl']:+6.2f}  "
                  f"Sharpe={row['sharpe']:+6.1f}  "
                  f"net={row['net_bps']:+.3f}  "
                  f"lvg={row['peak_lvg']:.2f}x  "
                  f"({row['elapsed_s']:.0f}s)")
    return pl.DataFrame(rows)


def _print_pivot(df: pl.DataFrame, value: str, index: str, columns: str) -> None:
    print(f"\n=== {value} ===")
    print(df.pivot(values=value, index=index, on=columns))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "demo"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if mode in ("p3", "all"):
        print("\n## Phase 3 sweep: size × fair_move_threshold_ticks\n")
        sizes = [1.0, 2.0, 3.0]
        thresholds = [0.05, 0.1, 0.2, 0.3]
        df = sweep_phase3(sizes, thresholds)
        out = OUT_DIR / "phase3_size_x_thresh.parquet"
        df.write_parquet(out, compression="zstd")
        print(f"\nsaved {out} ({df.height} rows)")
        pl.Config.set_float_precision(3)
        _print_pivot(df, "net_bps", "size", "thresh_ticks")
        _print_pivot(df, "total_pnl", "size", "thresh_ticks")
        _print_pivot(df, "peak_lvg", "size", "thresh_ticks")

    if mode in ("p4", "all"):
        print("\n## Phase 4 sweep: size × max_position (hard mode, thresh=0.1)\n")
        sizes = [1.0, 3.0, 5.0]
        max_positions = [5.0, 10.0, 20.0, 30.0]
        df = sweep_phase4(sizes, max_positions)
        out = OUT_DIR / "phase4_size_x_maxpos.parquet"
        df.write_parquet(out, compression="zstd")
        print(f"\nsaved {out} ({df.height} rows)")
        pl.Config.set_float_precision(3)
        _print_pivot(df, "net_bps", "size", "max_pos")
        _print_pivot(df, "total_pnl", "size", "max_pos")
        _print_pivot(df, "peak_lvg", "size", "max_pos")

    if mode == "demo":
        print("\n## Demo: 2x2 Phase 3 grid (smoke test)\n")
        df = sweep_phase3([1.0, 2.0], [0.1, 0.3])
        out = OUT_DIR / "demo.parquet"
        df.write_parquet(out, compression="zstd")
        print(f"\nsaved {out} ({df.height} rows)")
        _print_pivot(df, "net_bps", "size", "thresh_ticks")


if __name__ == "__main__":
    main()
