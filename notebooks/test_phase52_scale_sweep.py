"""Phase 5.2 Scale × Cap × Size sweep @ 100k capital.

Question: if we scale capital 10× to 100k, can we unfreeze Phase 5's alpha
that was suppressed by tight caps at 10k?

Key hypothesis (from §20.9 retrospective):
  Phase 5 MVP's +$13k / SR 2.06 at 10k was "real" in market terms but
  unusable because 506× lvg. At 100k, same inventory trajectory → 50.6× lvg
  (still bad). At 1M → 5.06× (acceptable). But does PnL actually scale with
  cap when capital is bigger, or is there a real alpha ceiling?

Design: 9 variants × 8 windows = 72 configs (~10-12 min parallel 8-worker)

  Baselines (reference):
    R1 : MidPriceStrategy size=1       — the SR king at 10k
    R5 : MidPriceStrategy size=5       — pure size scaling test

  Phase 5.1 D family (OFI coef=0.6, best from §20.5), varying cap:
    D1 : size=1, cap  30/ 50   — original D (tight)
    D2 : size=1, cap  90/150   — 3× loose
    D3 : size=1, cap 300/500   — 10× loose  ★ main candidate
    D4 : size=1, cap 900/1500  — 30× loose
    D5 : size=1, cap 3k/5k     — ~uncapped (≈ MVP equivalent)

  Size scaling (at two selected caps):
    D3s5 : size=5, cap 300/500
    D5s5 : size=5, cap 3k/5k

All lvg numbers reported against CAPITAL=100_000. SR proxy = mean/std × √8.
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool, cpu_count
from pathlib import Path

import polars as pl

CAPITAL = 100_000.0   # ⭐ 10× previous runs
CONTRACT_SIZE = 0.01
LATENCY_KWARGS = dict(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)

WINDOWS = [
    ("2026-01-01T00:00:00Z", "D1 00:00 calm"),
    ("2026-01-01T17:00:00Z", "D1 17:00 spike"),
    ("2026-01-07T08:00:00Z", "D7 handover"),
    ("2026-01-11T14:00:00Z", "D11 Sun"),
    ("2026-01-14T20:00:00Z", "D14 US eve"),
    ("2026-01-21T02:00:00Z", "D21 Asia AM"),
    ("2026-01-25T12:00:00Z", "D25 Sun mid"),
    ("2026-01-30T16:00:00Z", "D30 EOM"),
]

# Common P5.1 D kwargs (OFI 0.6 = best from §20.5)
_D_BASE = dict(
    n_levels=1, enable_ofi=True, ofi_window_ms=1000,
    ofi_bias_coef_ticks=0.6, ofi_taper_relief=0.5,
)

def _p5(size, soft, hard):
    return dict(base_size=float(size), max_pos_soft_contracts=float(soft),
                max_pos_hard_contracts=float(hard), **_D_BASE)

STRATEGIES = [
    # (name, strategy_type, kwargs)
    ("R1 base s=1",        "mid", dict(size=1.0, requote_ms=100)),
    ("R5 base s=5",        "mid", dict(size=5.0, requote_ms=100)),
    ("D1 s=1 c=30/50",     "p5",  _p5(1, 30, 50)),
    ("D2 s=1 c=90/150",    "p5",  _p5(1, 90, 150)),
    ("D3 s=1 c=300/500",   "p5",  _p5(1, 300, 500)),
    ("D4 s=1 c=900/1500",  "p5",  _p5(1, 900, 1500)),
    ("D5 s=1 c=3k/5k",     "p5",  _p5(1, 3000, 5000)),
    ("D3 s=5 c=300/500",   "p5",  _p5(5, 300, 500)),
    ("D5 s=5 c=3k/5k",     "p5",  _p5(5, 3000, 5000)),
]


def _parse_iso(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)


def _paths_for_window(start_ts: int):
    d = datetime.fromtimestamp(start_ts / 1000, tz=timezone.utc).date()
    ob = Path(f"data/processed/ob/{d.isoformat()}.parquet")
    trades = [Path(f"data/processed/trades/{(d + timedelta(days=i)).isoformat()}.parquet")
              for i in (0, 1)]
    trades = [p for p in trades if p.exists()]
    return ob, trades


def run_one_window(window_idx: int) -> list[dict]:
    from btc_mm.backtest import run_backtest
    from btc_mm.metrics import compute_report
    from btc_mm.simulator import MakerSimulator
    from btc_mm.strategy import MidPriceStrategy, MultiLevelSkewStrategy

    iso, desc = WINDOWS[window_idx]
    start = _parse_iso(iso)
    end = start + 60 * 60 * 1000
    ob, trades = _paths_for_window(start)
    if not ob.exists() or not trades:
        print(f"[w{window_idx}] skip {desc}", flush=True)
        return []

    rows = []
    for name, stype, kwargs in STRATEGIES:
        sim = MakerSimulator(
            fee_rate_bps=-0.5, contract_size=CONTRACT_SIZE, **LATENCY_KWARGS
        )
        t0 = time.time()
        if stype == "mid":
            strat = MidPriceStrategy(**kwargs)
        else:
            strat = MultiLevelSkewStrategy(**kwargs)
        summary = run_backtest(
            sim, strat, ob, trades,
            start_ts=start, end_ts=end,
            pnl_snapshot_ms=60_000, progress_every=None,
        )
        dt = time.time() - t0
        r = compute_report(summary, capital_usdt=CAPITAL, contract_size=CONTRACT_SIZE)
        rows.append({
            "window": desc, "strategy": name,
            "fills": r.fills["n_fills"],
            "total_pnl": r.total_pnl_usdt,
            "peak_lvg": r.inventory["peak_leverage_x"],
            "max_dd": r.max_dd_usdt,
            "peak_inv": r.inventory.get("peak_abs_inv", 0.0),
        })
        print(
            f"[w{window_idx}] {desc:<18} {name:<22}  "
            f"fills={r.fills['n_fills']:>5}  "
            f"PnL={r.total_pnl_usdt:+9.2f}  "
            f"lvg={r.inventory['peak_leverage_x']:5.2f}x  "
            f"dd=${r.max_dd_usdt:7.0f}  ({dt:.0f}s)",
            flush=True,
        )
    return rows


def main():
    t0 = time.time()
    n_workers = min(len(WINDOWS), cpu_count())
    n_configs = len(WINDOWS) * len(STRATEGIES)
    print(
        f"### Phase 5.2 SCALE sweep @ CAPITAL=${CAPITAL:,.0f}  "
        f"({n_workers} workers, {len(WINDOWS)} win × {len(STRATEGIES)} strat = {n_configs} configs)",
        flush=True,
    )

    all_rows: list[dict] = []
    with Pool(processes=n_workers) as pool:
        for rows in pool.imap_unordered(run_one_window, range(len(WINDOWS))):
            all_rows.extend(rows)
            if all_rows:
                Path("results/phase52").mkdir(parents=True, exist_ok=True)
                pl.DataFrame(all_rows).write_parquet(
                    "results/phase52/scale_sweep_100k.parquet",
                    compression="zstd",
                )

    print(f"\nTotal runtime: {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pl.DataFrame(all_rows)

    print("\n" + "=" * 110, flush=True)
    print(f"Phase 5.2 SCALE sweep @ ${CAPITAL:,.0f} — sorted by SR proxy", flush=True)
    print("=" * 110, flush=True)
    agg = df.group_by("strategy").agg([
        pl.sum("total_pnl").alias("sum"),
        pl.mean("total_pnl").alias("mean"),
        pl.median("total_pnl").alias("median"),
        pl.std("total_pnl").alias("std"),
        (pl.col("total_pnl") > 0).sum().alias("wins"),
        pl.mean("peak_lvg").alias("avg_lvg"),
        pl.max("peak_lvg").alias("max_lvg"),
        pl.max("max_dd").alias("max_dd"),
    ]).with_columns([
        (pl.col("mean") / pl.col("std") * math.sqrt(8)).alias("SR_proxy"),
        (pl.col("sum") / CAPITAL * 100).alias("total_roi_pct"),
    ]).sort("SR_proxy", descending=True)
    pl.Config.set_float_precision(2)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_width_chars(200)
    print(agg, flush=True)

    print("\nPnL matrix ($):", flush=True)
    print(df.pivot(values="total_pnl", index="window", on="strategy"), flush=True)

    print("\nPeak leverage matrix (×):", flush=True)
    print(df.pivot(values="peak_lvg", index="window", on="strategy"), flush=True)

    # Cap-PnL sensitivity analysis (size=1 only)
    print("\n" + "=" * 110, flush=True)
    print("Cap sensitivity @ size=1 (the main hypothesis test)", flush=True)
    print("=" * 110, flush=True)
    size1 = agg.filter(pl.col("strategy").str.contains("s=1"))
    print(size1.select("strategy", "sum", "mean", "std", "SR_proxy",
                       "max_lvg", "max_dd", "total_roi_pct"), flush=True)


if __name__ == "__main__":
    main()
