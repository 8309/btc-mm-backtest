"""Stage 5 validation: vectorized MidPriceStrategy vs legacy sim.

Runs both paths on a real window and compares:
  - n_fills (expect close, within ~5% due to queue_ahead approximation)
  - final_pnl_usdt (expect within $1 or 2% whichever larger)
  - final inventory (expect close)
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from btc_mm.backtest import run_backtest
from btc_mm.simulator import MakerSimulator
from btc_mm.strategy import MidPriceStrategy
from btc_mm.vectorized import run_vectorized_midprice

# Small window: D1 calm, 15 minutes
_ISO = "2026-01-01T00:00:00Z"
_DURATION_MS = 15 * 60 * 1000

LATENCY_KWARGS = dict(
    md_latency_ms=0.25,
    logic_latency_ms=1.0,
    network_up_latency_ms=0.25,
)


def _parse_iso(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)


def _paths_for(start_ts: int):
    d = datetime.fromtimestamp(start_ts / 1000, tz=timezone.utc).date()
    ob = Path(f"data/processed/ob/{d.isoformat()}.parquet")
    trades = [
        Path(f"data/processed/trades/{(d + timedelta(days=i)).isoformat()}.parquet")
        for i in (0, 1)
    ]
    trades = [p for p in trades if p.exists()]
    return ob, trades


@pytest.fixture(scope="module")
def window_data():
    start = _parse_iso(_ISO)
    end = start + _DURATION_MS
    ob, trades = _paths_for(start)
    if not ob.exists() or not trades:
        pytest.skip(f"data missing: {ob}")
    return ob, trades, start, end


@pytest.fixture(scope="module")
def legacy_result(window_data):
    ob, trades, start, end = window_data
    sim = MakerSimulator(fee_rate_bps=-0.5, contract_size=0.01, **LATENCY_KWARGS)
    strat = MidPriceStrategy(size=1.0, requote_ms=100)
    summary = run_backtest(
        sim, strat, ob, trades,
        start_ts=start, end_ts=end,
        pnl_snapshot_ms=60_000, progress_every=None,
    )
    return summary


@pytest.fixture(scope="module")
def vec_result(window_data):
    ob, trades, start, end = window_data
    return run_vectorized_midprice(
        ob, trades,
        start_ts=start, end_ts=end,
        size=1.0, requote_ms=100,
        fee_rate_bps=-0.5, contract_size=0.01,
        pnl_snapshot_ms=60_000,
        **LATENCY_KWARGS,
    )


def test_fills_count_close(legacy_result, vec_result):
    lf = legacy_result["n_fills"]
    vf = vec_result["n_fills"]
    print(f"\nlegacy fills: {lf}  vec fills: {vf}")
    # Allow 5% discrepancy due to queue_ahead approximation
    tol = max(5, int(lf * 0.05))
    assert abs(lf - vf) <= tol, f"fills diff too large: legacy={lf} vec={vf} tol={tol}"


def test_final_pnl_close(legacy_result, vec_result):
    lp = legacy_result["final_pnl_usdt"]
    vp = vec_result["final_pnl_usdt"]
    print(f"\nlegacy PnL: {lp:+.4f}  vec PnL: {vp:+.4f}  diff: {vp-lp:+.4f}")
    # Tolerance: 2% of capital or $1, whichever larger
    tol = max(1.0, abs(lp) * 0.02)
    assert abs(lp - vp) <= tol, f"PnL diff too large: legacy={lp:.4f} vec={vp:.4f} tol={tol:.4f}"


def test_final_inventory_close(legacy_result, vec_result):
    li = legacy_result["final_inventory_contracts"]
    vi = vec_result["final_inventory_contracts"]
    print(f"\nlegacy inv: {li:+.2f}  vec inv: {vi:+.2f}")
    # Allow 20% tolerance on inventory (noise)
    tol = max(2.0, abs(li) * 0.20)
    assert abs(li - vi) <= tol, f"inv diff too large: legacy={li:.2f} vec={vi:.2f}"


def test_final_cash_close(legacy_result, vec_result):
    lc = legacy_result["final_cash_usdt"]
    vc = vec_result["final_cash_usdt"]
    print(f"\nlegacy cash: {lc:+.2f}  vec cash: {vc:+.2f}")
    # Cash scales with fill notional; 2% tolerance or $100
    tol = max(100.0, abs(lc) * 0.02)
    assert abs(lc - vc) <= tol, f"cash diff too large: legacy={lc:.2f} vec={vc:.2f}"
