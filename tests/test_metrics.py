"""Tests for metrics: pin down math on small synthetic inputs."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from btc_mm import metrics
from btc_mm.simulator import Fill, TakerFill


# ---------- pnl_to_frame / returns ----------

def test_pnl_to_frame_returns_correct_returns():
    samples = [
        {"ts": 0,      "cash": 0, "inventory": 0, "mid": 100, "pnl": 0.0},
        {"ts": 60_000, "cash": 0, "inventory": 0, "mid": 100, "pnl": 10.0},
        {"ts": 120_000,"cash": 0, "inventory": 0, "mid": 100, "pnl": 15.0},
    ]
    df = metrics.pnl_to_frame(samples, capital_usdt=1000.0)
    rets = df["ret"].to_list()
    assert rets[0] is None
    assert rets[1] == pytest.approx(0.01)   # (10-0)/1000
    assert rets[2] == pytest.approx(0.005)  # (15-10)/1000


# ---------- sharpe / vol ----------

def test_sharpe_zero_vol_is_none():
    df = metrics.pnl_to_frame(
        [{"ts": i * 60_000, "cash": 0, "inventory": 0, "mid": 100, "pnl": i}
         for i in range(5)],
        capital_usdt=1_000.0,
    )
    # constant returns of 0.001 → zero std → Sharpe undefined
    assert metrics.sharpe(df, sample_interval_ms=60_000) is None


def test_sharpe_known_value():
    # Returns: [0.01, -0.005, 0.008, 0.002] → mean ≈ 0.00375, std ≈ 0.006396
    # Sharpe_per_period = 0.00375 / 0.006396 = 0.5863
    # Annualization at 1-minute samples: sqrt(525_600) ≈ 725.0
    # Expected annualized Sharpe ≈ 425
    pnl = [0.0, 10.0, 5.0, 13.0, 15.0]  # deltas = 10, -5, 8, 2 on 1000 capital
    samples = [
        {"ts": i * 60_000, "cash": 0, "inventory": 0, "mid": 100, "pnl": p}
        for i, p in enumerate(pnl)
    ]
    df = metrics.pnl_to_frame(samples, capital_usdt=1_000.0)
    s = metrics.sharpe(df, sample_interval_ms=60_000)
    assert s is not None
    # reconstruct expected
    rets = np.array([0.01, -0.005, 0.008, 0.002])
    periods = metrics.MS_PER_YEAR / 60_000
    expected = rets.mean() / rets.std(ddof=1) * np.sqrt(periods)
    assert s == pytest.approx(expected, rel=1e-6)


# ---------- max drawdown ----------

def test_max_drawdown_simple():
    samples = [
        {"ts": 0, "cash": 0, "inventory": 0, "mid": 100, "pnl": 0.0},
        {"ts": 1, "cash": 0, "inventory": 0, "mid": 100, "pnl": 10.0},
        {"ts": 2, "cash": 0, "inventory": 0, "mid": 100, "pnl": 3.0},   # dd from 10 → 3 = 7
        {"ts": 3, "cash": 0, "inventory": 0, "mid": 100, "pnl": 8.0},
        {"ts": 4, "cash": 0, "inventory": 0, "mid": 100, "pnl": 1.0},   # dd from 10 → 1 = 9 ← max
    ]
    df = metrics.pnl_to_frame(samples, 1_000.0)
    dd = metrics.max_drawdown(df)
    assert dd["max_dd_usdt"] == pytest.approx(9.0)
    assert dd["trough_idx"] == 4
    assert dd["peak_idx"] == 1


def test_max_drawdown_monotone_up():
    samples = [
        {"ts": i, "cash": 0, "inventory": 0, "mid": 100, "pnl": float(i)}
        for i in range(5)
    ]
    df = metrics.pnl_to_frame(samples, 1_000.0)
    assert metrics.max_drawdown(df)["max_dd_usdt"] == 0.0


# ---------- fill / turnover / inventory ----------

def _fill(order_id=1, ts=0, side="bid", price=100.0, size=10.0, rebate=0.005) -> Fill:
    return Fill(order_id=order_id, ts=ts, side=side, price=price, size=size, rebate=rebate)


def _taker_fill(
    order_id=1,
    ts=0,
    side="buy",
    price=100.0,
    size=10.0,
    fee=0.2,
    requested_size=10.0,
    fully_filled=True,
) -> TakerFill:
    return TakerFill(
        order_id=order_id,
        ts=ts,
        side=side,
        price=price,
        size=size,
        fee=fee,
        requested_size=requested_size,
        fully_filled=fully_filled,
    )


def test_turnover_summary():
    fills = [
        _fill(side="bid", price=100.0, size=10.0),   # notional = 100*10*0.01 = 10 USDT
        _fill(side="ask", price=101.0, size=5.0),    # notional = 5.05
    ]
    s = metrics.turnover_summary(fills, contract_size=0.01, capital_usdt=1_000.0)
    assert s["notional_usdt"] == pytest.approx(15.05)
    assert s["turnover_x"] == pytest.approx(15.05 / 1_000.0)


def test_fill_summary_counts_and_rebate():
    fills = [
        _fill(side="bid", rebate=0.5),
        _fill(side="ask", rebate=0.7),
        _fill(side="ask", rebate=0.3),
    ]
    s = metrics.fill_summary(fills)
    assert s["n_fills"] == 3
    assert s["n_bid_fills"] == 1
    assert s["n_ask_fills"] == 2
    assert s["rebate_usdt"] == pytest.approx(1.5)


def test_taker_summary_counts_fee_notional_and_partials():
    fills = [
        _taker_fill(order_id=1, side="buy", price=100.0, size=10.0, fee=0.2),
        _taker_fill(order_id=2, side="sell", price=101.0, size=5.0, fee=0.1),
        _taker_fill(
            order_id=3, side="buy", price=102.0, size=2.0, fee=0.05,
            requested_size=5.0, fully_filled=False,
        ),
    ]
    s = metrics.taker_summary(fills, contract_size=0.01)
    expected_notional = (100.0 * 10.0 + 101.0 * 5.0 + 102.0 * 2.0) * 0.01
    assert s["n_taker_fills"] == 3
    assert s["n_taker_buys"] == 2
    assert s["n_taker_sells"] == 1
    assert s["fee_usdt"] == pytest.approx(0.35)
    assert s["notional_usdt"] == pytest.approx(expected_notional)
    assert s["partial_fill_count"] == 1


def test_inventory_summary():
    df = pl.DataFrame({
        "ts": [0, 1, 2, 3],
        "cash": [0.0, 0.0, 0.0, 0.0],
        "inventory": [0.0, 10.0, -20.0, 5.0],  # peak |inv| = 20
        "mid": [100.0, 100.0, 100.0, 100.0],
        "pnl": [0.0, 0.0, 0.0, 0.0],
        "ret": [None, 0.0, 0.0, 0.0],
    })
    s = metrics.inventory_summary(df, mid_price=100.0, contract_size=0.01, capital_usdt=1_000.0)
    assert s["peak_abs_inv"] == 20.0
    assert s["peak_leverage_x"] == pytest.approx(20 * 100 * 0.01 / 1_000.0)
    assert s["final_inv"] == 5.0


# ---------- adverse fill ----------

def test_adverse_fill_bid_adverse_when_mid_falls(tmp_path):
    # Synthetic BBO: mid moves 100 → 99 over 2 sec
    bbo = pl.DataFrame({
        "ts": [0, 1000, 2000, 3000],
        "mid": [100.0, 99.5, 99.0, 99.0],
    })
    bbo_path = tmp_path / "bbo.parquet"
    bbo.write_parquet(bbo_path)
    # One bid fill at ts=0, price=100 — price falls after → adverse
    fills = [_fill(side="bid", ts=0, price=100.0, size=1.0, rebate=0.0)]
    df = metrics.adverse_fill_analysis(fills, bbo_path, horizons_ms=(1000,))
    # adverse_bps = (mid_at - mid_after)/mid_at * 10000 = (100 - 99.5)/100 * 10000 = 50
    assert df["adverse_bps_1000"][0] == pytest.approx(50.0)


def test_adverse_fill_ask_adverse_when_mid_rises(tmp_path):
    bbo = pl.DataFrame({
        "ts": [0, 1000, 2000, 3000],
        "mid": [100.0, 100.5, 101.0, 101.0],
    })
    bbo_path = tmp_path / "bbo.parquet"
    bbo.write_parquet(bbo_path)
    fills = [_fill(side="ask", ts=0, price=100.0, size=1.0, rebate=0.0)]
    df = metrics.adverse_fill_analysis(fills, bbo_path, horizons_ms=(1000,))
    # ask adverse = (mid_after - mid_at)/mid_at * 10000 = (100.5-100)/100 * 10000 = 50
    assert df["adverse_bps_1000"][0] == pytest.approx(50.0)


def test_adverse_summary_separates_sides(tmp_path):
    bbo = pl.DataFrame({
        "ts": [0, 1000, 2000],
        "mid": [100.0, 99.0, 101.0],  # down then up
    })
    bbo_path = tmp_path / "bbo.parquet"
    bbo.write_parquet(bbo_path)
    fills = [
        _fill(order_id=1, side="bid", ts=0, price=100.0),   # bid adverse at 1s: (100-99)/100*1e4 = 100
        _fill(order_id=2, side="ask", ts=1000, price=99.0), # ask adverse at 1s (at ts=2000 mid=101): (101-99)/99*1e4 ≈ 202
    ]
    adv = metrics.adverse_fill_analysis(fills, bbo_path, horizons_ms=(1000,))
    s = metrics.adverse_summary(adv, horizons_ms=(1000,))
    assert s["1000ms"]["bid_mean"] == pytest.approx(100.0)
    assert s["1000ms"]["ask_mean"] == pytest.approx(202.02, rel=1e-3)


# ---------- report ----------

def test_compute_report_end_to_end_shape():
    """Minimal e2e: build a tiny backtest_summary dict, get a Report, inspect it."""
    summary = {
        "pnl_samples": [
            {"ts": 0,      "cash": 0.0, "inventory": 0.0, "mid": 100.0, "pnl": 0.0},
            {"ts": 60_000, "cash": 0.0, "inventory": 10.0, "mid": 100.0, "pnl": 5.0},
            {"ts": 120_000,"cash": 0.0, "inventory":-5.0, "mid": 100.0, "pnl": 3.0},
        ],
        "fills": [
            _fill(order_id=1, side="bid", ts=0, price=100.0, size=10.0, rebate=0.05),
            _fill(order_id=2, side="ask", ts=60_000, price=101.0, size=5.0, rebate=0.025),
        ],
        "pnl_snapshot_ms": 60_000,
        "final_mid": 100.0,
        "taker_fills": [
            _taker_fill(order_id=3, side="buy", ts=90_000, price=100.5, size=2.0, fee=0.01),
        ],
    }
    r = metrics.compute_report(summary, capital_usdt=1_000.0, contract_size=0.01, bbo_path=None)
    assert r.total_pnl_usdt == pytest.approx(3.0)
    assert r.return_pct == pytest.approx(0.3)
    assert r.fills["n_fills"] == 2
    assert r.fills["n_bid_fills"] == 1
    assert r.inventory["peak_abs_inv"] == 10.0
    assert r.taker["n_taker_fills"] == 1
    assert r.taker["fee_usdt"] == pytest.approx(0.01)
    assert r.max_dd_usdt == pytest.approx(2.0)  # 5 → 3
    # pretty-print should not crash
    assert isinstance(r.pretty(), str)
