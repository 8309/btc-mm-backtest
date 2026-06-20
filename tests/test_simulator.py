"""Simulator unit tests — synthetic events pin down fill semantics, latency,
queue-position, and PnL accounting.
"""
from __future__ import annotations

import pytest

from btc_mm.orderbook import Event as BookEvent, SNAPSHOT
from btc_mm.simulator import MakerSimulator, TradeEvent


def _make_sim(latency_ms: int = 0, fee_rate_bps: float = -0.5) -> MakerSimulator:
    sim = MakerSimulator(latency_ms=latency_ms, fee_rate_bps=fee_rate_bps, contract_size=0.01)
    # prime the book: bid 100 @ 50, ask 101 @ 40
    sim.current_ts = 0
    sim.on_book_event(BookEvent(
        ts=0, seq=0, action=SNAPSHOT,
        bids=[(100.0, 50.0, 5)],
        asks=[(101.0, 40.0, 4)],
    ))
    return sim


# ---------- latency parameterization ----------

def test_split_latency_sums_to_total():
    sim = MakerSimulator(
        md_latency_ms=0.25,
        logic_latency_ms=1.0,
        network_up_latency_ms=0.25,
    )
    assert sim.md_latency_ms == 0.25
    assert sim.logic_latency_ms == 1.0
    assert sim.network_up_latency_ms == 0.25
    assert sim.latency_ms == pytest.approx(1.5)


def test_latency_ms_override_collapses_to_logic():
    # Back-compat: passing only latency_ms sets md=0, logic=total, network_up=0.
    sim = MakerSimulator(latency_ms=5)
    assert sim.md_latency_ms == 0.0
    assert sim.logic_latency_ms == 5.0
    assert sim.network_up_latency_ms == 0.0
    assert sim.latency_ms == 5.0


def test_submillisecond_latency_schedules_correctly():
    sim = MakerSimulator(md_latency_ms=0.25, logic_latency_ms=1.0, network_up_latency_ms=0.25)  # total 1.5 ms
    sim.current_ts = 0
    sim.on_book_event(BookEvent(
        ts=0, seq=0, action=SNAPSHOT,
        bids=[(100.0, 50.0, 5)], asks=[(101.0, 40.0, 4)],
    ))
    sim.place("ask", 101.0, 10.0)
    # Trade at ts=1 (before 1.25 ms effective) → no fill
    sim.current_ts = 1
    sim.step_to(1)
    sim.on_trade(TradeEvent(ts=1, side="buy", price=101.0, size=60.0))
    assert len(sim.fills) == 0
    # Trade at ts=2 (after 1.25 ms effective) → fill
    sim.current_ts = 2
    sim.step_to(2)
    sim.on_trade(TradeEvent(ts=2, side="buy", price=101.0, size=60.0))
    assert len(sim.fills) == 1


# ---------- latency ----------

def test_order_not_live_before_latency_elapses():
    sim = _make_sim(latency_ms=5)
    sim.current_ts = 0
    sim.place("ask", 101.0, 10.0)
    # trade at ts=3 (before order effective at ts=5) → no fill
    sim.current_ts = 3
    sim.step_to(3)
    sim.on_trade(TradeEvent(ts=3, side="buy", price=101.0, size=1000.0))
    assert len(sim.fills) == 0


def test_order_live_after_latency_elapses():
    sim = _make_sim(latency_ms=5)
    sim.current_ts = 0
    sim.place("ask", 101.0, 10.0)
    # step to ts=5 activates the order; queue_ahead read from book at 5
    sim.current_ts = 5
    sim.step_to(5)
    # Big trade that clears the level's queue_ahead (40) and then eats us
    sim.on_trade(TradeEvent(ts=5, side="buy", price=101.0, size=60.0))
    assert len(sim.fills) == 1
    assert sim.fills[0].size == 10.0


def test_cancel_before_trade_prevents_fill():
    sim = _make_sim(latency_ms=0)   # zero latency for clarity
    sim.current_ts = 0
    oid = sim.place("ask", 101.0, 10.0)
    sim.step_to(0)
    sim.cancel(oid)
    sim.step_to(0)
    sim.on_trade(TradeEvent(ts=0, side="buy", price=101.0, size=60.0))
    assert len(sim.fills) == 0


def test_cancel_delayed_by_latency_fills_during_window():
    sim = _make_sim(latency_ms=10)
    sim.current_ts = 0
    oid = sim.place("ask", 101.0, 10.0)
    sim.step_to(10)                    # order now live
    sim.current_ts = 10
    sim.cancel(oid)                    # cancel effective at ts=20
    # trade at ts=15 — within the window, cancel not yet applied
    sim.current_ts = 15
    sim.step_to(15)
    sim.on_trade(TradeEvent(ts=15, side="buy", price=101.0, size=60.0))
    assert len(sim.fills) == 1


# ---------- queue position ----------

def test_queue_ahead_blocks_fill_until_consumed():
    sim = _make_sim(latency_ms=0)
    sim.current_ts = 0
    sim.place("ask", 101.0, 10.0)
    sim.step_to(0)
    # Trade of 20 < queue_ahead (40) → only shrinks queue, no fill
    sim.on_trade(TradeEvent(ts=0, side="buy", price=101.0, size=20.0))
    assert len(sim.fills) == 0
    # Next trade of 30: eats remaining 20 queue, fills 10
    sim.on_trade(TradeEvent(ts=1, side="buy", price=101.0, size=30.0))
    assert len(sim.fills) == 1
    assert sim.fills[0].size == 10.0


def test_partial_fill_then_remainder():
    sim = _make_sim(latency_ms=0)
    sim.current_ts = 0
    # Empty-level order to test pure partial: place at a price nothing else is at
    sim.place("ask", 100.5, 10.0)   # queue_ahead=0 (no existing at 100.5)
    sim.step_to(0)
    sim.on_trade(TradeEvent(ts=0, side="buy", price=100.5, size=3.0))
    sim.on_trade(TradeEvent(ts=1, side="buy", price=100.5, size=20.0))
    assert len(sim.fills) == 2
    assert sim.fills[0].size == 3.0
    assert sim.fills[1].size == 7.0
    # order now fully filled, no more fills
    sim.on_trade(TradeEvent(ts=2, side="buy", price=100.5, size=5.0))
    assert len(sim.fills) == 2


def test_book_update_does_not_advance_queue():
    sim = _make_sim(latency_ms=0)
    sim.current_ts = 0
    sim.place("ask", 101.0, 10.0)
    sim.step_to(0)
    # book update shrinks level (cancels ahead); conservative MVP: do NOT
    # credit this as queue advance
    sim.on_book_event(BookEvent(
        ts=1, seq=1, action="update",
        bids=[], asks=[(101.0, 10.0, 1)],
    ))
    # queue_ahead unchanged — a trade of 40 still fills me 0
    sim.on_trade(TradeEvent(ts=2, side="buy", price=101.0, size=40.0))
    assert len(sim.fills) == 0


# ---------- side semantics ----------

def test_taker_buy_hits_asks_not_bids():
    sim = _make_sim(latency_ms=0)
    sim.current_ts = 0
    sim.place("bid", 100.0, 10.0)
    sim.place("ask", 101.0, 10.0)
    sim.step_to(0)
    # taker buys at 101 → should fill the ASK, not the bid
    sim.on_trade(TradeEvent(ts=0, side="buy", price=101.0, size=60.0))
    assert len(sim.fills) == 1
    assert sim.fills[0].side == "ask"


def test_taker_sell_hits_bids_not_asks():
    sim = _make_sim(latency_ms=0)
    sim.current_ts = 0
    sim.place("bid", 100.0, 10.0)
    sim.place("ask", 101.0, 10.0)
    sim.step_to(0)
    sim.on_trade(TradeEvent(ts=0, side="sell", price=100.0, size=60.0))
    assert len(sim.fills) == 1
    assert sim.fills[0].side == "bid"


def test_trade_at_worse_price_does_not_fill_far_orders():
    """A taker sell at price 99 should not fill a bid at 100 (would need
    price ≤ 99 on my side to be eligible — not the case here).
    Wait, actually: a seller takes bids; my bid at 100 is better than trade
    price 99, so it IS eligible (100 ≥ 99). Reverse the check."""
    # This test instead: taker sell at 100.5 does not fill a bid at 100.0.
    sim = _make_sim(latency_ms=0)
    sim.current_ts = 0
    sim.place("bid", 100.0, 10.0)
    sim.step_to(0)
    # seller wants 100.5; my bid at 100.0 < 100.5, not eligible
    sim.on_trade(TradeEvent(ts=0, side="sell", price=100.5, size=60.0))
    assert len(sim.fills) == 0


# ---------- PnL / accounting ----------

def test_cash_and_inventory_after_ask_fill():
    sim = _make_sim(latency_ms=0, fee_rate_bps=-0.5)
    sim.current_ts = 0
    sim.place("ask", 101.0, 10.0)
    sim.step_to(0)
    sim.on_trade(TradeEvent(ts=0, side="buy", price=101.0, size=60.0))
    # sold 10 contracts @ 101, 0.01 BTC/contract → notional = 101*10*0.01 = 10.1 USDT
    # inventory: -10 contracts; cash: +10.1 notional + rebate
    # rebate = -(-5e-5) * 10.1 = 0.000505 USDT
    assert sim.inventory == -10.0
    assert sim.cash == pytest.approx(10.1 + 0.000505)
    assert sim.fills[0].rebate == pytest.approx(0.000505)


def test_cash_and_inventory_after_bid_fill():
    sim = _make_sim(latency_ms=0, fee_rate_bps=-0.5)
    sim.current_ts = 0
    sim.place("bid", 100.5, 10.0)  # empty level, queue_ahead=0
    sim.step_to(0)
    sim.on_trade(TradeEvent(ts=0, side="sell", price=100.5, size=20.0))
    # bought 10 contracts @ 100.5; notional = 10.05 USDT
    assert sim.inventory == 10.0
    # cash: -10.05 + rebate (+)
    rebate = 5e-5 * 10.05
    assert sim.cash == pytest.approx(-10.05 + rebate)


def test_mark_to_market_includes_inventory():
    sim = _make_sim(latency_ms=0)
    sim.current_ts = 0
    sim.place("ask", 101.0, 10.0)
    sim.step_to(0)
    sim.on_trade(TradeEvent(ts=0, side="buy", price=101.0, size=60.0))
    # Now short 10 contracts from $101. If mid rebounds to $100.5 we profit.
    pnl_at_100_5 = sim.mark_to_market(100.5)
    # cash = 10.1 notional + 0.000505 rebate = 10.100505
    # mtm  = cash + (-10) * 100.5 * 0.01  = 10.100505 - 10.05 = 0.050505
    assert pnl_at_100_5 == pytest.approx(10.100505 - 10.05)


# ---------- API guards ----------

def test_place_rejects_bad_side():
    sim = _make_sim()
    with pytest.raises(ValueError):
        sim.place("middle", 100.0, 1.0)


def test_place_rejects_nonpositive_size():
    sim = _make_sim()
    with pytest.raises(ValueError):
        sim.place("bid", 100.0, 0.0)


def test_trade_rejects_bad_side():
    sim = _make_sim()
    with pytest.raises(ValueError):
        sim.on_trade(TradeEvent(ts=0, side="both", price=100.0, size=1.0))


# ---------- explicit taker execution ----------

def _make_depth_sim(latency_ms: int = 0) -> MakerSimulator:
    sim = MakerSimulator(
        latency_ms=latency_ms,
        fee_rate_bps=-0.5,
        contract_size=0.01,
        tick_size=0.1,
    )
    sim.current_ts = 0
    sim.on_book_event(BookEvent(
        ts=0, seq=0, action=SNAPSHOT,
        bids=[(100.0, 100.0, 5), (99.9, 200.0, 10)],
        asks=[(100.1, 10.0, 2), (100.2, 20.0, 3), (100.5, 100.0, 5)],
    ))
    return sim


def test_take_buy_sweeps_asks_and_records_vwap_fee_inventory():
    sim = _make_depth_sim()
    sim.take("buy", 25.0, taker_fee_bps=2.0)
    sim.step_to(0)
    assert len(sim.taker_fills) == 1
    f = sim.taker_fills[0]
    expected_px = (100.1 * 10.0 + 100.2 * 15.0) / 25.0
    expected_notional = expected_px * 25.0 * 0.01
    expected_fee = expected_notional * 0.0002
    assert f.side == "buy"
    assert f.price == pytest.approx(expected_px)
    assert f.size == pytest.approx(25.0)
    assert f.fee == pytest.approx(expected_fee)
    assert f.fully_filled is True
    assert sim.inventory == pytest.approx(25.0)
    assert sim.cash == pytest.approx(-expected_notional - expected_fee)
    assert len(sim.fills) == 0


def test_take_sell_sweeps_bids_and_records_cash_inventory():
    sim = _make_depth_sim()
    sim.take("sell", 150.0, taker_fee_bps=2.0)
    sim.step_to(0)
    f = sim.taker_fills[0]
    expected_px = (100.0 * 100.0 + 99.9 * 50.0) / 150.0
    expected_notional = expected_px * 150.0 * 0.01
    expected_fee = expected_notional * 0.0002
    assert f.side == "sell"
    assert f.price == pytest.approx(expected_px)
    assert f.size == pytest.approx(150.0)
    assert sim.inventory == pytest.approx(-150.0)
    assert sim.cash == pytest.approx(expected_notional - expected_fee)


def test_take_partial_fill_when_book_depth_insufficient():
    sim = _make_depth_sim()
    sim.take("buy", 500.0, taker_fee_bps=2.0)
    sim.step_to(0)
    f = sim.taker_fills[0]
    assert f.requested_size == pytest.approx(500.0)
    assert f.size == pytest.approx(130.0)
    assert f.fully_filled is False


def test_take_respects_max_slippage_ticks():
    sim = _make_depth_sim()
    sim.take("buy", 50.0, taker_fee_bps=2.0, max_slippage_ticks=2)
    sim.step_to(0)
    f = sim.taker_fills[0]
    # best ask is 100.1; cap at 100.3 permits 100.1 and 100.2 only.
    assert f.size == pytest.approx(30.0)
    assert f.fully_filled is False
    assert f.price == pytest.approx((100.1 * 10.0 + 100.2 * 20.0) / 30.0)


def test_take_is_delayed_by_latency():
    sim = _make_depth_sim(latency_ms=5)
    sim.current_ts = 0
    sim.take("buy", 10.0, taker_fee_bps=2.0)
    sim.current_ts = 4
    sim.step_to(4)
    assert sim.taker_fills == []
    sim.current_ts = 5
    sim.step_to(5)
    assert len(sim.taker_fills) == 1


def test_take_rejects_bad_params():
    sim = _make_depth_sim()
    with pytest.raises(ValueError):
        sim.take("hold", 1.0)
    with pytest.raises(ValueError):
        sim.take("buy", 0.0)
    with pytest.raises(ValueError):
        sim.take("buy", 1.0, taker_fee_bps=-1.0)
    with pytest.raises(ValueError):
        sim.take("buy", 1.0, max_slippage_ticks=-1.0)
