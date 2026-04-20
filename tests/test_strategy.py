"""Tests for strategies: trigger conditions + quote placement semantics."""
from __future__ import annotations

import pytest

from btc_mm.orderbook import Event as BookEvent, SNAPSHOT
from btc_mm.simulator import MakerSimulator, TradeEvent
from btc_mm.strategy import (
    DrawdownStopStrategy,
    InventoryAwareStrategy,
    MicropriceEventDrivenStrategy,
    MidPriceStrategy,
    MultiLevelSkewStrategy,
)


def _make_sim(latency_ms: float = 0.0) -> MakerSimulator:
    sim = MakerSimulator(latency_ms=latency_ms, fee_rate_bps=-0.5, contract_size=0.01)
    sim.current_ts = 0
    sim.on_book_event(BookEvent(
        ts=0, seq=0, action=SNAPSHOT,
        bids=[(100.0, 50.0, 5)],
        asks=[(100.1, 50.0, 5)],
    ))
    return sim


def _apply_book_update(sim: MakerSimulator, ts: int, seq: int,
                      bids=None, asks=None) -> None:
    sim.current_ts = ts
    sim.on_book_event(BookEvent(
        ts=ts, seq=seq, action="update",
        bids=bids or [],
        asks=asks or [],
    ))


# ---------- MidPriceStrategy ----------

def test_midprice_quotes_both_sides_at_bbo():
    sim = _make_sim()
    strat = MidPriceStrategy(size=1.0, requote_ms=100)
    strat.on_event(0, sim)
    sim.step_to(0)
    orders = [o for o in sim.orders.values() if o.is_alive]
    assert len(orders) == 2
    sides = sorted(o.side for o in orders)
    assert sides == ["ask", "bid"]
    assert sim.orders[strat._bid_id].price == 100.0
    assert sim.orders[strat._ask_id].price == 100.1


def test_midprice_respects_requote_timer():
    sim = _make_sim()
    strat = MidPriceStrategy(size=1.0, requote_ms=100)
    strat.on_event(0, sim)
    first_bid = strat._bid_id
    # Re-call before requote_ms → should not refresh
    strat.on_event(50, sim)
    assert strat._bid_id == first_bid
    # After requote_ms → refresh
    strat.on_event(150, sim)
    assert strat._bid_id != first_bid


# ---------- MicropriceEventDrivenStrategy ----------

def test_microprice_quotes_on_first_event():
    sim = _make_sim()
    strat = MicropriceEventDrivenStrategy(size=1.0)
    strat.on_event(0, sim)
    sim.step_to(0)
    assert strat._bid_id is not None
    assert strat._ask_id is not None


def test_microprice_does_not_requote_when_nothing_changed():
    sim = _make_sim()
    strat = MicropriceEventDrivenStrategy(
        size=1.0, fair_move_threshold_ticks=0.3, tick_size=0.1,
    )
    strat.on_event(0, sim)
    first_bid = strat._bid_id
    # No book change, same call → no new quote
    strat.on_event(1, sim)
    assert strat._bid_id == first_bid


def test_microprice_requotes_on_bbo_shift():
    sim = _make_sim()
    strat = MicropriceEventDrivenStrategy(size=1.0)
    strat.on_event(0, sim)
    first_bid = strat._bid_id

    # Best bid moves up to 100.05 → BBO shifted
    _apply_book_update(sim, ts=10, seq=1, bids=[(100.05, 20.0, 2)])
    strat.on_event(10, sim)
    sim.step_to(10)   # flush pending place actions (effective_ts = 10 + 0 latency)
    assert strat._bid_id != first_bid
    assert sim.orders[strat._bid_id].price == 100.05


def test_microprice_requotes_on_fair_value_move():
    sim = _make_sim()
    strat = MicropriceEventDrivenStrategy(
        size=1.0, fair_move_threshold_ticks=0.1, tick_size=0.1,   # 0.01 threshold
    )
    strat.on_event(0, sim)
    first_bid = strat._bid_id

    # Shift bid size up dramatically → microprice moves toward ask, but BBO unchanged
    _apply_book_update(sim, ts=10, seq=1, bids=[(100.0, 5000.0, 100)])
    strat.on_event(10, sim)
    # micro should move; with threshold 0.01 this should trigger requote
    assert strat._bid_id != first_bid


def test_microprice_suppressed_below_fair_move_threshold():
    sim = _make_sim()
    strat = MicropriceEventDrivenStrategy(
        size=1.0, fair_move_threshold_ticks=5.0, tick_size=0.1,   # 0.5 threshold (huge)
    )
    strat.on_event(0, sim)
    first_bid = strat._bid_id

    # Tiny imbalance shift; micro moves very little; with big threshold → no requote
    _apply_book_update(sim, ts=10, seq=1, bids=[(100.0, 51.0, 5)])
    strat.on_event(10, sim)
    assert strat._bid_id == first_bid


def test_microprice_pauses_when_spread_too_wide():
    sim = _make_sim()
    strat = MicropriceEventDrivenStrategy(
        size=1.0, spread_filter_ticks=3, tick_size=0.1,
    )
    strat.on_event(0, sim)
    assert strat._bid_id is not None

    # Widen spread to 5 ticks (0.5) — remove current best bid, pushing bb down
    _apply_book_update(sim, ts=10, seq=1, bids=[(100.0, 0.0, 0), (99.6, 10.0, 1)])
    strat.on_event(10, sim)
    sim.step_to(10)
    # Both sides cancelled, strategy state reset
    assert strat._bid_id is None
    assert strat._ask_id is None
    # No live orders
    alive = [o for o in sim.orders.values() if o.is_alive]
    assert alive == []


def test_microprice_resumes_after_spread_normalizes():
    sim = _make_sim()
    strat = MicropriceEventDrivenStrategy(
        size=1.0, spread_filter_ticks=3, tick_size=0.1,
    )
    strat.on_event(0, sim)
    # Widen → pause
    _apply_book_update(sim, ts=10, seq=1, bids=[(100.0, 0.0, 0), (99.6, 10.0, 1)])
    strat.on_event(10, sim)
    assert strat._bid_id is None

    # Bring back: restore bid at 100.0 with size
    _apply_book_update(sim, ts=20, seq=2, bids=[(100.0, 50.0, 5)])
    strat.on_event(20, sim)
    assert strat._bid_id is not None
    assert strat._ask_id is not None


# ---------- InventoryAwareStrategy (Phase 4) — hard mode (default) ----------

def _inv_strat(skew_mode="hard", **kw):
    return InventoryAwareStrategy(
        size=kw.pop("size", 1.0),
        max_position_contracts=kw.pop("max_position_contracts", 10.0),
        skew_mode=skew_mode,
        fair_move_threshold_ticks=kw.pop("fair_move_threshold_ticks", 0.1),
        **kw,
    )


def test_inv_hard_full_size_below_cap():
    sim = _make_sim()
    strat = _inv_strat(skew_mode="hard")
    sim.inventory = 5.0   # below cap, should be full size on both sides
    strat.on_event(0, sim)
    sim.step_to(0)
    assert sim.orders[strat._bid_id].original_size == pytest.approx(1.0)
    assert sim.orders[strat._ask_id].original_size == pytest.approx(1.0)


def test_inv_hard_suppresses_bid_at_max_long():
    sim = _make_sim()
    strat = _inv_strat(skew_mode="hard")
    sim.inventory = 10.0
    strat.on_event(0, sim)
    sim.step_to(0)
    assert strat._bid_id is None
    assert strat._ask_id is not None


def test_inv_hard_suppresses_ask_at_max_short():
    sim = _make_sim()
    strat = _inv_strat(skew_mode="hard")
    sim.inventory = -10.0
    strat.on_event(0, sim)
    sim.step_to(0)
    assert strat._bid_id is not None
    assert strat._ask_id is None


# ---------- InventoryAwareStrategy — linear mode ----------

def test_inv_linear_full_size_when_flat():
    sim = _make_sim()
    strat = _inv_strat(skew_mode="linear")
    sim.inventory = 0.0
    strat.on_event(0, sim)
    sim.step_to(0)
    assert sim.orders[strat._bid_id].original_size == pytest.approx(1.0)
    assert sim.orders[strat._ask_id].original_size == pytest.approx(1.0)


def test_inv_linear_shrinks_bid_when_long():
    sim = _make_sim()
    strat = _inv_strat(skew_mode="linear")
    sim.inventory = 5.0   # halfway to cap
    strat.on_event(0, sim)
    sim.step_to(0)
    assert sim.orders[strat._bid_id].original_size == pytest.approx(0.5)
    assert sim.orders[strat._ask_id].original_size == pytest.approx(1.0)


def test_inv_linear_shrinks_ask_when_short():
    sim = _make_sim()
    strat = _inv_strat(skew_mode="linear")
    sim.inventory = -5.0
    strat.on_event(0, sim)
    sim.step_to(0)
    assert sim.orders[strat._bid_id].original_size == pytest.approx(1.0)
    assert sim.orders[strat._ask_id].original_size == pytest.approx(0.5)


# ---------- validation ----------

def test_inv_rejects_bad_max_position():
    with pytest.raises(ValueError):
        InventoryAwareStrategy(size=1.0, max_position_contracts=0)


def test_inv_rejects_bad_skew_mode():
    with pytest.raises(ValueError):
        InventoryAwareStrategy(size=1.0, skew_mode="cubic")


# ---------- DrawdownStopStrategy (Phase 4 v2) ----------

def test_dd_quotes_normally_before_trigger():
    sim = _make_sim()
    strat = DrawdownStopStrategy(
        size=1.0, trigger_drawdown_usdt=50.0, resume_drawdown_usdt=25.0,
        fair_move_threshold_ticks=0.1,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    assert strat._bid_id is not None
    assert strat._ask_id is not None
    assert not strat._paused


def test_dd_pauses_when_drawdown_exceeds_trigger():
    sim = _make_sim()
    strat = DrawdownStopStrategy(
        size=1.0, trigger_drawdown_usdt=5.0, resume_drawdown_usdt=2.0,
        fair_move_threshold_ticks=0.1,
    )
    # Force negative MTM by setting cash lower than peak
    sim.cash = 10.0   # initial peak = 10
    strat.on_event(0, sim)   # peak gets set to 10
    sim.step_to(0)
    assert not strat._paused

    # Simulate a $6 drawdown (below peak 10 → mtm=4 → dd=6 > trigger 5)
    sim.cash = 4.0
    # Trigger book change so on_event actually runs (strategy is event-driven)
    _apply_book_update(sim, ts=10, seq=1, bids=[(100.05, 20.0, 2)])
    strat.on_event(10, sim)
    assert strat._paused


def test_dd_resumes_after_recovery():
    sim = _make_sim()
    strat = DrawdownStopStrategy(
        size=1.0, trigger_drawdown_usdt=5.0, resume_drawdown_usdt=2.0,
        fair_move_threshold_ticks=0.1,
    )
    sim.cash = 10.0
    strat.on_event(0, sim)
    # Trigger pause
    sim.cash = 4.0
    _apply_book_update(sim, ts=10, seq=1, bids=[(100.05, 20.0, 2)])
    strat.on_event(10, sim)
    assert strat._paused

    # Recover partially (dd = 10-8 = 2, at resume threshold) → exit pause
    sim.cash = 8.0
    _apply_book_update(sim, ts=20, seq=2, bids=[(100.06, 25.0, 3)])
    strat.on_event(20, sim)
    assert not strat._paused


def test_dd_hysteresis_doesnt_flip_midrange():
    sim = _make_sim()
    strat = DrawdownStopStrategy(
        size=1.0, trigger_drawdown_usdt=10.0, resume_drawdown_usdt=3.0,
    )
    sim.cash = 100.0
    strat.on_event(0, sim)
    # drawdown between resume (3) and trigger (10) — should stay in current state (not paused)
    sim.cash = 94.0    # dd = 6
    _apply_book_update(sim, ts=10, seq=1, bids=[(100.05, 20.0, 2)])
    strat.on_event(10, sim)
    assert not strat._paused


def test_dd_rejects_bad_thresholds():
    with pytest.raises(ValueError):
        DrawdownStopStrategy(trigger_drawdown_usdt=0)
    with pytest.raises(ValueError):
        DrawdownStopStrategy(trigger_drawdown_usdt=10, resume_drawdown_usdt=10)
    with pytest.raises(ValueError):
        DrawdownStopStrategy(trigger_drawdown_usdt=10, resume_drawdown_usdt=15)


# ---------- MultiLevelSkewStrategy (Phase 5.0) ----------


def _alive_orders_sorted(sim):
    """Return (bids, asks) lists of alive orders, each sorted by price ASC."""
    alive = [o for o in sim.orders.values() if o.is_alive]
    bids = sorted([o for o in alive if o.side == "bid"], key=lambda o: o.price)
    asks = sorted([o for o in alive if o.side == "ask"], key=lambda o: o.price)
    return bids, asks


def test_p5_single_level_joins_bbo_when_tight_spread():
    """spread=1 tick + n_levels=1 + inv=0 → 挂 bb / ba 各一单"""
    sim = _make_sim()
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, inside_threshold_ticks=3,
        skew_coef_ticks=0.1, requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 1 and len(asks) == 1
    assert bids[0].price == pytest.approx(100.0)
    assert asks[0].price == pytest.approx(100.1)
    assert bids[0].size == pytest.approx(1.0)


def test_p5_multi_level_pyramid_sizes():
    """n_levels=3, size_multiplier=2.0 → 每档 size 按 1, 2, 4 递增"""
    sim = _make_sim()
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=3, size_multiplier=2.0,
        level_spacing_ticks=1.0, inside_threshold_ticks=3,
        skew_coef_ticks=0.0, requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 3 and len(asks) == 3
    # Bids sorted ASC by price → outermost first in our pyramid logic has the
    # LARGEST size. Innermost = closest to BBO = smallest size.
    # bids[-1] is highest price = innermost (level 0)
    assert bids[-1].size == pytest.approx(1.0)   # level 0: base
    assert bids[-2].size == pytest.approx(2.0)   # level 1: base * 2
    assert bids[-3].size == pytest.approx(4.0)   # level 2: base * 4
    assert asks[0].size == pytest.approx(1.0)    # innermost ask
    assert asks[1].size == pytest.approx(2.0)
    assert asks[2].size == pytest.approx(4.0)


def test_p5_multi_level_spacing():
    """n_levels=3 应该挂在 bb / bb-tick / bb-2tick (and mirror for ask)"""
    sim = _make_sim()
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=3, level_spacing_ticks=1.0,
        size_multiplier=1.0, inside_threshold_ticks=3,
        skew_coef_ticks=0.0, requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    bid_prices = sorted([o.price for o in bids], reverse=True)
    ask_prices = sorted([o.price for o in asks])
    assert bid_prices[0] == pytest.approx(100.0)
    assert bid_prices[1] == pytest.approx(99.9)
    assert bid_prices[2] == pytest.approx(99.8)
    assert ask_prices[0] == pytest.approx(100.1)
    assert ask_prices[1] == pytest.approx(100.2)
    assert ask_prices[2] == pytest.approx(100.3)


def test_p5_inside_spread_when_wide():
    """spread=3 ticks → 第一档挂在 bb+tick / ba-tick (inside-spread)"""
    sim = _make_sim()
    # Widen spread to 3 ticks
    _apply_book_update(sim, ts=1, seq=1, asks=[(100.3, 50.0, 5), (100.1, 0.0, 0)])
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, inside_threshold_ticks=3, inside_depth_ticks=1,
        skew_coef_ticks=0.0, requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(1, sim)
    sim.step_to(1)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 1 and len(asks) == 1
    assert bids[0].price == pytest.approx(100.1)  # bb (100.0) + 1 tick
    assert asks[0].price == pytest.approx(100.2)  # ba (100.3) - 1 tick


def test_p5_skew_shifts_quotes_down_when_long():
    """inv > 0 → center 下移 → bid/ask 都往下移（ask 更接近 BBO = aggressive）"""
    sim = _make_sim()
    sim.inventory = 3.0  # long 3 contracts
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, inside_threshold_ticks=3,
        skew_coef_ticks=0.1, max_skew_ticks=10.0,
        requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    # skew_ticks = 0.1 * 3 = 0.3; center = 100.05 - 0.03 = 100.02
    # offset = 0.05; bid_raw = 99.97 → floor = 99.9
    # ask_raw = 100.07 → ceil = 100.1 (= ba, still > bb)
    assert len(bids) == 1
    assert bids[0].price == pytest.approx(99.9)   # pulled below bb
    assert len(asks) == 1
    assert asks[0].price == pytest.approx(100.1)  # stays at ba


def test_p5_skew_symmetric_when_short():
    """inv < 0 → center 上移 → bid 更 aggressive, ask 拉远"""
    sim = _make_sim()
    sim.inventory = -3.0
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, inside_threshold_ticks=3,
        skew_coef_ticks=0.1, max_skew_ticks=10.0,
        requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    # skew_ticks = -0.3; center = 100.05 + 0.03 = 100.08
    assert bids[0].price == pytest.approx(100.0)  # stays at bb
    assert asks[0].price == pytest.approx(100.2)  # pulled above ba


def test_p5_skew_clamped_at_max():
    """极大 inv → skew_ticks 不超过 max_skew_ticks"""
    sim = _make_sim()
    sim.inventory = 1000.0  # raw skew would be 100 ticks
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, inside_threshold_ticks=3,
        skew_coef_ticks=0.1, max_skew_ticks=5.0,
        requote_ms=0, fair_move_threshold_ticks=0.0, spread_filter_ticks=200,
    )
    # Directly check the clamp function
    assert strat._clamp_skew_ticks(1000.0) == 5.0
    assert strat._clamp_skew_ticks(-1000.0) == -5.0
    assert strat._clamp_skew_ticks(30.0) == 3.0   # not clamped


def test_p5_pause_when_spread_too_wide():
    """spread > spread_filter_ticks → cancel all, no quotes"""
    sim = _make_sim()
    _apply_book_update(sim, ts=1, seq=1, asks=[(200.0, 50.0, 5), (100.1, 0.0, 0)])
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=3, inside_threshold_ticks=3,
        skew_coef_ticks=0.0, requote_ms=0, fair_move_threshold_ticks=0.0,
        spread_filter_ticks=10,  # 10 ticks = 1.0, but spread here is 100
    )
    strat.on_event(1, sim)
    sim.step_to(1)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 0 and len(asks) == 0


def test_p5_requote_gate_respects_min_interval():
    """requote_ms=100 → 100ms 内第二次 on_event 不 requote"""
    sim = _make_sim()
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, inside_threshold_ticks=3,
        skew_coef_ticks=0.1, requote_ms=100, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids_first, _ = _alive_orders_sorted(sim)
    assert len(bids_first) == 1
    # Change inventory to trigger fair move — but requote gate should block
    sim.current_ts = 50
    sim.inventory = 10.0
    strat.on_event(50, sim)
    sim.step_to(50)
    bids_second, _ = _alive_orders_sorted(sim)
    # No re-quote happened → bid price unchanged (still at bb)
    assert bids_second[0].price == bids_first[0].price
    # Now jump past requote_ms
    sim.current_ts = 150
    strat.on_event(150, sim)
    sim.step_to(150)
    bids_third, _ = _alive_orders_sorted(sim)
    # Now fair moved (inv=10 → skew 1 tick → center shifted) → requote happens
    assert bids_third[0].price != bids_first[0].price


def test_p5_never_crosses_market():
    """Quotes should never become taker (bid >= ba or ask <= bb)"""
    sim = _make_sim()
    sim.inventory = 50.0  # large long → strong skew pulls prices way down
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=3, inside_threshold_ticks=3,
        skew_coef_ticks=0.1, max_skew_ticks=5.0,
        requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    # bb=100.0, ba=100.1 → skew clamped to 5 ticks → center ≈ 99.55
    # Any ask at or below bb=100.0 gets skipped
    for o in bids:
        assert o.price < sim.book.best_ask
    for o in asks:
        assert o.price > sim.book.best_bid


def test_p5_rejects_bad_params():
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(base_size=0)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(skew_coef_ticks=-0.1)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(max_skew_ticks=0)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(max_pos_soft_contracts=0)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(max_pos_soft_contracts=10, max_pos_hard_contracts=5)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(inside_threshold_ticks=0)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(inside_depth_ticks=0)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(n_levels=0)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(level_spacing_ticks=0)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(size_multiplier=0)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(tick_size=0)


# ---------- Phase 5.0b: size taper + hard cap ----------


def test_p5b_size_scale_taper_function():
    """_size_scale returns 1 below soft, 0 above hard, linear in between"""
    strat = MultiLevelSkewStrategy(
        base_size=1.0, max_pos_soft_contracts=10.0, max_pos_hard_contracts=20.0,
    )
    # Bid side: long inventory reduces bid scale
    assert strat._size_scale(0.0, "bid") == pytest.approx(1.0)   # no inv
    assert strat._size_scale(5.0, "bid") == pytest.approx(1.0)   # below soft
    assert strat._size_scale(10.0, "bid") == pytest.approx(1.0)  # at soft
    assert strat._size_scale(15.0, "bid") == pytest.approx(0.5)  # midway
    assert strat._size_scale(20.0, "bid") == pytest.approx(0.0)  # at hard
    assert strat._size_scale(100.0, "bid") == pytest.approx(0.0) # way above
    # Short inventory doesn't affect bid scale
    assert strat._size_scale(-50.0, "bid") == pytest.approx(1.0)
    # Ask side: mirror (short inventory reduces ask scale)
    assert strat._size_scale(0.0, "ask") == pytest.approx(1.0)
    assert strat._size_scale(-15.0, "ask") == pytest.approx(0.5)
    assert strat._size_scale(-20.0, "ask") == pytest.approx(0.0)
    assert strat._size_scale(50.0, "ask") == pytest.approx(1.0)


def test_p5b_size_tapers_when_approaching_soft_cap():
    """inv between soft and hard → bid size linearly reduced, ask full"""
    sim = _make_sim()
    sim.inventory = 15.0  # midway between soft=10 hard=20
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1,
        max_pos_soft_contracts=10.0, max_pos_hard_contracts=20.0,
        skew_coef_ticks=0.0,  # disable skew to isolate taper
        inside_threshold_ticks=3, requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 1
    assert bids[0].size == pytest.approx(0.5)  # tapered to 50%
    assert len(asks) == 1
    assert asks[0].size == pytest.approx(1.0)  # ask unaffected


def test_p5b_hard_cap_shuts_bid_side_when_long():
    """inv >= hard_cap → bid completely off, ask still quotes"""
    sim = _make_sim()
    sim.inventory = 25.0  # at hard cap
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=3,  # even with multi-level, bid should be off
        max_pos_soft_contracts=10.0, max_pos_hard_contracts=20.0,
        skew_coef_ticks=0.0, inside_threshold_ticks=3,
        requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 0   # hard-capped off
    assert len(asks) >= 1   # still quoting ask


def test_p5b_hard_cap_shuts_ask_side_when_short():
    """inv <= -hard_cap → ask off, bid still quotes"""
    sim = _make_sim()
    sim.inventory = -25.0
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=3,
        max_pos_soft_contracts=10.0, max_pos_hard_contracts=20.0,
        skew_coef_ticks=0.0, inside_threshold_ticks=3,
        requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) >= 1
    assert len(asks) == 0


# ---------- Phase 5.1: OFI signal ----------


def test_p51_ofi_disabled_by_default():
    """enable_ofi=False → OFI state never updated, ofi_norm stays 0"""
    sim = _make_sim()
    strat = MultiLevelSkewStrategy(base_size=1.0, n_levels=1)
    # No enable_ofi → default False
    strat.on_event(0, sim)
    _apply_book_update(sim, ts=10, seq=1, bids=[(100.0, 100.0, 10)])  # huge bid size
    strat.on_event(10, sim)
    assert strat._ofi_normalized() == 0.0


def test_p51_ofi_positive_when_bid_size_grows():
    """Bid size at BBO grows → positive OFI contribution"""
    sim = _make_sim()
    # Initial BBO at 100.0/100.1 with size 50 each
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, enable_ofi=True,
        ofi_window_ms=10_000, ofi_bias_coef_ticks=0.0,
        skew_coef_ticks=0.0, inside_threshold_ticks=99,
        requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    # Bid size grows at same price → e = +(new - old) = +50
    _apply_book_update(sim, ts=10, seq=1, bids=[(100.0, 100.0, 10)])
    strat.on_event(10, sim)
    assert strat._ofi_sum > 0
    assert strat._ofi_normalized() == pytest.approx(1.0)  # only positive events


def test_p51_ofi_negative_when_ask_size_grows():
    """Ask size at BBO grows (more sell pressure) → negative OFI"""
    sim = _make_sim()
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, enable_ofi=True,
        ofi_window_ms=10_000, ofi_bias_coef_ticks=0.0,
        skew_coef_ticks=0.0, inside_threshold_ticks=99,
        requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    # Ask size grows: e_ask = -(new - old) = -50
    _apply_book_update(sim, ts=10, seq=1, asks=[(100.1, 100.0, 10)])
    strat.on_event(10, sim)
    assert strat._ofi_sum < 0
    assert strat._ofi_normalized() == pytest.approx(-1.0)


def test_p51_ofi_window_expires_old_events():
    """Events older than window_ms get purged from rolling sum"""
    sim = _make_sim()
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, enable_ofi=True,
        ofi_window_ms=100,  # short window
        skew_coef_ticks=0.0, inside_threshold_ticks=99,
        requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    _apply_book_update(sim, ts=10, seq=1, bids=[(100.0, 100.0, 10)])
    strat.on_event(10, sim)
    assert strat._ofi_sum > 0
    # Advance past window — next on_event should purge
    _apply_book_update(sim, ts=200, seq=2, bids=[(100.0, 100.0, 10)])
    strat.on_event(200, sim)
    # Earlier +50 event at ts=10 is now older than 200-100=100 cutoff → expired
    # New event at ts=200 is +0 (size unchanged) so no new contribution
    assert strat._ofi_sum == pytest.approx(0.0)


def test_p51_ofi_bias_shifts_center_up_when_positive():
    """Positive OFI → center shifted up → bid & ask both move up (within spread)"""
    sim = _make_sim()
    # Widen spread to 3 ticks (bb=100.0, ba=100.3) so shifted bid still fits below ba
    _apply_book_update(sim, ts=0, seq=0, asks=[(100.3, 50.0, 5), (100.1, 0.0, 0)])
    strat_ofi = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, enable_ofi=True,
        ofi_window_ms=10_000, ofi_bias_coef_ticks=1.0,  # 1 tick bias
        ofi_taper_relief=0.0,  # isolate bias
        skew_coef_ticks=0.0, inside_threshold_ticks=99,  # disable inside-spread
        requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat_ofi.on_event(0, sim)  # initialize prev_bb / prev_ba
    # Grow bid size → +100 contribution → ofi_norm = +1
    _apply_book_update(sim, ts=10, seq=1, bids=[(100.0, 150.0, 15)])
    strat_ofi.on_event(10, sim)
    sim.step_to(10)
    bids, asks = _alive_orders_sorted(sim)
    # base center (no OFI) = 100.15, base_half = 0.15, bid=100.0, ask=100.3
    # With OFI bias +1 tick: center = 100.25 → bid=100.10, ask=100.40
    assert bids[-1].price == pytest.approx(100.1)
    assert asks[0].price == pytest.approx(100.4)


def test_p51_taper_relief_when_long_and_favorable_ofi():
    """inv>0 AND OFI>0 (favorable trend) → bid_scale relaxed above normal taper"""
    sim = _make_sim()
    sim.inventory = 15.0  # midway between soft=10 hard=20 → base scale 0.5
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, enable_ofi=True,
        ofi_window_ms=10_000, ofi_bias_coef_ticks=0.0,  # isolate relief from bias
        ofi_taper_relief=0.5,
        max_pos_soft_contracts=10.0, max_pos_hard_contracts=20.0,
        skew_coef_ticks=0.0, inside_threshold_ticks=99,
        requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    _apply_book_update(sim, ts=10, seq=1, bids=[(100.0, 100.0, 10)])
    strat.on_event(10, sim)
    # inv=15 → default bid_scale = 0.5
    # ofi_norm=+1, inv>0 → aligned → scale *= (1 + 0.5*1) = 1.5
    # 0.5 * 1.5 = 0.75, under the cap of 1.0
    sim.step_to(10)
    bids, _ = _alive_orders_sorted(sim)
    assert bids[0].size == pytest.approx(0.75)


def test_p51_no_relief_when_ofi_opposes_inventory():
    """inv>0 but OFI<0 (adverse) → NO relief, base taper applies"""
    sim = _make_sim()
    sim.inventory = 15.0
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, enable_ofi=True,
        ofi_window_ms=10_000, ofi_bias_coef_ticks=0.0,
        ofi_taper_relief=0.5,
        max_pos_soft_contracts=10.0, max_pos_hard_contracts=20.0,
        skew_coef_ticks=0.0, inside_threshold_ticks=99,
        requote_ms=0, fair_move_threshold_ticks=0.0,
    )
    strat.on_event(0, sim)
    # Make OFI negative (ask size grows)
    _apply_book_update(sim, ts=10, seq=1, asks=[(100.1, 100.0, 10)])
    strat.on_event(10, sim)
    sim.step_to(10)
    bids, _ = _alive_orders_sorted(sim)
    # ofi_norm=-1, inv>0 → opposing → no relief
    # bid_scale stays at 0.5
    assert bids[0].size == pytest.approx(0.5)


def test_p51_ofi_rejects_bad_params():
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(ofi_window_ms=0)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(ofi_bias_coef_ticks=-0.1)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(ofi_taper_relief=-0.1)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(ofi_taper_relief=1.1)
