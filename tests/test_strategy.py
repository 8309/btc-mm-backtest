"""Tests for strategies: trigger conditions + quote placement semantics."""
from __future__ import annotations

import pytest

from btc_mm.orderbook import Event as BookEvent, SNAPSHOT
from btc_mm.simulator import MakerSimulator, TradeEvent
from btc_mm.strategy import (
    DrawdownStopStrategy,
    InventoryAwareStrategy,
    LayeredQuoteStrategy,
    MicropriceEventDrivenStrategy,
    MidPriceStrategy,
    MultiLevelSkewStrategy,
    TrendTakerOverlayStrategy,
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


# ---------- σ-adaptive skew (Phase 5.3) ----------

def test_p53_sigma_mult_is_one_at_warmup():
    strat = MultiLevelSkewStrategy(enable_sigma_adaptive=True)
    assert strat._sigma_regime_mult() == 1.0


def test_p53_sigma_mult_is_one_in_steady_state():
    """Constant-amplitude moves → fast EWMA == slow EWMA → multiplier = 1."""
    strat = MultiLevelSkewStrategy(
        enable_sigma_adaptive=True,
        sigma_fast_halflife_ms=1_000,
        sigma_slow_halflife_ms=10_000,
    )
    # Alternating 1-tick moves every 100 ms for plenty of cycles
    mid = 100.0
    for i in range(1, 10_001):
        mid += 0.1 if i % 2 else -0.1
        strat._update_sigma(ts=i * 100, mid=mid)
    m = strat._sigma_regime_mult()
    assert 0.9 <= m <= 1.1


def test_p53_sigma_mult_spikes_on_vol_burst():
    """After a calm period, a burst of large moves lifts fast above slow."""
    strat = MultiLevelSkewStrategy(
        enable_sigma_adaptive=True,
        sigma_fast_halflife_ms=1_000,
        sigma_slow_halflife_ms=30_000,
    )
    mid = 100.0
    # Warm up slow on small moves
    for i in range(1, 1001):
        mid += 0.1 if i % 2 else -0.1
        strat._update_sigma(ts=i * 100, mid=mid)
    m_calm = strat._sigma_regime_mult()
    # Now pound fast EWMA with 5-tick moves
    base_ts = 1001 * 100
    for i in range(1, 41):
        mid += 0.5 if i % 2 else -0.5
        strat._update_sigma(ts=base_ts + i * 100, mid=mid)
    m_burst = strat._sigma_regime_mult()
    assert m_burst > 5 * m_calm
    assert m_burst <= strat.sigma_regime_max


def test_p53_sigma_mult_is_clamped():
    strat = MultiLevelSkewStrategy(
        enable_sigma_adaptive=True,
        sigma_regime_min=0.5,
        sigma_regime_max=2.0,
    )
    strat._sigma_fast_sq = 100.0
    strat._sigma_slow_sq = 1.0
    assert strat._sigma_regime_mult() == 2.0
    strat._sigma_fast_sq = 1.0
    strat._sigma_slow_sq = 100.0
    assert strat._sigma_regime_mult() == 0.5


def test_p53_sigma_skips_sample_when_mid_unchanged():
    strat = MultiLevelSkewStrategy(enable_sigma_adaptive=True)
    strat._update_sigma(ts=1_000, mid=100.0)
    strat._update_sigma(ts=2_000, mid=100.0)
    assert strat._sigma_fast_sq == 0.0
    assert strat._sigma_slow_sq == 0.0


def test_p53_skew_scales_with_sigma_regime_when_long():
    """Same inv, same coef — higher σ regime → larger skew (down-shift when long).

    Use a wide book so the down-shifted ask still stays above bid; otherwise
    the strategy (correctly) refuses to place a crossing ask.
    """
    sim = MakerSimulator(latency_ms=0.0, fee_rate_bps=-0.5, contract_size=0.01)
    sim.current_ts = 0
    sim.on_book_event(BookEvent(
        ts=0, seq=0, action=SNAPSHOT,
        bids=[(100.0, 50.0, 5)],
        asks=[(100.6, 50.0, 5)],  # 6-tick spread
    ))
    sim.inventory = 10.0
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1,
        skew_coef_ticks=0.1, max_skew_ticks=50.0,
        inside_threshold_ticks=99,  # disable inside-spread
        requote_ms=0, fair_move_threshold_ticks=0.0,
        enable_sigma_adaptive=True,
        sigma_regime_min=0.25, sigma_regime_max=8.0,
    )
    # Force regime = 4×
    strat._sigma_fast_sq = 4.0
    strat._sigma_slow_sq = 1.0
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    # inv=10, coef=0.1 → linear skew=1 tick; ×4 regime → 4 ticks shift.
    # base_half = (100.6-100.0)/2 = 0.3; center = 100.3 - 0.4 = 99.9
    # bid = 99.9 - 0.3 = 99.6; ask = 99.9 + 0.3 = 100.2
    assert bids[0].price == pytest.approx(99.6)
    assert asks[0].price == pytest.approx(100.2)


def test_p53_rejects_bad_params():
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(sigma_fast_halflife_ms=0)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(
            sigma_fast_halflife_ms=10_000, sigma_slow_halflife_ms=5_000,
        )
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(sigma_regime_min=0)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(sigma_regime_min=2.0, sigma_regime_max=1.0)


# ---- Phase 5.4: toxicity filter ----

def test_p54_toxicity_disabled_by_default():
    strat = MultiLevelSkewStrategy()
    assert strat.enable_toxicity is False
    # No-op on_trade should not move state
    strat.on_trade(TradeEvent(ts=0, side="buy", price=100.0, size=10.0))
    assert strat._tox_signed == 0.0
    assert strat._tox_abs == 0.0


def test_p54_toxicity_score_is_zero_at_init():
    strat = MultiLevelSkewStrategy(enable_toxicity=True)
    assert strat._toxicity_score() == 0.0


def test_p54_toxicity_score_positive_on_buy_flow():
    strat = MultiLevelSkewStrategy(enable_toxicity=True, toxicity_halflife_ms=30_000)
    for i in range(5):
        strat.on_trade(TradeEvent(ts=i * 100, side="buy", price=100.0, size=5.0))
    # All same-sign → score → +1
    assert strat._toxicity_score() == pytest.approx(1.0)


def test_p54_toxicity_score_negative_on_sell_flow():
    strat = MultiLevelSkewStrategy(enable_toxicity=True, toxicity_halflife_ms=30_000)
    for i in range(5):
        strat.on_trade(TradeEvent(ts=i * 100, side="sell", price=100.0, size=5.0))
    assert strat._toxicity_score() == pytest.approx(-1.0)


def test_p54_toxicity_score_mixed_flow_scales_with_imbalance():
    strat = MultiLevelSkewStrategy(enable_toxicity=True, toxicity_halflife_ms=30_000)
    # 3 buys of size 10, 1 sell of size 10 at same ts → signed=+20, abs=40 → +0.5
    for _ in range(3):
        strat.on_trade(TradeEvent(ts=0, side="buy", price=100.0, size=10.0))
    strat.on_trade(TradeEvent(ts=0, side="sell", price=100.0, size=10.0))
    assert strat._toxicity_score() == pytest.approx(0.5)


def test_p54_toxicity_score_decays_over_time():
    strat = MultiLevelSkewStrategy(enable_toxicity=True, toxicity_halflife_ms=1_000)
    strat.on_trade(TradeEvent(ts=0, side="buy", price=100.0, size=10.0))
    # After one halflife of silence, signed and abs both halve → ratio preserved.
    # So to see decay towards 0 we need new opposing flow. Send opposing trade
    # at ts=1000 (one halflife later): signed goes 10→5 via decay, then 5-10=-5;
    # abs goes 10→5 via decay, then 5+10=15; score = -5/15 ≈ -0.333.
    strat.on_trade(TradeEvent(ts=1000, side="sell", price=100.0, size=10.0))
    assert strat._toxicity_score() == pytest.approx(-1.0 / 3.0, abs=1e-6)


def test_p54_toxicity_widens_ask_on_heavy_buy_flow():
    """Sustained taker-buy pressure → asks should sit 5 ticks higher."""
    sim = MakerSimulator(latency_ms=0.0, fee_rate_bps=-0.5, contract_size=0.01)
    sim.current_ts = 0
    sim.on_book_event(BookEvent(
        ts=0, seq=0, action=SNAPSHOT,
        bids=[(100.0, 50.0, 5)],
        asks=[(100.1, 50.0, 5)],
    ))
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1,
        skew_coef_ticks=0.0,
        inside_threshold_ticks=99,
        requote_ms=0, fair_move_threshold_ticks=0.0,
        enable_toxicity=True,
        toxicity_threshold=0.5,
        toxicity_widen_ticks=5.0,
        toxicity_halflife_ms=30_000,
    )
    # Feed heavy buy flow
    for i in range(10):
        strat.on_trade(TradeEvent(ts=i * 10, side="buy", price=100.1, size=5.0))
    strat.on_event(100, sim)
    sim.step_to(100)
    bids, asks = _alive_orders_sorted(sim)
    # Bid unshifted at 100.0; ask widened 5 ticks from 100.1 → 100.6
    assert bids[0].price == pytest.approx(100.0)
    assert asks[0].price == pytest.approx(100.6)


def test_p54_toxicity_widens_bid_on_heavy_sell_flow():
    sim = MakerSimulator(latency_ms=0.0, fee_rate_bps=-0.5, contract_size=0.01)
    sim.current_ts = 0
    sim.on_book_event(BookEvent(
        ts=0, seq=0, action=SNAPSHOT,
        bids=[(100.0, 50.0, 5)],
        asks=[(100.1, 50.0, 5)],
    ))
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1,
        skew_coef_ticks=0.0,
        inside_threshold_ticks=99,
        requote_ms=0, fair_move_threshold_ticks=0.0,
        enable_toxicity=True,
        toxicity_threshold=0.5,
        toxicity_widen_ticks=5.0,
        toxicity_halflife_ms=30_000,
    )
    for i in range(10):
        strat.on_trade(TradeEvent(ts=i * 10, side="sell", price=100.0, size=5.0))
    strat.on_event(100, sim)
    sim.step_to(100)
    bids, asks = _alive_orders_sorted(sim)
    # Bid widened 5 ticks from 100.0 → 99.5; ask unshifted at 100.1
    assert bids[0].price == pytest.approx(99.5)
    assert asks[0].price == pytest.approx(100.1)


def test_p54_toxicity_no_widen_below_threshold():
    """Mixed flow below threshold should not widen either side."""
    sim = MakerSimulator(latency_ms=0.0, fee_rate_bps=-0.5, contract_size=0.01)
    sim.current_ts = 0
    sim.on_book_event(BookEvent(
        ts=0, seq=0, action=SNAPSHOT,
        bids=[(100.0, 50.0, 5)],
        asks=[(100.1, 50.0, 5)],
    ))
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1,
        skew_coef_ticks=0.0,
        inside_threshold_ticks=99,
        requote_ms=0, fair_move_threshold_ticks=0.0,
        enable_toxicity=True,
        toxicity_threshold=0.5,
        toxicity_widen_ticks=5.0,
    )
    # 3 buys vs 2 sells at same ts → score = 1/5 = 0.2 < threshold 0.5
    for _ in range(3):
        strat.on_trade(TradeEvent(ts=0, side="buy", price=100.05, size=5.0))
    for _ in range(2):
        strat.on_trade(TradeEvent(ts=0, side="sell", price=100.05, size=5.0))
    strat.on_event(100, sim)
    sim.step_to(100)
    bids, asks = _alive_orders_sorted(sim)
    assert bids[0].price == pytest.approx(100.0)
    assert asks[0].price == pytest.approx(100.1)


def test_p54_toxicity_rejects_bad_params():
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(toxicity_halflife_ms=0)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(toxicity_threshold=-0.1)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(toxicity_threshold=1.5)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(toxicity_widen_ticks=-1.0)


# ---- Phase 5.5: daily loss stop ----

def test_p55_daily_stop_disabled_by_default():
    strat = MultiLevelSkewStrategy()
    assert strat.enable_daily_stop is False
    assert strat._halted is False


def test_p55_daily_stop_does_not_trigger_when_profitable():
    sim = _make_sim()
    sim.cash = 5_000.0  # already up $5k
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, skew_coef_ticks=0.0,
        inside_threshold_ticks=99, requote_ms=0, fair_move_threshold_ticks=0.0,
        enable_daily_stop=True, daily_stop_usdt=15_000.0,
    )
    strat.on_event(0, sim)
    assert strat._halted is False
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 1 and len(asks) == 1


def test_p55_daily_stop_halts_and_flattens_when_pnl_breaches():
    """Cash of -20k + no inventory → pnl = -20k < -15k stop → halt, no quotes."""
    sim = _make_sim()
    sim.cash = -20_000.0
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, skew_coef_ticks=0.0,
        inside_threshold_ticks=99, requote_ms=0, fair_move_threshold_ticks=0.0,
        enable_daily_stop=True, daily_stop_usdt=15_000.0,
    )
    strat.on_event(0, sim)
    assert strat._halted is True
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 0 and len(asks) == 0


def test_p55_daily_stop_flattens_long_inventory_at_best_bid():
    """Long inventory + PnL below stop → flatten at best_bid with taker fee."""
    sim = _make_sim()
    # Setup: inventory=+100, cash so that mtm @ mid 100.05 is -16k
    # cash + 100 * 100.05 * 0.01 = -16_000 → cash = -16_000 - 100.05 = -16_100.05
    sim.inventory = 100.0
    sim.cash = -16_100.05
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, skew_coef_ticks=0.0,
        inside_threshold_ticks=99, requote_ms=0, fair_move_threshold_ticks=0.0,
        enable_daily_stop=True, daily_stop_usdt=15_000.0,
        daily_stop_taker_fee_bps=2.0,
    )
    strat.on_event(0, sim)
    # Post-flatten: inventory should be 0
    assert sim.inventory == 0.0
    assert strat._halted is True
    # Realized cash after flattening 100 @ best_bid 100.0 with contract 0.01:
    #   close proceeds = 100 * 100.0 * 0.01 = 100
    #   fee = |100| * 100.0 * 0.01 * 0.0002 = 0.02
    #   new cash = -16_100.05 + 100 - 0.02 = -16_000.07
    assert sim.cash == pytest.approx(-16_000.07)


def test_p55_daily_stop_flattens_short_inventory_at_best_ask():
    sim = _make_sim()
    sim.inventory = -100.0
    # mtm @ mid 100.05 = cash + (-100) * 100.05 * 0.01 = cash - 100.05
    # Want mtm = -16k → cash = -16_000 + 100.05 = -15_899.95
    sim.cash = -15_899.95
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, skew_coef_ticks=0.0,
        inside_threshold_ticks=99, requote_ms=0, fair_move_threshold_ticks=0.0,
        enable_daily_stop=True, daily_stop_usdt=15_000.0,
        daily_stop_taker_fee_bps=2.0,
    )
    strat.on_event(0, sim)
    assert sim.inventory == 0.0
    assert strat._halted is True
    # Flatten short 100 @ best_ask 100.1:
    #   close proceeds = -100 * 100.1 * 0.01 = -100.1 (we paid)
    #   fee = 100 * 100.1 * 0.01 * 0.0002 = 0.02002
    #   new cash = -15_899.95 + (-100.1) - 0.02002 = -16_000.07
    assert sim.cash == pytest.approx(-16_000.07002, abs=1e-4)


def test_p55_daily_stop_stays_halted_after_trigger():
    """Once halted, subsequent on_event calls are no-ops even if PnL recovers."""
    sim = _make_sim()
    sim.cash = -20_000.0
    strat = MultiLevelSkewStrategy(
        base_size=1.0, n_levels=1, skew_coef_ticks=0.0,
        inside_threshold_ticks=99, requote_ms=0, fair_move_threshold_ticks=0.0,
        enable_daily_stop=True, daily_stop_usdt=15_000.0,
    )
    strat.on_event(0, sim)
    assert strat._halted is True
    # Artificially recover cash above stop — strategy must stay halted
    sim.cash = 50_000.0
    strat.on_event(1000, sim)
    sim.step_to(1000)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 0 and len(asks) == 0


def test_p55_daily_stop_rejects_bad_params():
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(daily_stop_usdt=0)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(daily_stop_usdt=-100)
    with pytest.raises(ValueError):
        MultiLevelSkewStrategy(daily_stop_taker_fee_bps=-1.0)


# ---------- LayeredQuoteStrategy (Phase 6) ----------


def test_layered_size_taper_at_zero_inventory():
    """q=0 → all 5 levels at full base size on both sides."""
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0, q_step=50.0, q_width=50.0,
    )
    bid_sizes = strat._level_sizes(0.0, "bid")
    ask_sizes = strat._level_sizes(0.0, "ask")
    assert bid_sizes == [20.0, 20.0, 20.0, 20.0, 20.0]
    assert ask_sizes == [20.0, 20.0, 20.0, 20.0, 20.0]


def test_layered_size_taper_long_decays_bid_front_first():
    """q=50 → L0 fully gone, L1-L4 still full. Ask side unchanged."""
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0, q_step=50.0, q_width=50.0,
    )
    bid_sizes = strat._level_sizes(50.0, "bid")
    ask_sizes = strat._level_sizes(50.0, "ask")
    assert bid_sizes[0] == pytest.approx(0.0)
    assert bid_sizes[1:] == [20.0, 20.0, 20.0, 20.0]
    assert ask_sizes == [20.0, 20.0, 20.0, 20.0, 20.0]


def test_layered_size_taper_partial_decay_within_window():
    """q=25 → L0 half, L1-L4 full (still at base since q_start_1 = 50)."""
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0, q_step=50.0, q_width=50.0,
    )
    bid_sizes = strat._level_sizes(25.0, "bid")
    assert bid_sizes[0] == pytest.approx(10.0)
    assert bid_sizes[1:] == [20.0, 20.0, 20.0, 20.0]


def test_layered_size_taper_progression_through_levels():
    """Step through q=0/50/100/150/200/250 → exposure peels back level by level."""
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0, q_step=50.0, q_width=50.0,
    )
    expected = {
        0:   [20.0, 20.0, 20.0, 20.0, 20.0],
        50:  [ 0.0, 20.0, 20.0, 20.0, 20.0],
        100: [ 0.0,  0.0, 20.0, 20.0, 20.0],
        150: [ 0.0,  0.0,  0.0, 20.0, 20.0],
        200: [ 0.0,  0.0,  0.0,  0.0, 20.0],
        250: [ 0.0,  0.0,  0.0,  0.0,  0.0],
    }
    for q, exp in expected.items():
        got = strat._level_sizes(float(q), "bid")
        assert got == pytest.approx(exp), f"q={q}: got {got}, expected {exp}"


def test_layered_size_taper_short_decays_ask_symmetric():
    """q=-50 → ask L0 fully gone, bid side unchanged."""
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0, q_step=50.0, q_width=50.0,
    )
    bid_sizes = strat._level_sizes(-50.0, "bid")
    ask_sizes = strat._level_sizes(-50.0, "ask")
    assert bid_sizes == [20.0, 20.0, 20.0, 20.0, 20.0]
    assert ask_sizes[0] == pytest.approx(0.0)
    assert ask_sizes[1:] == [20.0, 20.0, 20.0, 20.0]


def test_layered_taper_natural_zero_beyond_cap():
    """q > n_levels*q_step → taper formula naturally returns all zeros (no hard kill needed)."""
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0, q_step=50.0, q_width=50.0,
    )
    # natural cap = 5 * 50 = 250; q=300 is beyond, taper gives 0 for each level
    bid_sizes = strat._level_sizes(300.0, "bid")
    ask_sizes = strat._level_sizes(300.0, "ask")
    assert bid_sizes == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert ask_sizes == [20.0, 20.0, 20.0, 20.0, 20.0]


def test_layered_quotes_5_levels_at_zero_inventory():
    """Full deployment: 5 bids descending from BBO, 5 asks ascending."""
    sim = _make_sim()
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0, level_spacing_ticks=1.0,
        q_step=50.0, q_width=50.0, requote_ms=0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 5 and len(asks) == 5
    bid_prices = sorted([o.price for o in bids], reverse=True)
    ask_prices = sorted([o.price for o in asks])
    assert bid_prices == pytest.approx([100.0, 99.9, 99.8, 99.7, 99.6])
    assert ask_prices == pytest.approx([100.1, 100.2, 100.3, 100.4, 100.5])
    assert all(o.size == pytest.approx(20.0) for o in bids)
    assert all(o.size == pytest.approx(20.0) for o in asks)


def test_layered_quotes_skip_zero_size_levels():
    """At q=100, L0 + L1 of bid side are 0 → only 3 bids placed, 5 asks."""
    sim = _make_sim()
    sim.inventory = 100.0
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0, level_spacing_ticks=1.0,
        q_step=50.0, q_width=50.0, requote_ms=0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 3
    assert len(asks) == 5
    # The 3 surviving bids are L2, L3, L4 -> prices 99.8 / 99.7 / 99.6
    bid_prices = sorted([o.price for o in bids], reverse=True)
    assert bid_prices == pytest.approx([99.8, 99.7, 99.6])


def test_layered_quotes_no_bids_beyond_natural_cap():
    """q > n_levels*q_step: taper zeroes all bid sizes, only asks placed."""
    sim = _make_sim()
    sim.inventory = 300.0
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0, level_spacing_ticks=1.0,
        q_step=50.0, q_width=50.0, requote_ms=0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 0
    assert len(asks) == 5


def test_layered_spread_anomaly_cancels_all():
    """Spread > spread_filter → cancel all, place nothing."""
    sim = _make_sim()
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0, level_spacing_ticks=1.0,
        q_step=50.0, q_width=50.0, requote_ms=0,
        spread_filter_ticks=10,
    )
    # First, place quotes normally
    strat.on_event(0, sim)
    sim.step_to(0)
    assert len(strat._bid_order_ids) == 5
    # Now widen spread to 20 ticks → should cancel all
    _apply_book_update(
        sim, ts=1, seq=1,
        asks=[(102.0, 50.0, 5), (100.1, 0.0, 0)],
    )
    strat.on_event(1, sim)
    sim.step_to(1)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 0 and len(asks) == 0


def test_layered_respects_requote_timer():
    """Within requote_ms window, on_event is a no-op."""
    sim = _make_sim()
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0, requote_ms=100,
        q_step=50.0, q_width=50.0,
    )
    strat.on_event(0, sim)
    first_ids = list(strat._bid_order_ids)
    # 50ms later — too soon
    strat.on_event(50, sim)
    assert list(strat._bid_order_ids) == first_ids
    # 150ms later — should refresh
    strat.on_event(150, sim)
    assert list(strat._bid_order_ids) != first_ids


def test_layered_custom_base_sizes_per_level():
    """base_sizes overrides uniform base_size, each level decays from its own base."""
    strat = LayeredQuoteStrategy(
        n_levels=5, base_sizes=[20.0, 14.0, 10.0, 7.0, 5.0],
        q_step=50.0, q_width=50.0,
    )
    sizes_q0 = strat._level_sizes(0.0, "bid")
    assert sizes_q0 == [20.0, 14.0, 10.0, 7.0, 5.0]
    sizes_q50 = strat._level_sizes(50.0, "bid")
    assert sizes_q50 == [0.0, 14.0, 10.0, 7.0, 5.0]
    sizes_q100 = strat._level_sizes(100.0, "bid")
    assert sizes_q100 == [0.0, 0.0, 10.0, 7.0, 5.0]


def test_layered_rejects_bad_params():
    with pytest.raises(ValueError):
        LayeredQuoteStrategy(n_levels=0)
    with pytest.raises(ValueError):
        LayeredQuoteStrategy(base_size=0)
    with pytest.raises(ValueError):
        LayeredQuoteStrategy(base_size=-1)
    with pytest.raises(ValueError):
        LayeredQuoteStrategy(q_step=0)
    with pytest.raises(ValueError):
        LayeredQuoteStrategy(q_width=0)
    with pytest.raises(ValueError):
        LayeredQuoteStrategy(level_spacing_ticks=0)
    with pytest.raises(ValueError):
        LayeredQuoteStrategy(spread_filter_ticks=0)
    # base_sizes length mismatch
    with pytest.raises(ValueError):
        LayeredQuoteStrategy(n_levels=5, base_sizes=[20.0, 20.0])
    # base_sizes negative entry
    with pytest.raises(ValueError):
        LayeredQuoteStrategy(n_levels=3, base_sizes=[20.0, -1.0, 20.0])
    with pytest.raises(ValueError):
        LayeredQuoteStrategy(fill_halflife_ms=0)
    with pytest.raises(ValueError):
        LayeredQuoteStrategy(max_retreat_ticks=-1)
    with pytest.raises(ValueError):
        LayeredQuoteStrategy(max_front_amp=0.5)


# ---------- LayeredQuoteStrategy — fill rate + retreat/amp ----------


def test_layered_fill_rate_zero_at_start():
    """Before any fills, both EWMA fill rates are 0."""
    strat = LayeredQuoteStrategy(n_levels=5, base_size=20.0)
    assert strat._bid_fill_ewma == 0.0
    assert strat._ask_fill_ewma == 0.0


def test_layered_fill_rate_updates_on_bid_fill():
    """Positive inventory delta → bid EWMA rises, ask EWMA decays."""
    strat = LayeredQuoteStrategy(n_levels=5, base_size=20.0, fill_halflife_ms=1000)
    strat._update_fill_rate(0, 0.0)       # initialise
    strat._update_fill_rate(1000, 20.0)   # +20 inventory = bid fill
    assert strat._bid_fill_ewma > 0.0
    assert strat._ask_fill_ewma == 0.0


def test_layered_fill_rate_updates_on_ask_fill():
    """Negative inventory delta → ask EWMA rises, bid EWMA decays."""
    strat = LayeredQuoteStrategy(n_levels=5, base_size=20.0, fill_halflife_ms=1000)
    strat._update_fill_rate(0, 0.0)
    strat._update_fill_rate(1000, -20.0)  # -20 = ask fill
    assert strat._ask_fill_ewma > 0.0
    assert strat._bid_fill_ewma == 0.0


def test_layered_retreat_signal_zero_at_rest():
    """With no fills and zero inventory, all signals are 0 and amp is 1."""
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0,
        max_retreat_ticks=5.0, max_front_amp=3.0,
    )
    bid_ret, bid_amp, ask_ret, ask_amp = strat._retreat_amp_signal(0.0)
    assert bid_ret == pytest.approx(0.0)
    assert ask_ret == pytest.approx(0.0)
    assert bid_amp == pytest.approx(1.0)
    assert ask_amp == pytest.approx(1.0)


def test_layered_retreat_signal_full_at_natural_cap():
    """At inv = n_levels * q_step, bid signal maxes out (q_ratio=1).

    Reversed-amp design: accumulation side L0 is damped (< 1), not amplified.
    damp = 1 / (1 + (max_front_amp - 1) * signal) = 1 / (1 + 2*1) = 1/3.
    """
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0, q_step=50.0,
        max_retreat_ticks=5.0, max_front_amp=3.0,
    )
    bid_ret, bid_damp, ask_ret, ask_damp = strat._retreat_amp_signal(250.0)
    assert bid_ret   == pytest.approx(5.0)          # full retreat on bid (accumulating side)
    assert bid_damp  == pytest.approx(1.0 / 3.0)   # bid L0 shrinks to 1/3 when long
    assert ask_ret   == pytest.approx(0.0)          # ask not retreating (not short)
    assert ask_damp  == pytest.approx(1.0)          # ask L0 unchanged (not short)


def test_layered_retreat_shifts_bid_positions():
    """With full bid-signal, bid prices shift back by max_retreat_ticks ticks."""
    sim = _make_sim()
    sim.inventory = 250.0   # at natural cap → full signal
    strat = LayeredQuoteStrategy(
        n_levels=3, base_size=20.0, level_spacing_ticks=1.0,
        q_step=50.0, q_width=50.0,
        max_retreat_ticks=5.0, max_front_amp=1.0,
        requote_ms=0,
    )
    # No fill history → signal purely from q_ratio=1
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    # bid sizes are 0 at inv=250 (beyond taper natural zero of 5*50=250 for 5-level,
    # but here n_levels=3 so natural zero = 3*50=150 < 250 → all bid sizes 0)
    assert len(bids) == 0   # taper has zeroed bids (inv=250 > 3*50=150)
    assert len(asks) == 3   # asks unaffected


def test_layered_damp_reduces_bid_l0_when_long():
    """With partial long position, bid L0 size < base (damped), deeper levels unchanged.

    inv=125 = n_levels*q_step/2 → bid_signal=0.5, max_front_amp=3.
    bid_damp = 1 / (1 + (3-1)*0.5) = 1/2 → bid L0 = 20 * 0.5 = 10.
    ask L0 is unchanged (not short).
    """
    sim = _make_sim()
    sim.inventory = 125.0   # = n_levels*q_step/2 = 250/2 → bid_signal=0.5
    strat = LayeredQuoteStrategy(
        n_levels=5, base_size=20.0, level_spacing_ticks=1.0,
        q_step=50.0, q_width=50.0,
        max_retreat_ticks=0.0, max_front_amp=3.0,
        requote_ms=0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    bid_sizes_sorted = [o.size for o in sorted(bids, key=lambda o: o.price, reverse=True)]
    ask_sizes_sorted = [o.size for o in sorted(asks, key=lambda o: o.price)]
    # L0 bid (100.0) damped: 1/(1 + (3-1)*0.5) = 0.5 → size = 20 * 0.5 = 10
    assert bid_sizes_sorted[0] == pytest.approx(10.0)
    # L1 bid (99.9) untouched
    assert bid_sizes_sorted[1] == pytest.approx(20.0)
    # ask L0 unchanged (not short)
    assert ask_sizes_sorted[0] == pytest.approx(20.0)


def test_layered_fill_rate_disabled_by_default():
    """Default max_retreat_ticks=0 / max_front_amp=1 → no position shift."""
    sim = _make_sim()
    strat = LayeredQuoteStrategy(
        n_levels=3, base_size=20.0, level_spacing_ticks=1.0,
        q_step=50.0, q_width=50.0, requote_ms=0,
    )
    # Prime fill EWMA with heavy bid fills
    strat._bid_fill_ewma = 1000.0
    strat._ask_fill_ewma = 0.0
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    bid_prices = sorted([o.price for o in bids], reverse=True)
    # Should still be at normal BBO positions (no retreat)
    assert bid_prices[0] == pytest.approx(100.0)
    assert all(o.size == pytest.approx(20.0) for o in bids)
    assert all(o.size == pytest.approx(20.0) for o in asks)


# ---------- TrendTakerOverlayStrategy ----------


def _make_deep_trend_sim() -> MakerSimulator:
    sim = MakerSimulator(latency_ms=0.0, fee_rate_bps=-0.5, contract_size=0.01)
    sim.current_ts = 0
    sim.on_book_event(BookEvent(
        ts=0, seq=0, action=SNAPSHOT,
        bids=[
            (100.0, 1000.0, 10),
            (99.9, 1000.0, 10),
            (99.8, 1000.0, 10),
            (99.7, 1000.0, 10),
            (99.6, 1000.0, 10),
        ],
        asks=[
            (100.1, 1000.0, 10),
            (100.2, 1000.0, 10),
            (100.3, 1000.0, 10),
            (100.4, 1000.0, 10),
            (100.5, 1000.0, 10),
        ],
    ))
    return sim


def test_trend_score_detects_up_down_and_range():
    up = TrendTakerOverlayStrategy(
        entry_score=0.2, exit_score=0.1,
        trend_drift_full_ticks=10.0, trend_efficiency_full=0.35,
    )
    up._update_mid_history(0, 100.0)
    up._update_mid_history(1_000, 101.0)
    assert up._price_score() > 0.9
    assert up._regime_score() > 0.5

    down = TrendTakerOverlayStrategy(
        entry_score=0.2, exit_score=0.1,
        trend_drift_full_ticks=10.0, trend_efficiency_full=0.35,
    )
    down._update_mid_history(0, 101.0)
    down._update_mid_history(1_000, 100.0)
    assert down._price_score() < -0.9

    noisy = TrendTakerOverlayStrategy(
        entry_score=0.2, exit_score=0.1,
        trend_drift_full_ticks=10.0, trend_efficiency_full=0.35,
    )
    noisy._update_mid_history(0, 100.0)
    noisy._update_mid_history(1_000, 101.0)
    noisy._update_mid_history(2_000, 100.0)
    assert noisy._price_score() == pytest.approx(0.0)


def test_trend_entry_slice_is_limited_by_liquidity():
    sim = _make_deep_trend_sim()
    strat = TrendTakerOverlayStrategy(
        entry_score=0.2,
        exit_score=0.1,
        max_taker_pos=600.0,
        per_trade_risk_usdt=100_000.0,
        min_slice=1.0,
        stop_min_ticks=10.0,
    )
    size = strat._entry_slice(sim, direction=1, target_abs=600.0, mid=100.05)
    assert size == pytest.approx(50.0)  # min(50, 5% * top5 depth)

    thin = _make_sim()
    thin_size = strat._entry_slice(thin, direction=1, target_abs=600.0, mid=100.05)
    assert thin_size == pytest.approx(2.5)  # 5% of 50 ask contracts


def test_trend_maker_guard_cancels_adverse_side_before_taker_entry():
    sim = _make_deep_trend_sim()
    strat = TrendTakerOverlayStrategy(
        entry_score=0.65,
        exit_score=0.1,
        maker_off_score=0.25,
        maker_resume_score=0.1,
        trend_drift_full_ticks=10.0,
        trend_efficiency_full=0.35,
        signal_window_ms=100,
        maker_requote_ms=0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 1 and len(asks) == 1

    _apply_book_update(
        sim, ts=10, seq=1,
        bids=[
            (99.5, 1000.0, 10),
            (100.0, 0.0, 0),
            (99.9, 0.0, 0),
            (99.8, 0.0, 0),
            (99.7, 0.0, 0),
            (99.6, 0.0, 0),
        ],
        asks=[(99.6, 1000.0, 10), (100.1, 0.0, 0)],
    )
    strat.on_event(10, sim)
    sim.step_to(10)

    bids, asks = _alive_orders_sorted(sim)
    assert bids == []
    assert len(asks) == 1
    assert sim.taker_fills == []
    assert strat._guarded_maker_side == "bid"

    sim.current_ts = 200
    strat.on_event(200, sim)
    sim.step_to(200)
    bids, asks = _alive_orders_sorted(sim)
    assert len(bids) == 1 and len(asks) == 1
    assert strat._guarded_maker_side is None


def test_trend_maker_guard_caps_favorable_side_inventory():
    sim = _make_deep_trend_sim()
    sim.inventory = -1000.0
    strat = TrendTakerOverlayStrategy(
        entry_score=0.65,
        exit_score=0.1,
        maker_off_score=0.25,
        maker_resume_score=0.1,
        maker_guard_favorable_cap=1000.0,
        trend_drift_full_ticks=10.0,
        trend_efficiency_full=0.35,
        maker_requote_ms=0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)

    _apply_book_update(
        sim, ts=10, seq=1,
        bids=[
            (99.5, 1000.0, 10),
            (100.0, 0.0, 0),
            (99.9, 0.0, 0),
            (99.8, 0.0, 0),
            (99.7, 0.0, 0),
            (99.6, 0.0, 0),
        ],
        asks=[(99.6, 1000.0, 10), (100.1, 0.0, 0)],
    )
    strat.on_event(10, sim)
    sim.step_to(10)

    bids, asks = _alive_orders_sorted(sim)
    assert bids == []
    assert asks == []


def test_trend_uptrend_enters_taker_and_cancels_range_maker():
    sim = _make_deep_trend_sim()
    strat = TrendTakerOverlayStrategy(
        entry_score=0.2,
        exit_score=0.1,
        trend_drift_full_ticks=1.0,
        trend_efficiency_full=0.35,
        min_slice=1.0,
        entry_interval_ms=0,
        maker_requote_ms=0,
        per_trade_risk_usdt=100_000.0,
        stop_min_ticks=10.0,
    )
    strat.on_event(0, sim)
    sim.step_to(0)
    assert len([o for o in sim.orders.values() if o.is_alive]) == 2

    strat.on_trade(TradeEvent(ts=10, side="buy", price=101.1, size=1000.0))
    _apply_book_update(
        sim, ts=10, seq=1,
        bids=[(101.0, 1000.0, 10), (100.0, 0.0, 0)],
        asks=[(101.1, 1000.0, 10), (100.1, 0.0, 0)],
    )
    strat.on_event(10, sim)
    sim.step_to(10)

    assert len(sim.taker_fills) == 1
    assert sim.taker_fills[0].side == "buy"
    assert strat.trend_position > 0
    assert [o for o in sim.orders.values() if o.is_alive] == []


def test_trend_downtrend_defensively_sells_against_long_inventory():
    sim = _make_deep_trend_sim()
    sim.inventory = 80.0
    strat = TrendTakerOverlayStrategy(
        entry_score=0.2,
        exit_score=0.1,
        trend_drift_full_ticks=1.0,
        min_slice=1.0,
        entry_interval_ms=0,
        per_trade_risk_usdt=100_000.0,
        stop_min_ticks=10.0,
    )
    strat.on_event(0, sim)
    strat.on_trade(TradeEvent(ts=10, side="sell", price=99.0, size=1000.0))
    _apply_book_update(
        sim, ts=10, seq=1,
        bids=[(99.0, 1000.0, 10), (100.0, 0.0, 0)],
        asks=[(99.1, 1000.0, 10), (100.1, 0.0, 0)],
    )
    strat.on_event(10, sim)
    sim.step_to(10)
    assert len(sim.taker_fills) == 1
    assert sim.taker_fills[0].side == "sell"
    assert sim.inventory < 80.0
    assert strat.trend_position == pytest.approx(0.0)

    sim.current_ts = 100
    strat.on_event(100, sim)
    sim.step_to(100)
    assert [o for o in sim.orders.values() if o.is_alive] == []


def test_trend_exit_on_score_fall_flattens_position():
    sim = _make_deep_trend_sim()
    strat = TrendTakerOverlayStrategy(
        exit_score=0.25,
        exit_interval_ms=0,
        stop_min_ticks=10_000.0,
        trail_min_ticks=10_000.0,
    )
    strat._trend_position = 20.0
    strat._entry_ts = 0
    strat._entry_price = 100.05
    strat._best_price = 100.05
    strat.on_event(1_000, sim)
    sim.step_to(1_000)
    assert strat.trend_position == pytest.approx(0.0)
    assert sim.taker_fills[-1].side == "sell"


def test_trend_stop_exit_sets_cooldown():
    sim = _make_deep_trend_sim()
    strat = TrendTakerOverlayStrategy(
        exit_interval_ms=0,
        stop_min_ticks=1.0,
        trail_min_ticks=10_000.0,
        cooldown_ms=60_000,
    )
    strat._trend_position = 20.0
    strat._entry_ts = 0
    strat._entry_price = 100.5
    strat._best_price = 100.5
    _apply_book_update(
        sim, ts=1_000, seq=1,
        bids=[(99.0, 1000.0, 10), (100.0, 0.0, 0)],
        asks=[(99.1, 1000.0, 10), (100.1, 0.0, 0)],
    )
    strat.on_event(1_000, sim)
    sim.step_to(1_000)
    assert sim.taker_fills[-1].side == "sell"
    assert strat._cooldown_until == 61_000


def test_trend_daily_stop_flattens_real_inventory_not_just_trend_position():
    sim = _make_deep_trend_sim()
    sim.inventory = 120.0
    sim.cash = -200.0
    strat = TrendTakerOverlayStrategy(
        daily_stop_usdt=50.0,
        exit_interval_ms=0,
        min_slice=1.0,
    )

    sim.current_ts = 0
    strat.on_event(0, sim)
    sim.step_to(0)
    assert strat.trend_position == pytest.approx(0.0)
    assert sim.taker_fills[-1].side == "sell"
    assert sim.taker_fills[-1].size == pytest.approx(100.0)
    assert sim.inventory == pytest.approx(20.0)

    sim.current_ts = 1
    strat.on_event(1, sim)
    sim.step_to(1)
    assert sim.taker_fills[-1].side == "sell"
    assert sim.taker_fills[-1].size == pytest.approx(20.0)
    assert sim.inventory == pytest.approx(0.0)
    assert strat.trend_position == pytest.approx(0.0)


def test_trend_rejects_bad_params():
    with pytest.raises(ValueError):
        TrendTakerOverlayStrategy(signal_window_ms=0)
    with pytest.raises(ValueError):
        TrendTakerOverlayStrategy(flow_halflife_ms=0)
    with pytest.raises(ValueError):
        TrendTakerOverlayStrategy(entry_score=0.2, exit_score=0.3)
    with pytest.raises(ValueError):
        TrendTakerOverlayStrategy(maker_off_score=0.1, maker_resume_score=0.1)
    with pytest.raises(ValueError):
        TrendTakerOverlayStrategy(maker_guard_favorable_cap=0)
    with pytest.raises(ValueError):
        TrendTakerOverlayStrategy(max_taker_pos=0)
    with pytest.raises(ValueError):
        TrendTakerOverlayStrategy(per_trade_risk_usdt=0)
    with pytest.raises(ValueError):
        TrendTakerOverlayStrategy(taker_fee_bps=-1)
