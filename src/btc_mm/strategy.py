"""Maker strategy callbacks."""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque

from btc_mm.simulator import MakerSimulator, TradeEvent


class Strategy(ABC):
    @abstractmethod
    def on_event(self, ts: int, sim: MakerSimulator) -> None:
        """Called after each market event. May place / cancel orders via sim."""

    def on_trade(self, trade: TradeEvent) -> None:
        """Called after each taker trade, before on_event. Default no-op."""
        return


class MidPriceStrategy(Strategy):
    """Phase 2 baseline: quote at current best bid / best ask, fixed size,
    re-quote every `requote_ms`. No inventory management, no signal.

    Expected to barely break even in low-latency regime (rebate ~ adverse),
    lose money in retail. Its job is to sanity-check the simulator and give
    Phase 3+ a baseline to beat.
    """

    def __init__(self, size: float = 1.0, requote_ms: int = 100) -> None:
        self.size = size
        self.requote_ms = requote_ms
        self._last_quote_ts = -1_000_000_000
        self._bid_id: int | None = None
        self._ask_id: int | None = None

    def on_event(self, ts: int, sim: MakerSimulator) -> None:
        if ts - self._last_quote_ts < self.requote_ms:
            return
        bb, ba = sim.book.best_bid, sim.book.best_ask
        if bb is None or ba is None:
            return
        if self._bid_id is not None:
            sim.cancel(self._bid_id)
        if self._ask_id is not None:
            sim.cancel(self._ask_id)
        self._bid_id = sim.place("bid", bb, self.size)
        self._ask_id = sim.place("ask", ba, self.size)
        self._last_quote_ts = ts


Quote = tuple[float, float] | None  # (price, size); None = don't quote this side


class MicropriceEventDrivenStrategy(Strategy):
    """Phase 3: microprice fair value + event-driven requote.

    Requotes when either:
      1. Best bid or best ask level changes (BBO shift), or
      2. Microprice moves by >= fair_move_threshold_ticks

    Pauses (cancels both sides, does not re-quote) when spread > spread_filter_ticks,
    resumes when spread normalizes.

    Leverages colo latency: reacts in ms to market events, not on a timer.
    Tunable knobs for turnover × Sharpe sweeps:
      - size
      - fair_move_threshold_ticks
      - spread_filter_ticks

    Subclasses override `_decide_quotes()` to add inventory skew (Phase 4) etc.
    """

    def __init__(
        self,
        size: float = 1.0,
        fair_move_threshold_ticks: float = 0.3,
        spread_filter_ticks: int = 3,
        tick_size: float = 0.1,
    ) -> None:
        self.size = size
        self.fair_thresh = fair_move_threshold_ticks * tick_size
        self.spread_filter = spread_filter_ticks * tick_size
        self._bid_id: int | None = None
        self._ask_id: int | None = None
        self._last_bb: float | None = None
        self._last_ba: float | None = None
        self._last_fair: float | None = None

    def _decide_quotes(self, sim: MakerSimulator) -> tuple[Quote, Quote]:
        """Return ((bid_price, bid_size), (ask_price, ask_size)).
        Either side can be None to skip quoting that side.
        Phase 3: always quote both at BBO with fixed size.
        """
        bb, ba = sim.book.best_bid, sim.book.best_ask
        return (bb, self.size), (ba, self.size)

    def on_event(self, ts: int, sim: MakerSimulator) -> None:
        bb, ba = sim.book.best_bid, sim.book.best_ask
        if bb is None or ba is None:
            return
        spread = ba - bb

        # Spread too wide: cancel both sides and pause until it normalizes.
        if spread > self.spread_filter:
            if self._bid_id is not None:
                sim.cancel(self._bid_id)
                self._bid_id = None
            if self._ask_id is not None:
                sim.cancel(self._ask_id)
                self._ask_id = None
            self._last_bb = self._last_ba = self._last_fair = None
            return

        fair = sim.book.microprice()
        if fair is None:
            return

        bbo_shifted = (bb != self._last_bb) or (ba != self._last_ba)
        fair_moved = (
            self._last_fair is None
            or abs(fair - self._last_fair) >= self.fair_thresh
        )
        if not (bbo_shifted or fair_moved):
            return

        if self._bid_id is not None:
            sim.cancel(self._bid_id)
        if self._ask_id is not None:
            sim.cancel(self._ask_id)
        self._bid_id = self._ask_id = None

        bid_quote, ask_quote = self._decide_quotes(sim)
        if bid_quote is not None and bid_quote[1] > 0:
            self._bid_id = sim.place("bid", bid_quote[0], bid_quote[1])
        if ask_quote is not None and ask_quote[1] > 0:
            self._ask_id = sim.place("ask", ask_quote[0], ask_quote[1])

        self._last_bb, self._last_ba = bb, ba
        self._last_fair = fair


class InventoryAwareStrategy(MicropriceEventDrivenStrategy):
    """Phase 4: Phase 3 + inventory management via MAX_POS + optional skew.

    Two skew modes:
      - "hard"  : full size until |inv| >= max_position, then suppress that
                  side entirely. Pure risk cap, no active mean reversion.
      - "linear": fraction of full size linearly decays as |inv| approaches
                  max_position (reaches 0 at the cap). Adds a mean-reverting
                  force on inventory. Works when markets revert; HURTS in
                  strong trending regimes.

    Default is "hard" because it preserves Phase 3 alpha inside the cap and
    only kicks in for tail risk.

    Tunable knobs:
      - max_position_contracts
      - skew_mode ("hard" | "linear")
    """

    def __init__(
        self,
        size: float = 1.0,
        max_position_contracts: float = 10.0,
        skew_mode: str = "hard",
        fair_move_threshold_ticks: float = 0.1,
        spread_filter_ticks: int = 3,
        tick_size: float = 0.1,
    ) -> None:
        super().__init__(
            size=size,
            fair_move_threshold_ticks=fair_move_threshold_ticks,
            spread_filter_ticks=spread_filter_ticks,
            tick_size=tick_size,
        )
        if max_position_contracts <= 0:
            raise ValueError(f"max_position_contracts must be > 0, got {max_position_contracts}")
        if skew_mode not in ("hard", "linear"):
            raise ValueError(f"skew_mode must be 'hard' or 'linear', got {skew_mode!r}")
        self.max_position = float(max_position_contracts)
        self.skew_mode = skew_mode

    def _decide_quotes(self, sim: MakerSimulator) -> tuple[Quote, Quote]:
        bb, ba = sim.book.best_bid, sim.book.best_ask
        inv = sim.inventory

        if self.skew_mode == "hard":
            bid_size = self.size if inv < self.max_position else 0.0
            ask_size = self.size if inv > -self.max_position else 0.0
        else:  # "linear"
            long_amount = max(0.0, inv)
            short_amount = max(0.0, -inv)
            bid_size = self.size * max(0.0, 1.0 - long_amount / self.max_position)
            ask_size = self.size * max(0.0, 1.0 - short_amount / self.max_position)

        bid_quote = (bb, bid_size) if bid_size > 0 else None
        ask_quote = (ba, ask_size) if ask_size > 0 else None
        return bid_quote, ask_quote


class DrawdownStopStrategy(MicropriceEventDrivenStrategy):
    """Phase 4 v2: microprice event-driven + PnL-drawdown stop.

    Rationale (from multi-hour sampling, 2026-04-19):
      Hard inventory cap is harmful because inventory drift IS a signal.
      Instead, monitor running PnL drawdown from peak:
        - drawdown > trigger_usdt → pause (stop placing new quotes)
        - drawdown < resume_usdt  → resume
      While paused, existing orders are cancelled via base class flow;
      current inventory is NOT actively closed (let it drift toward peak).

    Tunable knobs:
      - trigger_drawdown_usdt  : enter pause when mtm drops this far from peak
      - resume_drawdown_usdt   : exit pause when drawdown recovers below this
      (resume < trigger gives hysteresis; typical 2:1 ratio)
    """

    def __init__(
        self,
        size: float = 1.0,
        trigger_drawdown_usdt: float = 50.0,
        resume_drawdown_usdt: float = 25.0,
        fair_move_threshold_ticks: float = 0.1,
        spread_filter_ticks: int = 3,
        tick_size: float = 0.1,
    ) -> None:
        super().__init__(
            size=size,
            fair_move_threshold_ticks=fair_move_threshold_ticks,
            spread_filter_ticks=spread_filter_ticks,
            tick_size=tick_size,
        )
        if trigger_drawdown_usdt <= 0:
            raise ValueError(f"trigger_drawdown_usdt must be > 0, got {trigger_drawdown_usdt}")
        if resume_drawdown_usdt < 0 or resume_drawdown_usdt >= trigger_drawdown_usdt:
            raise ValueError("resume must be in [0, trigger)")
        self.trigger_dd = float(trigger_drawdown_usdt)
        self.resume_dd = float(resume_drawdown_usdt)
        self._peak_mtm: float = 0.0
        self._paused: bool = False

    def _decide_quotes(self, sim: MakerSimulator) -> tuple[Quote, Quote]:
        mid = sim.book.mid
        if mid is None:
            return None, None
        mtm = sim.mark_to_market(mid)
        if mtm is None:
            return None, None

        if mtm > self._peak_mtm:
            self._peak_mtm = mtm
        drawdown = self._peak_mtm - mtm

        # Hysteresis: only flip state when crossing the relevant threshold
        if not self._paused and drawdown >= self.trigger_dd:
            self._paused = True
        elif self._paused and drawdown <= self.resume_dd:
            self._paused = False

        if self._paused:
            return None, None

        bb, ba = sim.book.best_bid, sim.book.best_ask
        return (bb, self.size), (ba, self.size)


class MultiLevelSkewStrategy(Strategy):
    """Phase 5.0 MVP: continuous inventory skew + inside-spread + multi-level quoting.

    Rationale (from §18 of setup-log, post P4v2 debacle):
      - Binary pause/cap is harmful: P4 hard lost 0/8 windows (-$515),
        P4v2 dd-stop lost catastrophically in D11/D25 (pause w/o unwind).
      - "Join BBO + risk switch" framework has no edge; need to change
        the pricing mechanism itself.

    Three structural changes from P4v2:
      1. **Continuous skew pricing** (linear-in-inv, AS-lite):
         r(inv) = mid - skew_coef * inv * tick, clamped at |max_skew_ticks|.
         Replaces binary cap/pause. Inventory becomes continuous price signal.
      2. **Inside-spread improvement** when market spread >= threshold:
         quote at (bb+tick, ba-tick) instead of (bb, ba). Grabs queue-front
         position in wide-spread regimes (30%+ of time on OKX BTC-SWAP).
      3. **Multi-level layered quoting** (pyramidal sizes):
         n_levels quotes on each side, spaced by level_spacing_ticks, sizes
         scaling by size_multiplier^i. Diffuses fill risk across prices.

    NOT implemented (deferred to Phase 5.1+):
      - σ-adaptive skew (full Avellaneda-Stoikov): γ·σ²·inv
      - OFI / Hawkes signal as fair-value bias
      - Queue-reactive cancellation (watch for big cancels ahead of us)
      - Vol-guard to disable inside-spread during spikes

    Tunable knobs (priority for sweep):
      - skew_coef_ticks      : inventory skew strength (0.1 - 0.5 ticks/contract)
      - n_levels             : 1 (baseline-like) / 3 / 5
      - inside_threshold     : 2 / 3 ticks (when to improve vs join)
      - size_multiplier      : 1.0 (flat) / 1.5 (pyramid) / 2.0 (aggressive pyramid)

    Interface note:
      Does NOT use the `_decide_quotes` hook from MicropriceEventDrivenStrategy
      because we place multiple orders per side. Instead implements `on_event`
      directly and manages lists of order ids.
    """

    def __init__(
        self,
        base_size: float = 1.0,
        # Inventory skew (near-linear; max only as far cap for safety)
        skew_coef_ticks: float = 0.1,
        max_skew_ticks: float = 50.0,
        # Inventory control (NEW in 5.0b)
        max_pos_soft_contracts: float = 15.0,   # size taper starts
        max_pos_hard_contracts: float = 25.0,   # that side shuts off
        # Inside-spread improvement
        inside_threshold_ticks: int = 3,
        inside_depth_ticks: int = 1,
        # Multi-level layered quoting
        n_levels: int = 1,
        level_spacing_ticks: float = 1.0,
        size_multiplier: float = 1.5,
        # Requote gating (avoid thrashing queue position)
        requote_ms: int = 50,
        fair_move_threshold_ticks: float = 0.3,
        spread_filter_ticks: int = 10,
        # OFI signal (NEW in Phase 5.1, off by default for backward-compat)
        enable_ofi: bool = False,
        ofi_window_ms: int = 1000,
        ofi_bias_coef_ticks: float = 0.3,
        ofi_taper_relief: float = 0.5,
        # σ-adaptive skew (Phase 5.3 / full AS). When on, skew is
        # multiplied by fast/slow mid-vol ratio so it grows on trending
        # regimes and shrinks when calm. See _update_sigma.
        enable_sigma_adaptive: bool = False,
        sigma_fast_halflife_ms: int = 60_000,
        sigma_slow_halflife_ms: int = 900_000,
        sigma_regime_min: float = 0.25,
        sigma_regime_max: float = 8.0,
        # Toxicity filter (Phase 5.4). EWMA of signed taker volume; when
        # |tox| exceeds threshold, widen the adverse side by N ticks so we
        # step back from informed flow without pulling the quote.
        enable_toxicity: bool = False,
        toxicity_halflife_ms: int = 30_000,
        toxicity_threshold: float = 0.5,
        toxicity_widen_ticks: float = 5.0,
        # Daily loss stop (Phase 5.5). Halt quoting and flatten inventory
        # at market when mark-to-market PnL breaches -daily_stop_usdt.
        # Flatten crosses the spread (taker fee), so realized loss is
        # slightly worse than -daily_stop_usdt.
        enable_daily_stop: bool = False,
        daily_stop_usdt: float = 15_000.0,
        daily_stop_taker_fee_bps: float = 2.0,
        # Tick
        tick_size: float = 0.1,
    ) -> None:
        if base_size <= 0:
            raise ValueError(f"base_size must be > 0, got {base_size}")
        if skew_coef_ticks < 0:
            raise ValueError(f"skew_coef_ticks must be >= 0, got {skew_coef_ticks}")
        if max_skew_ticks <= 0:
            raise ValueError(f"max_skew_ticks must be > 0, got {max_skew_ticks}")
        if max_pos_soft_contracts <= 0:
            raise ValueError(
                f"max_pos_soft_contracts must be > 0, got {max_pos_soft_contracts}"
            )
        if max_pos_hard_contracts < max_pos_soft_contracts:
            raise ValueError(
                f"max_pos_hard_contracts ({max_pos_hard_contracts}) must be "
                f">= max_pos_soft_contracts ({max_pos_soft_contracts})"
            )
        if inside_threshold_ticks < 1:
            raise ValueError(
                f"inside_threshold_ticks must be >= 1, got {inside_threshold_ticks}"
            )
        if inside_depth_ticks < 1:
            raise ValueError(
                f"inside_depth_ticks must be >= 1, got {inside_depth_ticks}"
            )
        if n_levels < 1:
            raise ValueError(f"n_levels must be >= 1, got {n_levels}")
        if level_spacing_ticks <= 0:
            raise ValueError(
                f"level_spacing_ticks must be > 0, got {level_spacing_ticks}"
            )
        if size_multiplier <= 0:
            raise ValueError(f"size_multiplier must be > 0, got {size_multiplier}")
        if requote_ms < 0:
            raise ValueError(f"requote_ms must be >= 0, got {requote_ms}")
        if fair_move_threshold_ticks < 0:
            raise ValueError(
                f"fair_move_threshold_ticks must be >= 0, got {fair_move_threshold_ticks}"
            )
        if spread_filter_ticks < 1:
            raise ValueError(
                f"spread_filter_ticks must be >= 1, got {spread_filter_ticks}"
            )
        if ofi_window_ms <= 0:
            raise ValueError(f"ofi_window_ms must be > 0, got {ofi_window_ms}")
        if ofi_bias_coef_ticks < 0:
            raise ValueError(
                f"ofi_bias_coef_ticks must be >= 0, got {ofi_bias_coef_ticks}"
            )
        if not (0.0 <= ofi_taper_relief <= 1.0):
            raise ValueError(
                f"ofi_taper_relief must be in [0, 1], got {ofi_taper_relief}"
            )
        if sigma_fast_halflife_ms <= 0:
            raise ValueError(
                f"sigma_fast_halflife_ms must be > 0, got {sigma_fast_halflife_ms}"
            )
        if sigma_slow_halflife_ms <= sigma_fast_halflife_ms:
            raise ValueError(
                f"sigma_slow_halflife_ms ({sigma_slow_halflife_ms}) must be > "
                f"sigma_fast_halflife_ms ({sigma_fast_halflife_ms})"
            )
        if sigma_regime_min <= 0:
            raise ValueError(
                f"sigma_regime_min must be > 0, got {sigma_regime_min}"
            )
        if sigma_regime_max < sigma_regime_min:
            raise ValueError(
                f"sigma_regime_max ({sigma_regime_max}) must be >= "
                f"sigma_regime_min ({sigma_regime_min})"
            )
        if toxicity_halflife_ms <= 0:
            raise ValueError(
                f"toxicity_halflife_ms must be > 0, got {toxicity_halflife_ms}"
            )
        if not (0.0 <= toxicity_threshold <= 1.0):
            raise ValueError(
                f"toxicity_threshold must be in [0, 1], got {toxicity_threshold}"
            )
        if toxicity_widen_ticks < 0:
            raise ValueError(
                f"toxicity_widen_ticks must be >= 0, got {toxicity_widen_ticks}"
            )
        if daily_stop_usdt <= 0:
            raise ValueError(
                f"daily_stop_usdt must be > 0, got {daily_stop_usdt}"
            )
        if daily_stop_taker_fee_bps < 0:
            raise ValueError(
                f"daily_stop_taker_fee_bps must be >= 0, got {daily_stop_taker_fee_bps}"
            )
        if tick_size <= 0:
            raise ValueError(f"tick_size must be > 0, got {tick_size}")

        self.base_size = float(base_size)
        self.skew_coef_ticks = float(skew_coef_ticks)
        self.max_skew_ticks = float(max_skew_ticks)
        self.max_pos_soft = float(max_pos_soft_contracts)
        self.max_pos_hard = float(max_pos_hard_contracts)
        self.inside_threshold = int(inside_threshold_ticks)
        self.inside_depth = int(inside_depth_ticks)
        self.n_levels = int(n_levels)
        self.level_spacing = float(level_spacing_ticks) * tick_size
        self.size_multiplier = float(size_multiplier)
        self.requote_ms = int(requote_ms)
        self.fair_move_threshold = float(fair_move_threshold_ticks) * tick_size
        self.spread_filter = int(spread_filter_ticks) * tick_size
        self.enable_ofi = bool(enable_ofi)
        self.ofi_window_ms = int(ofi_window_ms)
        self.ofi_bias_coef_ticks = float(ofi_bias_coef_ticks)
        self.ofi_taper_relief = float(ofi_taper_relief)
        self.enable_sigma_adaptive = bool(enable_sigma_adaptive)
        self.sigma_fast_halflife_ms = float(sigma_fast_halflife_ms)
        self.sigma_slow_halflife_ms = float(sigma_slow_halflife_ms)
        self.sigma_regime_min = float(sigma_regime_min)
        self.sigma_regime_max = float(sigma_regime_max)
        self.enable_toxicity = bool(enable_toxicity)
        self.toxicity_halflife_ms = float(toxicity_halflife_ms)
        self.toxicity_threshold = float(toxicity_threshold)
        self.toxicity_widen_ticks = float(toxicity_widen_ticks)
        self.enable_daily_stop = bool(enable_daily_stop)
        self.daily_stop_usdt = float(daily_stop_usdt)
        self.daily_stop_taker_fee = float(daily_stop_taker_fee_bps) / 10_000.0
        self.tick = float(tick_size)

        # State
        self._bid_order_ids: list[int] = []
        self._ask_order_ids: list[int] = []
        self._last_requote_ts: int = -1_000_000_000
        self._last_fair: float | None = None

        # OFI state
        self._prev_bb: float | None = None
        self._prev_ba: float | None = None
        self._prev_bb_sz: float = 0.0
        self._prev_ba_sz: float = 0.0
        self._ofi_events: deque[tuple[int, float]] = deque()
        self._ofi_sum: float = 0.0
        self._ofi_abs_sum: float = 0.0

        # σ-adaptive state
        self._sigma_last_mid: float | None = None
        self._sigma_last_ts: int = -1
        self._sigma_fast_sq: float = 0.0
        self._sigma_slow_sq: float = 0.0

        # Toxicity state: exponentially-decayed running volume totals.
        self._tox_signed: float = 0.0
        self._tox_abs: float = 0.0
        self._tox_last_ts: int = -1

        # Daily-stop state: once halted, no more quoting for the rest of
        # the strategy instance's lifetime (sweeps instantiate per-day).
        self._halted: bool = False

    def _cancel_all(self, sim: MakerSimulator) -> None:
        for oid in self._bid_order_ids:
            sim.cancel(oid)
        for oid in self._ask_order_ids:
            sim.cancel(oid)
        self._bid_order_ids.clear()
        self._ask_order_ids.clear()

    def _clamp_skew_ticks(self, inv: float) -> float:
        raw = self.skew_coef_ticks * inv
        if self.enable_sigma_adaptive:
            raw *= self._sigma_regime_mult()
        return max(-self.max_skew_ticks, min(self.max_skew_ticks, raw))

    def _update_sigma(self, ts: int, mid: float) -> None:
        """Update fast/slow EWMAs of squared per-event mid-returns (in ticks).

        Samples only fire when mid actually moves; a streak of same-mid
        events contributes nothing, and the next move's dt spans back to
        the prior move. Keeps σ insensitive to trivially-repeated BBO."""
        if self._sigma_last_mid is None:
            self._sigma_last_mid = mid
            self._sigma_last_ts = ts
            return
        if mid == self._sigma_last_mid:
            return
        dt_ms = ts - self._sigma_last_ts
        if dt_ms <= 0:
            self._sigma_last_mid = mid
            self._sigma_last_ts = ts
            return
        dmid_ticks = (mid - self._sigma_last_mid) / self.tick
        sample = dmid_ticks * dmid_ticks
        alpha_fast = 1.0 - math.exp(
            -dt_ms * math.log(2.0) / self.sigma_fast_halflife_ms
        )
        alpha_slow = 1.0 - math.exp(
            -dt_ms * math.log(2.0) / self.sigma_slow_halflife_ms
        )
        self._sigma_fast_sq = (
            alpha_fast * sample + (1.0 - alpha_fast) * self._sigma_fast_sq
        )
        self._sigma_slow_sq = (
            alpha_slow * sample + (1.0 - alpha_slow) * self._sigma_slow_sq
        )
        self._sigma_last_mid = mid
        self._sigma_last_ts = ts

    def _sigma_regime_mult(self) -> float:
        """Clamped fast/slow σ² ratio. 1.0 means neutral, >1 trending, <1 calm.

        Returns 1.0 while either EWMA is still effectively zero (warm-up)."""
        if self._sigma_slow_sq < 1e-9 or self._sigma_fast_sq < 1e-9:
            return 1.0
        m = self._sigma_fast_sq / self._sigma_slow_sq
        return max(self.sigma_regime_min, min(self.sigma_regime_max, m))

    def _update_toxicity(self, ts: int, side: str, size: float) -> None:
        """Decay running signed/abs volume totals, then add this trade.

        Signed sign convention: +size for taker buys (lifting asks),
        -size for taker sells (hitting bids)."""
        if self._tox_last_ts >= 0:
            dt_ms = ts - self._tox_last_ts
            if dt_ms > 0:
                decay = math.exp(-dt_ms * math.log(2.0) / self.toxicity_halflife_ms)
                self._tox_signed *= decay
                self._tox_abs *= decay
        signed = size if side == "buy" else -size
        self._tox_signed += signed
        self._tox_abs += size
        self._tox_last_ts = ts

    def _toxicity_score(self) -> float:
        """Signed flow imbalance in [-1, +1]. 0 if no flow yet."""
        if self._tox_abs < 1e-9:
            return 0.0
        return max(-1.0, min(1.0, self._tox_signed / self._tox_abs))

    def on_trade(self, trade: TradeEvent) -> None:
        if self.enable_toxicity:
            self._update_toxicity(trade.ts, trade.side, trade.size)

    def _emergency_flatten(self, sim: MakerSimulator) -> None:
        """Close inventory at opposite BBO (taker), pay taker fee.

        Long → hit best_bid. Short → lift best_ask. Book cash-delta so
        subsequent mark_to_market reflects the realized exit price rather
        than the inventory-weighted mid."""
        if sim.inventory == 0:
            return
        bb = sim.book.best_bid
        ba = sim.book.best_ask
        if bb is None or ba is None:
            return
        exit_px = bb if sim.inventory > 0 else ba
        notional = abs(sim.inventory) * exit_px * sim.contract_size
        sim.cash += sim.inventory * exit_px * sim.contract_size
        sim.cash -= notional * self.daily_stop_taker_fee
        sim.inventory = 0.0

    def _size_scale(self, inv: float, side: str) -> float:
        """Size multiplier in [0, 1] based on inventory.

        Tapers linearly between soft and hard cap, 0 beyond hard cap.
        Bid side caps when long (would accumulate); ask when short.
        """
        signed_inv = inv if side == "bid" else -inv
        if signed_inv <= self.max_pos_soft:
            return 1.0
        if signed_inv >= self.max_pos_hard:
            return 0.0
        span = self.max_pos_hard - self.max_pos_soft
        if span <= 0:
            return 0.0
        return max(0.0, 1.0 - (signed_inv - self.max_pos_soft) / span)

    def _update_ofi(self, ts: int, sim: MakerSimulator) -> None:
        """Maintain rolling-window OFI based on BBO level changes.

        OFI contribution per book-state change (Cont-Kukanov 2014):
          bid side:
            Δbb > 0:  e = +bb_sz_new    (buy pressure added)
            Δbb = 0:  e = +(bb_sz_new - bb_sz_old)
            Δbb < 0:  e = -bb_sz_old    (buy pressure vanished)
          ask side (symmetric):
            Δba < 0:  e = -ba_sz_new    (sell pressure added)
            Δba = 0:  e = -(ba_sz_new - ba_sz_old)
            Δba > 0:  e = +ba_sz_old    (sell pressure vanished)
        """
        bb = sim.book.best_bid
        ba = sim.book.best_ask
        if bb is None or ba is None:
            return
        bb_sz = sim.book.bids[bb][0] if bb in sim.book.bids else 0.0
        ba_sz = sim.book.asks[ba][0] if ba in sim.book.asks else 0.0

        if self._prev_bb is not None:
            # Bid-side contribution
            if bb > self._prev_bb:
                e_bid = +bb_sz
            elif bb == self._prev_bb:
                e_bid = bb_sz - self._prev_bb_sz
            else:
                e_bid = -self._prev_bb_sz
            # Ask-side contribution
            if ba < self._prev_ba:
                e_ask = -ba_sz
            elif ba == self._prev_ba:
                e_ask = -(ba_sz - self._prev_ba_sz)
            else:
                e_ask = +self._prev_ba_sz

            e_total = e_bid + e_ask
            if e_total != 0.0:
                self._ofi_events.append((ts, e_total))
                self._ofi_sum += e_total
                self._ofi_abs_sum += abs(e_total)

        # Expire old window entries
        cutoff = ts - self.ofi_window_ms
        while self._ofi_events and self._ofi_events[0][0] < cutoff:
            _, e_old = self._ofi_events.popleft()
            self._ofi_sum -= e_old
            self._ofi_abs_sum -= abs(e_old)

        self._prev_bb = bb
        self._prev_ba = ba
        self._prev_bb_sz = bb_sz
        self._prev_ba_sz = ba_sz

    def _ofi_normalized(self) -> float:
        """Return OFI normalized to [-1, +1] by total abs-flow."""
        if self._ofi_abs_sum < 1e-9:
            return 0.0
        return max(-1.0, min(1.0, self._ofi_sum / self._ofi_abs_sum))

    def _base_quotes(self, bb: float, ba: float) -> tuple[float, float]:
        """Decide top-level (bid, ask) before skew/level offsets.

        Inside-spread when market spread >= threshold: place at bb+depth / ba-depth
        (constrained so they don't cross). Otherwise join BBO.
        """
        spread_ticks = round((ba - bb) / self.tick)
        if spread_ticks >= self.inside_threshold:
            bid = bb + self.inside_depth * self.tick
            ask = ba - self.inside_depth * self.tick
            # If inside would cross (even spread too small for given depth), fall back
            if bid >= ask:
                bid, ask = bb, ba
        else:
            bid, ask = bb, ba
        return bid, ask

    def on_event(self, ts: int, sim: MakerSimulator) -> None:
        if self._halted:
            return

        bb, ba = sim.book.best_bid, sim.book.best_ask
        if bb is None or ba is None:
            return

        # Always update OFI state (for accurate rolling window even during pause)
        if self.enable_ofi:
            self._update_ofi(ts, sim)

        # Always update σ state (warm-up + freeze carry through pause)
        if self.enable_sigma_adaptive:
            self._update_sigma(ts, 0.5 * (bb + ba))

        # Daily-loss stop: check BEFORE placing any new quotes this tick.
        if self.enable_daily_stop:
            mid = 0.5 * (bb + ba)
            pnl = sim.cash + sim.inventory * mid * sim.contract_size
            if pnl <= -self.daily_stop_usdt:
                self._cancel_all(sim)
                self._emergency_flatten(sim)
                self._halted = True
                return

        spread = ba - bb

        # Spread anomaly: cancel all and wait
        if spread > self.spread_filter:
            self._cancel_all(sim)
            self._last_fair = None
            return

        inv = sim.inventory
        skew_ticks = self._clamp_skew_ticks(inv)

        # Top-level base quotes (join BBO vs inside-spread)
        bid0, ask0 = self._base_quotes(bb, ba)

        # Fair center of our top-level book after skew shift
        # Positive skew_ticks (inv>0) shifts both prices DOWN (sell more, buy less)
        center = 0.5 * (bid0 + ask0) - skew_ticks * self.tick

        # OFI bias: positive OFI (buying pressure) shifts center up
        ofi_norm = self._ofi_normalized() if self.enable_ofi else 0.0
        if self.enable_ofi:
            center += self.ofi_bias_coef_ticks * ofi_norm * self.tick

        # Requote gating: skip if too soon OR center barely moved
        if ts - self._last_requote_ts < self.requote_ms:
            return
        if (
            self._last_fair is not None
            and abs(center - self._last_fair) < self.fair_move_threshold
        ):
            return

        # Re-evaluate from scratch: cancel existing
        self._cancel_all(sim)

        base_half = 0.5 * (ask0 - bid0)

        # Inventory-based size scaling (soft taper + hard cap)
        bid_scale = self._size_scale(inv, "bid")
        ask_scale = self._size_scale(inv, "ask")

        # OFI-conditional taper relief: when inventory and OFI are aligned
        # (仓位顺势), relax the size taper to let the position ride the trend.
        # Conversely, adverse alignment does NOT change bid/ask_scale here
        # (the size_taper itself already pulls back; we just don't relieve it).
        if self.enable_ofi and self.ofi_taper_relief > 0.0:
            if ofi_norm > 0 and inv > 0:
                bid_scale = min(1.0, bid_scale * (1.0 + self.ofi_taper_relief * ofi_norm))
            elif ofi_norm < 0 and inv < 0:
                ask_scale = min(1.0, ask_scale * (1.0 + self.ofi_taper_relief * abs(ofi_norm)))

        # Toxicity widen: if signed flow imbalance exceeds threshold, push
        # the adverse side's quote further off BBO by toxicity_widen_ticks.
        tox_bid_shift = 0.0
        tox_ask_shift = 0.0
        if self.enable_toxicity:
            tox = self._toxicity_score()
            if tox > self.toxicity_threshold:
                tox_ask_shift = self.toxicity_widen_ticks * self.tick
            elif tox < -self.toxicity_threshold:
                tox_bid_shift = self.toxicity_widen_ticks * self.tick

        # Place multi-level quotes (sizes scale by size_multiplier^i, spaced outward)
        placed_any = False
        for i in range(self.n_levels):
            offset = base_half + i * self.level_spacing
            base_lvl_size = self.base_size * (self.size_multiplier**i)

            # Bid: floor to tick, never cross (>= ba would be taker)
            bid_raw = center - offset - tox_bid_shift
            bid_px = math.floor(bid_raw / self.tick + 1e-9) * self.tick
            bid_size = base_lvl_size * bid_scale
            if bid_px < ba and bid_size > 0:
                oid = sim.place("bid", bid_px, bid_size)
                self._bid_order_ids.append(oid)
                placed_any = True

            # Ask: ceil to tick, never cross (<= bb would be taker)
            ask_raw = center + offset + tox_ask_shift
            ask_px = math.ceil(ask_raw / self.tick - 1e-9) * self.tick
            ask_size = base_lvl_size * ask_scale
            if ask_px > bb and ask_size > 0:
                oid = sim.place("ask", ask_px, ask_size)
                self._ask_order_ids.append(oid)
                placed_any = True

        if placed_any:
            self._last_requote_ts = ts
            self._last_fair = center


class LayeredQuoteStrategy(Strategy):
    """Phase 6 candidate: layered passive quoting with continuous size taper.

    Designed (2026-05-03) after the §20.13 full-month inventory blow-up showed
    that a single-level symmetric quoter (MidPrice s=20) has no inventory
    defense. Instead of moving prices (skew), this strategy controls inventory
    purely through SIZE per level — prices stay anchored at BBO ± k·tick.

    Why this is different from MultiLevelSkewStrategy:
      * No skew: r = mid always. No risk of self-inflicted adverse selection
        from raising the bid into informed sellers (Phase 5 family failure).
      * Continuous size function f(q): no discrete state machine, no
        threshold whipsaw, no hysteresis logic needed.
      * "Front-cancels-first" semantic: deeper levels keep their queue
        priority while the most aggressive level decays to zero first.

    Per-level size formula (bid side, q > 0; ask side mirrors with q < 0):

        q_start_i = i * q_step                       # level i starts decaying here
        excess    = max(0, |signed_q| - q_start_i)
        decay_i   = clip(1 - excess / q_width, 0, 1)
        size_i    = base_sizes[i] * decay_i

    With base=[20]*5, q_step=q_width=50:

        |q|=0    bids = [20, 20, 20, 20, 20]   total 100
        |q|=50   bids = [ 0, 20, 20, 20, 20]   total  80
        |q|=100  bids = [ 0,  0, 20, 20, 20]   total  60
        |q|=150  bids = [ 0,  0,  0, 20, 20]   total  40
        |q|=200  bids = [ 0,  0,  0,  0, 20]   total  20
        |q|=250  bids = [ 0,  0,  0,  0,  0]   total   0

    Natural cap: the taper formula already drives all bid sizes to 0 at
    q = n_levels * q_step (= 250 with defaults), so no hard kill parameter
    is needed. The accumulating side shuts itself off continuously.

    Retreat + amplification (opt-in via max_retreat_ticks / max_front_amp):
      On top of the size taper, the strategy tracks a per-side EWMA fill
      rate. When one side is filling heavily (trend onset), that side's
      quote positions step back from BBO (retreat), while the opposite side's
      L0 quote size amplifies (faster passive unwind). Both effects are driven
      by the same combined signal:

          signal = max(q_ratio, fill_pressure)

      where q_ratio = |q| / (n_levels * q_step) and fill_pressure is derived
      from the EWMA bid/ask fill imbalance. Using max() means fill rate acts
      as a *leading indicator* that pre-empts the size taper: retreat begins
      as soon as the fill rate skews, not only after inventory builds up.

    Tunable knobs (priority for sweep):
      - n_levels             : 3 / 5 / 7
      - base_size            : 15 / 20 / 25 (uniform across levels)
      - q_step / q_width     : 30 / 50 / 80 (controls taper rate; natural
                               cap = n_levels * q_step)
      - max_retreat_ticks    : 0 (off) / 3 / 5 / 10
      - max_front_amp        : 1.0 (off) / 2.0 / 3.0
      - fill_halflife_ms     : 1000 / 2000 / 5000
    """

    def __init__(
        self,
        n_levels: int = 5,
        base_size: float = 20.0,
        base_sizes: list[float] | None = None,    # optional per-level override
        level_spacing_ticks: float = 1.0,
        # Inventory-driven size taper
        q_step: float = 50.0,
        q_width: float = 50.0,
        # Fill-rate EWMA + retreat / amplification (set to 0/1.0 to disable)
        fill_halflife_ms: int = 2000,
        max_retreat_ticks: float = 0.0,
        max_front_amp: float = 1.0,
        # Requote gating
        requote_ms: int = 100,
        # Spread anomaly filter
        spread_filter_ticks: int = 10,
        # Tick
        tick_size: float = 0.1,
    ) -> None:
        if n_levels < 1:
            raise ValueError(f"n_levels must be >= 1, got {n_levels}")
        if base_size <= 0:
            raise ValueError(f"base_size must be > 0, got {base_size}")
        if base_sizes is not None:
            if len(base_sizes) != n_levels:
                raise ValueError(
                    f"base_sizes length {len(base_sizes)} != n_levels {n_levels}"
                )
            if any(s < 0 for s in base_sizes):
                raise ValueError(f"base_sizes must all be >= 0, got {base_sizes}")
        if level_spacing_ticks <= 0:
            raise ValueError(
                f"level_spacing_ticks must be > 0, got {level_spacing_ticks}"
            )
        if q_step <= 0:
            raise ValueError(f"q_step must be > 0, got {q_step}")
        if q_width <= 0:
            raise ValueError(f"q_width must be > 0, got {q_width}")
        if fill_halflife_ms <= 0:
            raise ValueError(f"fill_halflife_ms must be > 0, got {fill_halflife_ms}")
        if max_retreat_ticks < 0:
            raise ValueError(f"max_retreat_ticks must be >= 0, got {max_retreat_ticks}")
        if max_front_amp < 1.0:
            raise ValueError(f"max_front_amp must be >= 1.0, got {max_front_amp}")
        if requote_ms < 0:
            raise ValueError(f"requote_ms must be >= 0, got {requote_ms}")
        if spread_filter_ticks < 1:
            raise ValueError(
                f"spread_filter_ticks must be >= 1, got {spread_filter_ticks}"
            )
        if tick_size <= 0:
            raise ValueError(f"tick_size must be > 0, got {tick_size}")

        self.n_levels = n_levels
        self.base_sizes: list[float] = (
            list(base_sizes) if base_sizes is not None else [base_size] * n_levels
        )
        self.level_spacing = level_spacing_ticks * tick_size
        self.q_step = q_step
        self.q_width = q_width
        self.fill_halflife_ms = fill_halflife_ms
        self.max_retreat_ticks = max_retreat_ticks
        self.max_front_amp = max_front_amp
        self.requote_ms = requote_ms
        self.spread_filter = spread_filter_ticks * tick_size
        self.tick = tick_size

        self._bid_order_ids: list[int] = []
        self._ask_order_ids: list[int] = []
        self._last_requote_ts: int = -1_000_000_000

        # Fill-rate EWMA state
        self._bid_fill_ewma: float = 0.0
        self._ask_fill_ewma: float = 0.0
        self._prev_inv: float = 0.0
        self._prev_ts: int = -1

    def _update_fill_rate(self, ts: int, inv: float) -> None:
        """Update per-side EWMA fill rate from inventory change since last call.

        Called every on_event tick (before requote gate) so the fill rate
        stays current even when requote is skipped.
        """
        if self._prev_ts < 0:
            self._prev_inv = inv
            self._prev_ts = ts
            return
        dt_ms = ts - self._prev_ts
        if dt_ms <= 0:
            self._prev_inv = inv
            return
        alpha = 1.0 - math.exp(-dt_ms * math.log(2.0) / self.fill_halflife_ms)
        delta = inv - self._prev_inv
        if delta > 0.0:            # net bid fills this tick
            self._bid_fill_ewma = alpha * delta + (1.0 - alpha) * self._bid_fill_ewma
            self._ask_fill_ewma = (1.0 - alpha) * self._ask_fill_ewma
        elif delta < 0.0:          # net ask fills this tick
            self._ask_fill_ewma = alpha * abs(delta) + (1.0 - alpha) * self._ask_fill_ewma
            self._bid_fill_ewma = (1.0 - alpha) * self._bid_fill_ewma
        else:                      # no fills — pure time decay
            self._bid_fill_ewma *= (1.0 - alpha)
            self._ask_fill_ewma *= (1.0 - alpha)
        self._prev_inv = inv
        self._prev_ts = ts

    def _retreat_amp_signal(self, inv: float) -> tuple[float, float, float, float]:
        """Return (bid_retreat_ticks, bid_front_damp, ask_retreat_ticks, ask_front_damp).

        Each combined signal = max(q_ratio, fill_pressure) in [0, 1]:
          - q_ratio      : |inv| / (n_levels * q_step) — lagging inventory level
          - fill_pressure: fill-rate imbalance toward this side — leading indicator

        Bid-signal high (accumulating long):
          bid_retreat_ticks > 0  → bids step back from BBO (fewer new fills)
          bid_front_damp    < 1  → bid L0 shrinks (reduce accumulation rate, not extra unwind)
        Symmetric for ask-signal (accumulating short).

        The damp factor is the *reciprocal* of the old amp: 1 / (1 + (amp-1)*signal).
        This reduces fills on the accumulation side rather than adding fills on the
        unwind side, avoiding the adverse-selection amplification seen with the old design.
        """
        q_natural = float(self.n_levels * self.q_step)
        total = self._bid_fill_ewma + self._ask_fill_ewma

        if total > 1e-9:
            bid_pressure_raw = self._bid_fill_ewma / total   # 0..1
            ask_pressure_raw = self._ask_fill_ewma / total
        else:
            bid_pressure_raw = ask_pressure_raw = 0.5

        # Neutral = 0.5; saturates at 0.5+0.3=0.8 (bid:ask ≥ 8:2)
        _NEUTRAL = 0.5
        _SAT     = 0.3
        fill_bid = min(1.0, max(0.0, (bid_pressure_raw - _NEUTRAL) / _SAT))
        fill_ask = min(1.0, max(0.0, (ask_pressure_raw - _NEUTRAL) / _SAT))

        q_bid = min(1.0, max(0.0,  inv / q_natural))
        q_ask = min(1.0, max(0.0, -inv / q_natural))

        bid_signal = max(q_bid, fill_bid)
        ask_signal = max(q_ask, fill_ask)

        bid_retreat    = self.max_retreat_ticks * bid_signal
        ask_retreat    = self.max_retreat_ticks * ask_signal
        # Damp accumulation side L0: reciprocal of old amp (value ∈ [1/max_front_amp, 1.0])
        bid_front_damp = 1.0 / (1.0 + (self.max_front_amp - 1.0) * bid_signal)  # when long: bid L0 shrinks
        ask_front_damp = 1.0 / (1.0 + (self.max_front_amp - 1.0) * ask_signal)  # when short: ask L0 shrinks

        return bid_retreat, bid_front_damp, ask_retreat, ask_front_damp

    def _level_sizes(self, inv: float, side: str) -> list[float]:
        """Per-level size after inventory taper.

        For bid side: positive inv (long) decays sizes (don't accumulate more long).
        For ask side: negative inv (short) decays sizes (don't accumulate more short).

        Natural cap: all sizes reach 0 when signed_q = n_levels * q_step.
        No explicit hard kill needed — the taper handles it continuously.
        """
        signed_q = inv if side == "bid" else -inv
        if signed_q <= 0.0:
            return list(self.base_sizes)
        sizes: list[float] = []
        for i in range(self.n_levels):
            q_start_i = i * self.q_step
            excess = max(0.0, signed_q - q_start_i)
            decay = max(0.0, 1.0 - excess / self.q_width)
            sizes.append(self.base_sizes[i] * decay)
        return sizes

    def _cancel_all(self, sim: MakerSimulator) -> None:
        for oid in self._bid_order_ids:
            sim.cancel(oid)
        for oid in self._ask_order_ids:
            sim.cancel(oid)
        self._bid_order_ids.clear()
        self._ask_order_ids.clear()

    def on_event(self, ts: int, sim: MakerSimulator) -> None:
        bb, ba = sim.book.best_bid, sim.book.best_ask
        if bb is None or ba is None:
            return

        inv = sim.inventory

        # Update fill-rate EWMA every tick (before requote gate so it stays fresh)
        self._update_fill_rate(ts, inv)

        # Spread anomaly: pull all quotes, wait for normalization
        spread = ba - bb
        if spread > self.spread_filter:
            self._cancel_all(sim)
            return

        # Requote gating to preserve queue priority on quiet ticks
        if ts - self._last_requote_ts < self.requote_ms:
            return

        bid_sizes = self._level_sizes(inv, "bid")
        ask_sizes = self._level_sizes(inv, "ask")

        # Retreat / damp from fill-rate + inventory signal
        bid_retreat, bid_l0_damp, ask_retreat, ask_l0_damp = self._retreat_amp_signal(inv)

        # Re-evaluate from scratch
        self._cancel_all(sim)

        placed_any = False
        for i in range(self.n_levels):
            # Bid level i: BBO - i * spacing - retreat (stepped back when long)
            bid_raw = bb - i * self.level_spacing - bid_retreat * self.tick
            bid_px = math.floor(bid_raw / self.tick + 1e-9) * self.tick
            bid_sz = bid_sizes[i] * (bid_l0_damp if i == 0 else 1.0)  # L0 shrinks when long
            if bid_sz > 0 and bid_px < ba:
                oid = sim.place("bid", bid_px, bid_sz)
                self._bid_order_ids.append(oid)
                placed_any = True

            # Ask level i: BBO + i * spacing + retreat (stepped back when short)
            ask_raw = ba + i * self.level_spacing + ask_retreat * self.tick
            ask_px = math.ceil(ask_raw / self.tick - 1e-9) * self.tick
            ask_sz = ask_sizes[i] * (ask_l0_damp if i == 0 else 1.0)  # L0 shrinks when short
            if ask_sz > 0 and ask_px > bb:
                oid = sim.place("ask", ask_px, ask_sz)
                self._ask_order_ids.append(oid)
                placed_any = True

        if placed_any:
            self._last_requote_ts = ts


class TrendTakerOverlayStrategy(Strategy):
    """Hybrid maker/taker v0: capped maker in range, small taker in trends.

    The strategy deliberately keeps the v0 thesis narrow:
      - no OFI;
      - no maker quoting while a taker trend position is active;
      - taker size is bounded by signal, risk budget, top-book liquidity,
        position cap, and remaining daily loss budget.
    """

    def __init__(
        self,
        *,
        # Capped maker baseline used in RANGE mode.
        maker_base_size: float = 20.0,
        maker_cap_soft: float = 900.0,
        maker_cap_hard: float = 975.0,
        maker_requote_ms: int = 100,
        # Trend signal.
        signal_window_ms: int = 60_000,
        flow_halflife_ms: int = 30_000,
        entry_score: float = 0.65,
        exit_score: float = 0.25,
        flip_exit_score: float = -0.35,
        maker_off_score: float = 0.35,
        maker_resume_score: float = 0.21,
        maker_guard_favorable_cap: float = 975.0,
        trend_drift_full_ticks: float = 800.0,
        trend_efficiency_full: float = 0.35,
        price_weight: float = 0.6,
        flow_weight: float = 0.4,
        # Taker sizing/risk.
        max_taker_pos: float = 600.0,
        per_trade_risk_usdt: float = 1000.0,
        taker_fee_bps: float = 2.0,
        min_slice: float = 5.0,
        entry_interval_ms: int = 500,
        exit_interval_ms: int = 250,
        # Stops.
        stop_min_ticks: float = 800.0,
        stop_vol_mult: float = 2.5,
        trail_min_ticks: float = 1000.0,
        trail_vol_mult: float = 3.0,
        max_hold_ms: int = 300_000,
        daily_stop_usdt: float = 20_000.0,
        cooldown_ms: int = 60_000,
        tick_size: float = 0.1,
    ) -> None:
        if signal_window_ms <= 0:
            raise ValueError(f"signal_window_ms must be > 0, got {signal_window_ms}")
        if flow_halflife_ms <= 0:
            raise ValueError(f"flow_halflife_ms must be > 0, got {flow_halflife_ms}")
        if not (0.0 < exit_score < entry_score < 1.0):
            raise ValueError("scores must satisfy 0 < exit_score < entry_score < 1")
        if flip_exit_score >= 0:
            raise ValueError(f"flip_exit_score must be < 0, got {flip_exit_score}")
        if not (0.0 <= maker_resume_score < maker_off_score < 1.0):
            raise ValueError(
                "maker guard scores must satisfy "
                "0 <= maker_resume_score < maker_off_score < 1"
            )
        if maker_guard_favorable_cap <= 0:
            raise ValueError(
                "maker_guard_favorable_cap must be > 0, "
                f"got {maker_guard_favorable_cap}"
            )
        if trend_drift_full_ticks <= 0 or trend_efficiency_full <= 0:
            raise ValueError("trend full-scale thresholds must be > 0")
        if price_weight < 0 or flow_weight < 0 or price_weight + flow_weight <= 0:
            raise ValueError("price_weight/flow_weight must be non-negative with positive sum")
        if max_taker_pos <= 0:
            raise ValueError(f"max_taker_pos must be > 0, got {max_taker_pos}")
        if per_trade_risk_usdt <= 0:
            raise ValueError(f"per_trade_risk_usdt must be > 0, got {per_trade_risk_usdt}")
        if taker_fee_bps < 0:
            raise ValueError(f"taker_fee_bps must be >= 0, got {taker_fee_bps}")
        if min_slice <= 0:
            raise ValueError(f"min_slice must be > 0, got {min_slice}")
        if entry_interval_ms < 0 or exit_interval_ms < 0:
            raise ValueError("entry_interval_ms and exit_interval_ms must be >= 0")
        if stop_min_ticks <= 0 or trail_min_ticks <= 0:
            raise ValueError("stop_min_ticks and trail_min_ticks must be > 0")
        if stop_vol_mult < 0 or trail_vol_mult < 0:
            raise ValueError("stop/trail vol multipliers must be >= 0")
        if max_hold_ms <= 0:
            raise ValueError(f"max_hold_ms must be > 0, got {max_hold_ms}")
        if daily_stop_usdt <= 0:
            raise ValueError(f"daily_stop_usdt must be > 0, got {daily_stop_usdt}")
        if cooldown_ms < 0:
            raise ValueError(f"cooldown_ms must be >= 0, got {cooldown_ms}")
        if tick_size <= 0:
            raise ValueError(f"tick_size must be > 0, got {tick_size}")

        weight_sum = price_weight + flow_weight
        self.price_weight = price_weight / weight_sum
        self.flow_weight = flow_weight / weight_sum
        self.signal_window_ms = int(signal_window_ms)
        self.flow_halflife_ms = float(flow_halflife_ms)
        self.entry_score = float(entry_score)
        self.exit_score = float(exit_score)
        self.flip_exit_score = float(flip_exit_score)
        self.maker_off_score = float(maker_off_score)
        self.maker_resume_score = float(maker_resume_score)
        self.maker_guard_favorable_cap = float(maker_guard_favorable_cap)
        self.trend_drift_full_ticks = float(trend_drift_full_ticks)
        self.trend_efficiency_full = float(trend_efficiency_full)

        self.max_taker_pos = float(max_taker_pos)
        self.per_trade_risk_usdt = float(per_trade_risk_usdt)
        self.taker_fee_bps = float(taker_fee_bps)
        self.min_slice = float(min_slice)
        self.entry_interval_ms = int(entry_interval_ms)
        self.exit_interval_ms = int(exit_interval_ms)

        self.stop_min_ticks = float(stop_min_ticks)
        self.stop_vol_mult = float(stop_vol_mult)
        self.trail_min_ticks = float(trail_min_ticks)
        self.trail_vol_mult = float(trail_vol_mult)
        self.max_hold_ms = int(max_hold_ms)
        self.daily_stop_usdt = float(daily_stop_usdt)
        self.cooldown_ms = int(cooldown_ms)
        self.tick = float(tick_size)

        self._maker = MultiLevelSkewStrategy(
            base_size=maker_base_size,
            skew_coef_ticks=0.0,
            enable_ofi=False,
            n_levels=1,
            inside_threshold_ticks=999,
            requote_ms=maker_requote_ms,
            fair_move_threshold_ticks=0.0,
            max_pos_soft_contracts=maker_cap_soft,
            max_pos_hard_contracts=maker_cap_hard,
            spread_filter_ticks=100,
            max_skew_ticks=50.0,
            enable_sigma_adaptive=False,
            enable_toxicity=False,
            enable_daily_stop=False,
            tick_size=tick_size,
        )

        self._mid_points: deque[tuple[int, float]] = deque()
        self._path_ticks = 0.0
        self._flow_signed = 0.0
        self._flow_abs = 0.0
        self._flow_last_ts = -1

        self._trend_position = 0.0
        self._entry_ts: int | None = None
        self._entry_price: float | None = None
        self._best_price: float | None = None
        self._last_entry_ts = -1_000_000_000
        self._last_exit_ts = -1_000_000_000
        self._last_flatten_ts = -1_000_000_000
        self._block_maker_until = -1.0
        self._guarded_maker_side: str | None = None
        self._cooldown_until = -1
        self._halted = False

    @property
    def trend_position(self) -> float:
        return self._trend_position

    def on_trade(self, trade: TradeEvent) -> None:
        self._update_flow(trade.ts, trade.side, trade.size)

    def _cancel_maker(self, sim: MakerSimulator) -> None:
        self._maker._cancel_all(sim)
        self._force_maker_refresh()
        self._guarded_maker_side = None

    def _cancel_maker_side(self, sim: MakerSimulator, side: str) -> None:
        if side == "bid":
            order_ids = self._maker._bid_order_ids
        elif side == "ask":
            order_ids = self._maker._ask_order_ids
        else:
            raise ValueError(f"side must be 'bid' or 'ask', got {side!r}")
        for oid in order_ids:
            sim.cancel(oid)
        order_ids.clear()

    def _force_maker_refresh(self) -> None:
        self._maker._last_fair = None
        self._maker._last_requote_ts = -1_000_000_000

    def _maker_guard_side(self, score: float) -> str | None:
        if score == 0.0:
            return None
        side = "ask" if score > 0 else "bid"
        abs_score = abs(score)
        if abs_score >= self.maker_off_score:
            return side
        if self._guarded_maker_side == side and abs_score >= self.maker_resume_score:
            return side
        return None

    def _favorable_maker_side(self, score: float) -> str:
        return "bid" if score > 0 else "ask"

    def _update_flow(self, ts: int, side: str, size: float) -> None:
        if self._flow_last_ts >= 0:
            dt_ms = ts - self._flow_last_ts
            if dt_ms > 0:
                decay = math.exp(-dt_ms * math.log(2.0) / self.flow_halflife_ms)
                self._flow_signed *= decay
                self._flow_abs *= decay
        signed = size if side == "buy" else -size
        self._flow_signed += signed
        self._flow_abs += size
        self._flow_last_ts = ts

    def _flow_score(self) -> float:
        if self._flow_abs < 1e-9:
            return 0.0
        return max(-1.0, min(1.0, self._flow_signed / self._flow_abs))

    def _update_mid_history(self, ts: int, mid: float) -> None:
        if not self._mid_points:
            self._mid_points.append((ts, mid))
        else:
            prev_mid = self._mid_points[-1][1]
            if mid == prev_mid:
                self._mid_points[-1] = (ts, mid)
            else:
                self._path_ticks += abs(mid - prev_mid) / self.tick
                self._mid_points.append((ts, mid))
        cutoff = ts - self.signal_window_ms
        while len(self._mid_points) > 1 and self._mid_points[0][0] < cutoff:
            first = self._mid_points[0][1]
            second = self._mid_points[1][1]
            self._path_ticks -= abs(second - first) / self.tick
            self._mid_points.popleft()
        self._path_ticks = max(0.0, self._path_ticks)

    def _price_score(self) -> float:
        if len(self._mid_points) < 2 or self._path_ticks <= 0:
            return 0.0
        first_mid = self._mid_points[0][1]
        last_mid = self._mid_points[-1][1]
        drift_ticks = (last_mid - first_mid) / self.tick
        if drift_ticks == 0:
            return 0.0
        efficiency = abs(drift_ticks) / self._path_ticks
        sign = 1.0 if drift_ticks > 0 else -1.0
        drift_term = min(1.0, abs(drift_ticks) / self.trend_drift_full_ticks)
        eff_term = min(1.0, efficiency / self.trend_efficiency_full)
        return sign * drift_term * eff_term

    def _regime_score(self) -> float:
        score = self.price_weight * self._price_score() + self.flow_weight * self._flow_score()
        return max(-1.0, min(1.0, score))

    def _realized_vol_ticks(self) -> float:
        if len(self._mid_points) < 3:
            return 0.0
        mids = [m for _, m in self._mid_points]
        moves = [(mids[i] - mids[i - 1]) / self.tick for i in range(1, len(mids))]
        mean = sum(moves) / len(moves)
        var = sum((x - mean) ** 2 for x in moves) / len(moves)
        return math.sqrt(var)

    def _stop_ticks(self) -> float:
        return max(self.stop_min_ticks, self.stop_vol_mult * self._realized_vol_ticks())

    def _trail_ticks(self) -> float:
        return max(self.trail_min_ticks, self.trail_vol_mult * self._realized_vol_ticks())

    def _top_depth(self, sim: MakerSimulator, side: str, n: int = 5) -> float:
        return sum(size for _, size, _ in sim.book.top(n, side))

    def _risk_per_contract(self, mid: float, contract_size: float) -> float:
        fee_roundtrip = 2.0 * self.taker_fee_bps / 10_000.0 * mid * contract_size
        return self._stop_ticks() * self.tick * contract_size + fee_roundtrip

    def _entry_slice(self, sim: MakerSimulator, direction: int, target_abs: float, mid: float) -> float:
        current_abs = max(0.0, direction * self._trend_position)
        target_gap = max(0.0, target_abs - current_abs)
        remaining_cap = max(0.0, self.max_taker_pos - abs(self._trend_position))
        book_side = "ask" if direction > 0 else "bid"
        top5_depth = self._top_depth(sim, book_side, 5)
        liquidity_size = min(50.0, 0.05 * top5_depth)
        risk_per_contract = self._risk_per_contract(mid, sim.contract_size)
        risk_budget_size = (
            self.per_trade_risk_usdt / risk_per_contract
            if risk_per_contract > 0 else self.max_taker_pos
        )
        pnl = sim.mark_to_market(mid) or 0.0
        daily_remaining = max(0.0, self.daily_stop_usdt + pnl)
        daily_size = (
            daily_remaining / risk_per_contract
            if risk_per_contract > 0 else self.max_taker_pos
        )
        return max(0.0, min(target_gap, remaining_cap, liquidity_size, risk_budget_size, daily_size))

    def _exit_slice(self, sim: MakerSimulator) -> float:
        if self._trend_position == 0:
            return 0.0
        book_side = "bid" if self._trend_position > 0 else "ask"
        top5_depth = self._top_depth(sim, book_side, 5)
        return max(0.0, min(abs(self._trend_position), 100.0, 0.10 * top5_depth))

    def _net_flatten_slice(self, sim: MakerSimulator) -> float:
        if abs(sim.inventory) < 1e-9:
            return 0.0
        book_side = "bid" if sim.inventory > 0 else "ask"
        top5_depth = self._top_depth(sim, book_side, 5)
        return max(0.0, min(abs(sim.inventory), 100.0, 0.10 * top5_depth))

    def _send_take(
        self,
        ts: int,
        sim: MakerSimulator,
        side: str,
        size: float,
        mid: float,
        *,
        track_position: bool = True,
    ) -> None:
        if size <= 0:
            return
        before = self._trend_position
        sim.take(side, size, taker_fee_bps=self.taker_fee_bps)
        self._block_maker_until = max(self._block_maker_until, ts + sim.latency_ms)
        if not track_position:
            return
        signed = size if side == "buy" else -size
        self._trend_position += signed
        if abs(before) < 1e-9 and abs(self._trend_position) > 0:
            self._entry_ts = ts
            self._entry_price = mid
            self._best_price = mid
        elif self._best_price is not None:
            if self._trend_position > 0:
                self._best_price = max(self._best_price, mid)
            elif self._trend_position < 0:
                self._best_price = min(self._best_price, mid)
        if abs(self._trend_position) < 1e-9:
            self._trend_position = 0.0
            self._entry_ts = None
            self._entry_price = None
            self._best_price = None

    def _send_exit_slice(self, ts: int, sim: MakerSimulator, mid: float, cooldown: bool) -> None:
        if ts - self._last_exit_ts < self.exit_interval_ms:
            return
        size = self._exit_slice(sim)
        if size <= 0:
            return
        side = "sell" if self._trend_position > 0 else "buy"
        self._send_take(ts, sim, side, size, mid)
        self._last_exit_ts = ts
        if cooldown:
            self._cooldown_until = max(self._cooldown_until, ts + self.cooldown_ms)

    def _send_net_flatten_slice(self, ts: int, sim: MakerSimulator) -> None:
        if ts - self._last_flatten_ts < self.exit_interval_ms:
            return
        size = self._net_flatten_slice(sim)
        if size <= 0:
            return
        side = "sell" if sim.inventory > 0 else "buy"
        sim.take(side, size, taker_fee_bps=self.taker_fee_bps)
        self._block_maker_until = max(self._block_maker_until, ts + sim.latency_ms)
        self._last_flatten_ts = ts

    def _exit_reason(self, ts: int, score: float, mid: float) -> tuple[bool, bool]:
        if self._trend_position == 0:
            return False, False
        direction = 1 if self._trend_position > 0 else -1
        if self._best_price is None or self._entry_price is None or self._entry_ts is None:
            return True, False
        if direction > 0:
            self._best_price = max(self._best_price, mid)
            hard_stop = mid <= self._entry_price - self._stop_ticks() * self.tick
            trail_stop = mid <= self._best_price - self._trail_ticks() * self.tick
        else:
            self._best_price = min(self._best_price, mid)
            hard_stop = mid >= self._entry_price + self._stop_ticks() * self.tick
            trail_stop = mid >= self._best_price + self._trail_ticks() * self.tick
        score_exit = direction * score < self.exit_score
        flip_exit = direction * score <= self.flip_exit_score
        hold_exit = ts - self._entry_ts >= self.max_hold_ms
        risk_exit = hard_stop or trail_stop or flip_exit
        return (score_exit or flip_exit or hold_exit or hard_stop or trail_stop), risk_exit

    def _try_enter(self, ts: int, sim: MakerSimulator, score: float, mid: float) -> bool:
        if ts < self._cooldown_until or ts - self._last_entry_ts < self.entry_interval_ms:
            return False
        if abs(score) < self.entry_score:
            return False
        direction = 1 if score > 0 else -1
        confidence = (abs(score) - self.entry_score) / (1.0 - self.entry_score)
        signal_target = self.max_taker_pos * confidence * confidence
        adverse_inventory = max(0.0, -direction * sim.inventory)
        if adverse_inventory > 0:
            target_abs = min(adverse_inventory, self.max_taker_pos)
            track_position = False
        else:
            target_abs = signal_target
            track_position = True
        size = self._entry_slice(sim, direction, target_abs, mid)
        if size < self.min_slice:
            return False
        self._cancel_maker(sim)
        side = "buy" if direction > 0 else "sell"
        self._send_take(ts, sim, side, size, mid, track_position=track_position)
        self._last_entry_ts = ts
        return True

    def on_event(self, ts: int, sim: MakerSimulator) -> None:
        bb, ba = sim.book.best_bid, sim.book.best_ask
        if bb is None or ba is None:
            return
        mid = 0.5 * (bb + ba)
        self._update_mid_history(ts, mid)
        score = self._regime_score()

        pnl = sim.mark_to_market(mid)
        if pnl is not None and pnl <= -self.daily_stop_usdt:
            self._halted = True

        if self._halted:
            self._cancel_maker(sim)
            self._send_net_flatten_slice(ts, sim)
            self._trend_position = 0.0
            self._entry_ts = None
            self._entry_price = None
            self._best_price = None
            return

        if ts < self._block_maker_until:
            self._cancel_maker(sim)
            return

        if self._trend_position != 0:
            self._cancel_maker(sim)
            should_exit, cooldown = self._exit_reason(ts, score, mid)
            if should_exit:
                self._send_exit_slice(ts, sim, mid, cooldown=cooldown)
            return

        if abs(score) >= self.entry_score and ts >= self._cooldown_until:
            if self._try_enter(ts, sim, score, mid):
                return
            self._cancel_maker(sim)
            self._block_maker_until = max(
                self._block_maker_until,
                ts + max(sim.latency_ms, self.entry_interval_ms),
            )
            return

        guard_side = self._maker_guard_side(score)
        if guard_side is not None:
            if self._guarded_maker_side != guard_side:
                self._force_maker_refresh()
            self._guarded_maker_side = guard_side
            self._maker.on_event(ts, sim)
            self._cancel_maker_side(sim, guard_side)
            direction = 1 if score > 0 else -1
            if direction * sim.inventory >= self.maker_guard_favorable_cap:
                self._cancel_maker_side(sim, self._favorable_maker_side(score))
            return

        if self._guarded_maker_side is not None:
            self._guarded_maker_side = None
            self._force_maker_refresh()

        self._maker.on_event(ts, sim)
