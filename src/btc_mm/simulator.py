"""Maker-only simulator with decoupled market-data + logic/order latency.

Queue model (MVP, conservative):
  - On place: queue_ahead = total size at that price level AT THE MOMENT
    the order becomes live (decision_ts + total_latency). Only trades shrink
    queue_ahead. Cancels ahead of me are NOT credited (understates fills).
  - On trade: if trade hits my level, first consume queue_ahead, then fill.
  - Book updates do not move queue_ahead.

Latency model:
  Three stages, independently configurable:
    - md_latency_ms:          exchange event → strategy sees it (network down + decode)
    - logic_latency_ms:       strategy processing (pure local CPU: decide + encode + call send)
    - network_up_latency_ms:  order leaves local socket → exchange matching engine receives it
  Total decision-to-effect latency = md + logic + network_up. All stored as
  float ms (supports sub-ms values; typical OKX colo:
  md=0.25, logic=1.0, network_up=0.25 → total 1.5 ms).

  `place` / `cancel` called at decision_ts are scheduled to take effect at
  decision_ts + total_latency_ms. Pending actions with effective_ts ≤
  current event ts are applied before the event is processed.

PnL:
  cash (USDT) + inventory (contracts) * mid_price * contract_size.
  Maker rebate per fill = -fee_rate * notional; for fee_rate = -5e-5 this
  is +5e-5 * notional, credited to cash.
"""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush

from btc_mm.orderbook import Event as BookEvent
from btc_mm.orderbook import OrderBook

BID = "bid"
ASK = "ask"


@dataclass(slots=True)
class MakerOrder:
    order_id: int
    side: str
    price: float
    size: float
    original_size: float
    placed_ts: int
    queue_ahead: float
    is_alive: bool = True


@dataclass(slots=True)
class Fill:
    order_id: int
    ts: int
    side: str
    price: float
    size: float
    rebate: float


@dataclass(slots=True)
class TakerFill:
    order_id: int
    ts: float
    side: str
    price: float
    size: float
    fee: float
    requested_size: float
    fully_filled: bool


@dataclass(slots=True)
class TradeEvent:
    ts: int
    side: str          # taker side: "buy" or "sell"
    price: float
    size: float


class MakerSimulator:
    def __init__(
        self,
        md_latency_ms: float = 0.25,            # 推送信号 (exchange → 我，含网络下行 + 解码)
        logic_latency_ms: float = 1.0,          # 判断 + 本地 encode + send() 调用 (不含网络上行)
        network_up_latency_ms: float = 0.25,    # 本机 send → 交易所 (网络上行)
        latency_ms: float | None = None,        # 便利参数：若给定，作为总 logic 延迟，md 和 network_up 都设为 0
        fee_rate_bps: float = -0.5,
        contract_size: float = 0.01,
        tick_size: float = 0.1,
    ) -> None:
        if latency_ms is not None:
            # Back-compat / single-knob sweeps.
            self.md_latency_ms = 0.0
            self.logic_latency_ms = float(latency_ms)
            self.network_up_latency_ms = 0.0
        else:
            self.md_latency_ms = float(md_latency_ms)
            self.logic_latency_ms = float(logic_latency_ms)
            self.network_up_latency_ms = float(network_up_latency_ms)
        self.latency_ms = (
            self.md_latency_ms
            + self.logic_latency_ms
            + self.network_up_latency_ms
        )

        self.fee_rate = fee_rate_bps / 10_000.0
        self.contract_size = contract_size
        self.tick_size = float(tick_size)

        self.book = OrderBook()
        # `orders`  : every order ever placed (kept for post-hoc inspection)
        # `_alive_orders` : active subset (hot-path — iterated on every trade)
        # Splitting avoids O(N_total) scans over cancelled/filled orders.
        self.orders: dict[int, MakerOrder] = {}
        self._alive_orders: dict[int, MakerOrder] = {}
        self.fills: list[Fill] = []
        self.taker_fills: list[TakerFill] = []
        self.inventory: float = 0.0
        self.cash: float = 0.0

        # Updated by the backtest loop before each event; strategy reads this.
        self.current_ts: int = 0

        self._next_order_id = 0
        self._pending_seq = 0
        # heap of (effective_ts, seq, kind, payload)
        self._pending: list[tuple] = []

    # ------------- strategy API -------------

    def place(self, side: str, price: float, size: float) -> int:
        """Schedule a maker order. Returns order_id usable immediately,
        though the order is not live until current_ts + latency_ms."""
        if side not in (BID, ASK):
            raise ValueError(f"side must be {BID!r} or {ASK!r}, got {side!r}")
        if size <= 0:
            raise ValueError(f"size must be > 0, got {size}")
        order_id = self._next_order_id
        self._next_order_id += 1
        effective_ts = self.current_ts + self.latency_ms
        self._pending_seq += 1
        heappush(
            self._pending,
            (effective_ts, self._pending_seq, "place", (order_id, side, price, size)),
        )
        return order_id

    def cancel(self, order_id: int) -> None:
        effective_ts = self.current_ts + self.latency_ms
        self._pending_seq += 1
        heappush(
            self._pending,
            (effective_ts, self._pending_seq, "cancel", (order_id,)),
        )

    def take(
        self,
        side: str,
        size: float,
        taker_fee_bps: float = 2.0,
        max_slippage_ticks: float | None = None,
    ) -> int:
        """Schedule a taker order against the visible L2 book.

        `side="buy"` lifts asks; `side="sell"` hits bids. The action is
        delayed by the same total latency as maker place/cancel. On execution
        it records one VWAP `TakerFill` and updates cash/inventory, but does
        not mutate the historical orderbook replay.
        """
        if side not in ("buy", "sell"):
            raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
        if size <= 0:
            raise ValueError(f"size must be > 0, got {size}")
        if taker_fee_bps < 0:
            raise ValueError(f"taker_fee_bps must be >= 0, got {taker_fee_bps}")
        if max_slippage_ticks is not None and max_slippage_ticks < 0:
            raise ValueError(
                f"max_slippage_ticks must be >= 0, got {max_slippage_ticks}"
            )
        order_id = self._next_order_id
        self._next_order_id += 1
        effective_ts = self.current_ts + self.latency_ms
        self._pending_seq += 1
        heappush(
            self._pending,
            (
                effective_ts,
                self._pending_seq,
                "take",
                (order_id, side, size, taker_fee_bps, max_slippage_ticks),
            ),
        )
        return order_id

    # ------------- backtest-loop API -------------

    def step_to(self, ts: int) -> None:
        """Flush pending actions whose effective_ts <= ts."""
        while self._pending and self._pending[0][0] <= ts:
            effective_ts, _, kind, payload = heappop(self._pending)
            if kind == "place":
                self._do_place(effective_ts, *payload)
            elif kind == "cancel":
                self._do_cancel(*payload)
            elif kind == "take":
                self._do_take(effective_ts, *payload)
            else:
                raise ValueError(f"unknown pending action kind {kind!r}")

    def on_book_event(self, event: BookEvent) -> None:
        self.book.apply(event)

    def on_trade(self, trade: TradeEvent) -> None:
        """A taker `buy` eats ask liquidity; a taker `sell` eats bid liquidity.
        My orders on the opposite side (to the taker) at matching prices fill."""
        remaining = trade.size
        # Iterate only over live orders (not the full historical dict).
        if trade.side == "buy":
            my_side = ASK
            candidates = [
                o for o in self._alive_orders.values()
                if o.side == my_side and o.price <= trade.price
            ]
            candidates.sort(key=lambda o: o.price)  # lowest ask first
        elif trade.side == "sell":
            my_side = BID
            candidates = [
                o for o in self._alive_orders.values()
                if o.side == my_side and o.price >= trade.price
            ]
            candidates.sort(key=lambda o: -o.price)  # highest bid first
        else:
            raise ValueError(f"trade.side must be 'buy' or 'sell', got {trade.side!r}")

        for o in candidates:
            if remaining <= 0:
                break
            if o.queue_ahead > 0:
                eat = min(o.queue_ahead, remaining)
                o.queue_ahead -= eat
                remaining -= eat
                if remaining <= 0:
                    break
            fill_size = min(o.size, remaining)
            if fill_size <= 0:
                continue
            o.size -= fill_size
            remaining -= fill_size
            self._record_fill(o, fill_size, trade.ts)
            if o.size <= 0:
                o.is_alive = False
                self._alive_orders.pop(o.order_id, None)

    def mark_to_market(self, mid_price: float | None) -> float | None:
        if mid_price is None:
            return None
        return self.cash + self.inventory * mid_price * self.contract_size

    # ------------- internals -------------

    def _do_place(
        self,
        effective_ts: int,
        order_id: int,
        side: str,
        price: float,
        size: float,
    ) -> None:
        book_side = self.book.bids if side == BID else self.book.asks
        existing_size, _ = book_side.get(price, (0.0, 0))
        order = MakerOrder(
            order_id=order_id,
            side=side,
            price=price,
            size=size,
            original_size=size,
            placed_ts=effective_ts,
            queue_ahead=existing_size,
        )
        self.orders[order_id] = order
        self._alive_orders[order_id] = order

    def _do_cancel(self, order_id: int) -> None:
        o = self.orders.get(order_id)
        if o is not None and o.is_alive:
            o.is_alive = False
            self._alive_orders.pop(order_id, None)

    def _do_take(
        self,
        effective_ts: float,
        order_id: int,
        side: str,
        requested_size: float,
        taker_fee_bps: float,
        max_slippage_ticks: float | None,
    ) -> None:
        if side == "buy":
            levels = self.book.top(len(self.book.asks), "ask")
            best = self.book.best_ask
            worst_px = (
                None if best is None or max_slippage_ticks is None
                else best + max_slippage_ticks * self.tick_size
            )
        else:
            levels = self.book.top(len(self.book.bids), "bid")
            best = self.book.best_bid
            worst_px = (
                None if best is None or max_slippage_ticks is None
                else best - max_slippage_ticks * self.tick_size
            )

        remaining = requested_size
        filled = 0.0
        notional = 0.0
        for price, level_size, _ in levels:
            if worst_px is not None:
                if side == "buy" and price > worst_px:
                    break
                if side == "sell" and price < worst_px:
                    break
            if remaining <= 0:
                break
            take_size = min(remaining, level_size)
            if take_size <= 0:
                continue
            filled += take_size
            notional += price * take_size * self.contract_size
            remaining -= take_size

        if filled <= 0:
            return

        fee = notional * (taker_fee_bps / 10_000.0)
        avg_price = notional / (filled * self.contract_size)
        if side == "buy":
            self.inventory += filled
            self.cash -= notional + fee
        else:
            self.inventory -= filled
            self.cash += notional - fee
        self.taker_fills.append(
            TakerFill(
                order_id=order_id,
                ts=effective_ts,
                side=side,
                price=avg_price,
                size=filled,
                fee=fee,
                requested_size=requested_size,
                fully_filled=filled >= requested_size - 1e-9,
            )
        )

    def _record_fill(self, order: MakerOrder, fill_size: float, ts: int) -> None:
        notional = order.price * fill_size * self.contract_size
        rebate = -self.fee_rate * notional
        if order.side == BID:
            self.inventory += fill_size
            self.cash -= notional
        else:
            self.inventory -= fill_size
            self.cash += notional
        self.cash += rebate
        self.fills.append(
            Fill(
                order_id=order.order_id,
                ts=ts,
                side=order.side,
                price=order.price,
                size=fill_size,
                rebate=rebate,
            )
        )
