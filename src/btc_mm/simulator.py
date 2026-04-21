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

        self.book = OrderBook()
        # `orders`  : every order ever placed (kept for post-hoc inspection)
        # `_alive_orders` : active subset (hot-path — iterated on every trade)
        # Splitting avoids O(N_total) scans over cancelled/filled orders.
        self.orders: dict[int, MakerOrder] = {}
        self._alive_orders: dict[int, MakerOrder] = {}
        self.fills: list[Fill] = []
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

    # ------------- backtest-loop API -------------

    def step_to(self, ts: int) -> None:
        """Flush pending actions whose effective_ts <= ts."""
        while self._pending and self._pending[0][0] <= ts:
            effective_ts, _, kind, payload = heappop(self._pending)
            if kind == "place":
                self._do_place(effective_ts, *payload)
            else:
                self._do_cancel(*payload)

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
