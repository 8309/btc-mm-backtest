"""Smoke test: baseline MidPriceStrategy on 1 hour of day-01, with full metrics.

Retail defaults: latency_ms=50, size=1 contract, capital=10k USDT.
"""
from __future__ import annotations

import time

from btc_mm.backtest import run_backtest
from btc_mm.metrics import compute_report
from btc_mm.simulator import MakerSimulator
from btc_mm.strategy import MidPriceStrategy

OB_PATH = "data/processed/ob/2026-01-01.parquet"
TRADES_PATHS = [
    "data/processed/trades/2026-01-01.parquet",
    "data/processed/trades/2026-01-02.parquet",
]
BBO_PATH = "data/processed/eda/bbo_1s_2026-01-01.parquet"

CAPITAL = 10_000.0
CONTRACT_SIZE = 0.01

# UTC 2026-01-01 00:00:00 → +1h
START = 1_767_225_600_000
END = START + 60 * 60 * 1000

sim = MakerSimulator(
    md_latency_ms=0.25,            # 推送信号 250μs（交易所 → 我）
    logic_latency_ms=1.0,          # 判断逻辑 + 本地 encode + send()
    network_up_latency_ms=0.25,    # 本机 → 交易所（对称网络假设）
    fee_rate_bps=-0.5,
    contract_size=CONTRACT_SIZE,
)
strategy = MidPriceStrategy(size=1.0, requote_ms=100)

print(f"config: md=0.25 + logic=1.0 + netup=0.25 = 1.5ms total latency, "
      f"size=1 contract, requote=100ms, capital=$10k")
print(f"window: 1 hour UTC {START} → {END}")
print()

t0 = time.time()
summary = run_backtest(
    sim, strategy,
    ob_path=OB_PATH,
    trades_paths=TRADES_PATHS,
    start_ts=START,
    end_ts=END,
    pnl_snapshot_ms=60_000,   # 1-min samples
    progress_every=None,
)
dt = time.time() - t0
print(f"elapsed {dt:.1f}s")
print()

report = compute_report(
    summary,
    capital_usdt=CAPITAL,
    contract_size=CONTRACT_SIZE,
    bbo_path=BBO_PATH,
    adverse_horizons_ms=(1_000, 10_000, 60_000),
)
print(report.pretty())
