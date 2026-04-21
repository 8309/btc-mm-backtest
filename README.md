# BTC Maker Strategy Backtest

> Status (`2026-04-21`): 本项目已暂停。请先读 [`docs/pause-summary-2026-04-21.md`](docs/pause-summary-2026-04-21.md)。
> 旧的 “`MidPriceStrategy(size=20) @ $500k` 是 SR 王” 结论只代表早期 1h sweep，不应再视为当前最终答案。

OKX BTC-USDT-SWAP 做市策略回测（2026-01 数据）。

## 任务约束

- 数据：1 个月 trades + L2 orderbook
- 费用：maker rebate **-0.5 bps**（taker 不交易）
- 换手：**> 500×/月**（≈17×/日）
- 指标：Sharpe Ratio、Calmar

## 数据

- Trades: `../okx trades btc 2026-01/BTC-USDT-SWAP-trades-2026-01-{DD}.zip` (31 天完整)
- Orderbook: **TODO** — 尚未获取，需从 OKX 历史数据或 tardis.dev 下载

## 目录

```
src/btc_mm/
  ingest.py       # 解压、解析 trades/ob 到 parquet
  orderbook.py    # L2 snapshot + delta 重建
  simulator.py    # maker 撮合模拟（队列位置、延迟、成交判定）
  features.py     # microprice / OBI / TFI / queue depletion
  strategy.py     # 报价逻辑：skew、库存、撤单
  backtest.py     # 主回测 loop
  metrics.py      # Sharpe / Calmar / CVaR / 逆选分析
data/raw/         # 原始 zip（gitignored）
data/processed/   # parquet 缓存（gitignored）
notebooks/        # 探索 / 诊断
results/          # PnL 曲线、报告（gitignored 大文件）
tests/            # 撮合器 unit test（关键）
```

## 推进路线

1. **L2 重建 + maker 撮合模拟**（地基）
2. 对称 mid 报价 baseline —— 应该亏钱，验证撮合真实
3. microprice + OBI 做 fair value —— 看逆选是否下降
4. 库存管理 + skew —— 冲 turnover & Sharpe
5. 参数调优 & 稳健性检验
