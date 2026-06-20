# BTC Market-Making Backtest / BTC 做市策略回测

> **状态 / Status (2026-06-20)**
>
> 项目已完成两轮研究，目前没有找到可直接用于实盘的稳定盈利策略。
>
> Two research rounds are complete. No robust, production-ready profitable strategy has been found.

本项目使用 2026 年 1 月 OKX `BTC-USDT-SWAP` 的逐笔成交与 L2 order book 数据，研究高换手做市策略、库存风险和逆向选择。

This project uses January 2026 OKX `BTC-USDT-SWAP` trades and L2 order-book data to study high-turnover market making, inventory risk, and adverse selection.

## 最新结论 / Current Findings

- 早期 `8 x 1h` 窗口中，`MidPriceStrategy(size=20)` 在 `$500k` 资金下累计约 `+$4,205`，但这个结果没有延续到更长区间。
- 无库存上限的 14 天连续回测约亏损 `-$211.8k`。
- 带库存上限的全月基线约亏损 `-$485,597`。
- 事后加入每日 `$10k` 止损后，全月结果仍约为 `-$56,915`，不能视为有效盈利策略。

- In the early `8 x 1h` windows, `MidPriceStrategy(size=20)` produced about `+$4,205` on `$500k`, but the result did not survive longer evaluation.
- The uncapped 14-day continuous run lost about `-$211.8k`.
- The capped full-month baseline lost about `-$485,597`.
- A post-hoc `$10k` daily stop improved the full-month result to about `-$56,915`, but did not produce a viable profitable strategy.

## 二轮研究 / Second Research Round

第二轮加入了：

- 主动 taker 成交、手续费、延迟、滑点和部分成交模拟
- `LayeredQuoteStrategy` 多层报价策略
- `TrendTakerOverlayStrategy` 趋势识别与主动减仓策略
- 趋势窗口和关键亏损日的专项测试脚本

The second round added:

- Active taker fills with fees, latency, slippage, and partial-fill reporting
- The multi-level `LayeredQuoteStrategy`
- The trend-aware inventory-reduction `TrendTakerOverlayStrategy`
- Focused scripts for trend windows and critical loss days

在 4 个选定的趋势型一小时窗口中，balanced TrendTaker 的累计 PnL 为 `-$3,552.72`，峰值库存约 `$987.61`；同一组窗口中的 MidPrice s20 为 `-$19,393.22`，峰值库存约 `$2,990.41`。这说明主动减仓明显降低了库存暴露，但样本很小，且结果仍为亏损。

Across four selected trend-heavy one-hour windows, balanced TrendTaker produced `-$3,552.72` with peak inventory of about `$987.61`; MidPrice s20 produced `-$19,393.22` with peak inventory of about `$2,990.41`. Active inventory reduction materially reduced exposure, but the sample is small and remained unprofitable.

## 回测系统 / Backtesting System

- L2 snapshot 与增量 order book 重建
- maker 队列位置、延迟和成交判定
- taker 主动成交与交易成本模拟
- 库存上限、skew、止损和趋势减仓
- PnL、Sharpe、Calmar、CVaR 与逆向选择分析
- 热路径优化、Cython order-book 更新和增量 BBO

- L2 snapshot and incremental order-book reconstruction
- Maker queue position, latency, and fill simulation
- Active taker execution and transaction-cost modeling
- Inventory caps, skew, stops, and trend-based inventory reduction
- PnL, Sharpe, Calmar, CVaR, and adverse-selection analysis
- Hot-path optimization, Cython order-book updates, and incremental BBO

## 安装与测试 / Setup and Tests

需要 Python 3.11 或更高版本。建议使用独立虚拟环境。

Python 3.11 or newer is required. An isolated virtual environment is recommended.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest -q
```

主要实验脚本位于 `notebooks/`，例如：

Representative experiment scripts are stored in `notebooks/`, including:

```text
test_layered_critical_days.py
test_layered_trend_windows.py
test_trend_taker_overlay_sweep.py
test_trend_taker_overlay_windows.py
```

## 数据 / Data

原始 trades、L2 order book 和大型 parquet 缓存均保存在本地并被 Git 忽略，不包含在 GitHub 仓库中。仓库只保留代码、测试、研究文档和少量结果文件。

Raw trades, L2 order-book files, and large parquet caches are stored locally and excluded from Git. GitHub contains the code, tests, research notes, and a small set of result artifacts only.

## 目录 / Repository Layout

```text
src/btc_mm/    回测引擎与策略 / engine and strategies
tests/         单元测试 / unit tests
notebooks/     实验脚本 / experiment scripts
results/       小型结果文件 / small result artifacts
docs/          研究总结与实验目录 / research notes and experiment catalog
data/          本地数据目录 / local data directories
```

## 详细记录 / Detailed Notes

- [第一轮暂停总结 / First-round pause summary](docs/pause-summary-2026-04-21.md)
- [实验目录 / Experiment catalog](docs/experiment-catalog.md)

本仓库用于研究和回测，不构成投资建议，也不应在未经额外验证的情况下用于实盘交易。

This repository is for research and backtesting only. It is not financial advice and should not be used for live trading without substantial additional validation.
