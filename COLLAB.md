# Multi-Machine Collaboration Setup

> Status (`2026-04-21`): 本项目当前已暂停。请先读 [`docs/pause-summary-2026-04-21.md`](docs/pause-summary-2026-04-21.md)。
> 本文档里关于多机 full-month backtest 的说明保留作历史记录，但恢复工作时应优先按 pause summary 的路线重新判断。

本项目目前 **full-month backtest 单机太慢**（~100 min for 31 days），用多台机器并行分摊工作。

## 🚀 Quick Setup（每台新机器）

```bash
# 1. Clone private repo
gh repo clone <USERNAME>/btc-mm-backtest
cd btc-mm-backtest

# 2. Create Python 3.11 venv（与 CLAUDE.md 一致）
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pip install sortedcontainers   # polars vectorized sim 需要

# 3. Sanity test
.venv/bin/pytest tests/ -q
# 预期: 118 passed
```

## 📦 Data 分发（~13 GB，不走 git）

因为 parquet 数据 13 GB 远超 GitHub 限制，**每台机器需要本地有 `data/processed/`**。

**选项 A**：从 machine 1（主机）rsync 过来（局域网 ~100 MB/s）
```bash
# 在 machine 2/3 上
rsync -avh --progress machine1:/Users/albert/coursework/projects/btc-mm-backtest/data/processed/ ./data/processed/
# 约 2-5 min LAN
```

**选项 B**：U盘转 parquet
```bash
# 从 U 盘拷 data/processed/ 到每台机本地
cp -r /Volumes/Backup/btc-mm-backtest-processed/* ./data/processed/
```

**选项 C**（最慢但 self-contained）：每台机从 raw tar.gz re-ingest
```bash
# 假设 U 盘每台机都能访问
ln -s "/Volumes/Backup/btc-backtesting/okx ob btc 2026-01" data/raw/ob
ln -s "/Volumes/Backup/btc-backtesting/okx trades btc 2026-01" data/raw/trades
.venv/bin/python -m btc_mm.ingest ob
.venv/bin/python -m btc_mm.ingest trades
# 约 30-60 min
```

## 🔀 分工方案：按 day 切片

`notebooks/test_full_month_capped.py` 默认跑所有 31 天。用我们新的 `--days` 切片参数拆分：

### 3 台机各跑 ~10 天

```bash
# Machine 1（主机，12 cores）
.venv/bin/python -u notebooks/test_full_month_capped.py --days 1-10

# Machine 2
.venv/bin/python -u notebooks/test_full_month_capped.py --days 11-20

# Machine 3
.venv/bin/python -u notebooks/test_full_month_capped.py --days 21-31
```

结果会写到 `results/full_month/capped_s20_cap2500_500k_daily.parquet`（每台机自己的 slice）。最后汇总：

```bash
# 把 machine 2/3 的 parquet 拷回 machine 1
scp machine2:/path/to/results/full_month/*.parquet ./results/full_month/_m2.parquet
scp machine3:/path/to/results/full_month/*.parquet ./results/full_month/_m3.parquet

# 合并（手动或写个 merge 脚本）
.venv/bin/python -c "
import polars as pl
dfs = [pl.read_parquet(p) for p in [
    'results/full_month/capped_s20_cap2500_500k_daily.parquet',
    'results/full_month/_m2.parquet',
    'results/full_month/_m3.parquet',
]]
merged = pl.concat(dfs).sort('day')
merged.write_parquet('results/full_month/merged_full_31days.parquet')
print(merged)
"
```

## 🔧 Git Workflow

代码的 diff 走 git：
```bash
# 所有机器 pull 最新
git pull

# 如果有代码改动（notebooks 新 sweep / 策略参数），commit 到 main 分支
git add -A
git commit -m "short msg"
git push

# 其他机器:
git pull
```

**不要 commit 的东西**（`.gitignore` 已处理）：
- `data/` - 数据（太大）
- `results/` - backtest 结果（太多、易冲突）
- `logs/` - 日志
- `.venv/` - 虚拟环境

## 📊 当前状态（2026-04-20）

- Phase 0-5.2 sweep 已做完，see `docs/setup-log.md` § 1-20.12
- **§20 发现**：MidPrice s=20 @ $500k 在 1h 样本看 SR 0.93，但 full-month 连续模拟 14/31 天亏 -$212k
- **原因**：MidPrice 无 inventory cap，trending 日 inventory 累积爆炸
- **当前实验**：`test_full_month_capped.py` 测 "MidPrice s=20 + cap=1500/2500"
- 未开始：完整 P5.1 D4 full-month backtest（cap + OFI + skew）

详见 `docs/setup-log.md §20.10-20.12`。

## 🎯 还要跑的 backtest（优先级）

| 优先级 | 策略 | 预期耗时（单机 12 cores）|
|---|---|---|
| P0 | ⭐ MidPrice s=20 + cap 1500/2500 @ 500k（当前实验）| 60 min |
| P0 | P5.1 D4 完整配置（cap + OFI + skew）| 60 min |
| P1 | MidPrice s=20 原版完整跑完（基线对照）| 60 min（前 14 天已部分跑完）|
| P2 | Latency sweep（已选策略 × 6 latencies × 31 days）| 6h 单机 |
| P3 | Phase 5.1 多个 cap levels full-month | 3-6h 单机 |

3 台机并行后大约 1/3 时间。

## 💡 下次开机查看

- `docs/setup-log.md` §20.12 是最后的正面结论（基于 1h window）
- §20.13（未写）会包含 full-month methodology bug 和修正后的结论
- `results/full_month/mid_s20_cap500k_PARTIAL_14days.parquet` = 被 kill 的 MidPrice 前 14 天（亏损证据）
