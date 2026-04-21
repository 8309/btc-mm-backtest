# BTC-MM-Backtest — Project Context

> **Pause Notice (`2026-04-21`)**
>
> 本项目当前处于暂停状态。继续之前，请先读 [`docs/pause-summary-2026-04-21.md`](docs/pause-summary-2026-04-21.md)。
>
> 下面大量内容记录的是研究过程中的阶段性工作上下文，其中“`MidPrice s=20 @ $500k` 是 SR 王 / final”的说法已经**不是当前最终结论**。后续连续日 / full-month 证据表明：无 cap 的对称双边做市会出现 inventory blow-up，恢复工作时应从 `capped baseline + daily stop` 以及对应 sweep 结果继续，而不是从旧的 1h winner 直接出发。

OKX `BTC-USDT-SWAP` 永续合约做市策略回测（2026-01 全月数据）。

## 标的与经济参数

| 参数 | 值 |
|---|---|
| Exchange / Symbol | OKX `BTC-USDT-SWAP` 永续 |
| 数据窗口 | 2026-01-01 → 2026-01-31（UTC） |
| Tick size | **0.1 USDT** |
| Contract size | **0.01 BTC / 张** |
| Maker rebate | **-0.5 bps**（= +0.5 bps 收入） |
| 资金量 | **10,000 USDT** |
| Turnover 门槛 | **> 500×/月** （尚未确认是硬门槛还是软目标） |
| 评估指标 | **Sharpe + Calmar**（权重未明确） |

## Latency 假设（任务方确认，colo 场景）

三段独立可调，simulator `MakerSimulator` 构造参数：

| 参数 | 默认（ms） | 来源 |
|---|---:|---|
| `md_latency_ms` | **0.25** | 任务方："推送信号 250 μs" |
| `logic_latency_ms` | **1.0** | 任务方："判断到 send() 1 ms" |
| `network_up_latency_ms` | **0.25** | 对称网络假设（可问确认） |
| **总延迟** | **1.5 ms** | |

**Sensitivity sweep**：`{0.5, 1, 1.5, 3, 5, 10}` ms × 各策略，作为最终报告的一节。

**注意**：OKX parquet 的 `ts` 是 1 ms 粒度，sub-ms latency 差异 (1.25 vs 1.5) 在仿真里看不出。

## 数据布局

```
data/raw/
├── ob      -> /Volumes/Backup/btc-backtesting/okx ob btc 2026-01       (13 GB, 31 tar.gz)
└── trades  -> /Volumes/Backup/btc-backtesting/okx trades btc 2026-01   (502 MB, 31 zip)

data/processed/   # 内置盘真实目录
├── ob/YYYY-MM-DD.parquet       (31 files, 13.7 GB 总, long format)
├── trades/YYYY-MM-DD.parquet   (31 files, 390 MB)
└── eda/bbo_1s_<DAY>.parquet    (EDA 用的 1s BBO 缓存)
```

**⚠️ 时区陷阱**：
- `trades/*` 文件名用 **SGT（UTC+8）日期** → `2026-01-01.zip` 覆盖 UTC `Dec 31 16:00 → Jan 1 16:00`
- `ob/*` 文件名用 **UTC 日期** → 正常
- UTC 单日完整 trades 要读**两个** SGT 文件（`01-01` + `01-02`）并按 ts 过滤

## Python 环境

本项目用 **Python 3.11 venv**（非 micromamba，因为 solver 有 `__osx` 坑）：

```bash
# 创建（一次性，已做）
~/micromamba/envs/quantlint-py311/bin/python -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 日常
source .venv/bin/activate        # 或直接 .venv/bin/python
.venv/bin/pytest tests/
```

**注意**：`numba` 在可选 `[sim]` extra 里（llvmlite 在 Apple Silicon 上 wheel 编译失败），Phase 5 性能优化再装。

## 代码结构

```
src/btc_mm/
  ingest.py      # CLI: raw → parquet
  orderbook.py   # L2 replay (iter_events, OrderBook) + predicate pushdown (§20.4)
  simulator.py   # MakerSimulator（3段 latency + queue + PnL）
  strategy.py    # Strategy ABC + MidPriceStrategy (P2) + MicropriceEventDrivenStrategy (P3) +
                 # InventoryAwareStrategy (P4) + MultiLevelSkewStrategy (P5/P5b/P5.1)
  backtest.py    # merged_events + run_backtest（ts predicate 透传到 iter_events）
  metrics.py    # Sharpe / Calmar / drawdown / turnover / adverse fill

tests/           # 109 tests across 5 modules
notebooks/       # EDA + 各 phase 对比脚本（test_phase5_parallel / test_phase51_parallel / test_phase51_sweep）
results/         # phase4_v2 / phase5 / phase5b / phase51 / phase51_sweep parquet
docs/setup-log.md   # 完整过程记录（22 节）
```

## 关键策略参数（已调优的默认值）

| 策略 | 关键参数 | 备注 |
|---|---|---|
| ⭐⭐⭐ **SR 王**（final） | `MidPriceStrategy(size=20)` @ **$500k** | **SR 0.93**, lvg 4.80×, ROI 0.84%/8h, sum $4,205/8h（§20.12）|
| 🔥 激进版 | `MidPriceStrategy(size=50)` @ $500k | SR 0.90, lvg 8.97×, ROI 1.69%/8h, sum $8,467/8h |
| 🛡 保守版 | `MidPriceStrategy(size=20)` @ $1M | SR 0.93, lvg 2.40×, ROI 0.42%/8h（资金使用率低）|
| 中间版 (R5) | `MidPriceStrategy(size=5)` @ $100k | SR 0.80, lvg 8.14×（§20.10 发现；现已被 s=20 超越）|
| 老 baseline | `MidPriceStrategy(size=1)` @ $10k | SR 0.65 —— 初版 baseline（§17）|
| MicropriceEventDrivenStrategy | `size=1`, thresh=0.1 | 依赖 colo latency，多 regime SR 0.34 |
| InventoryAwareStrategy P4 hard | `max_position_contracts=10` | 0/8 wins 已证明失败（§17）|
| MultiLevelSkewStrategy P5.1 D4 | `n_levels=1`, `ofi_bias_coef_ticks=0.6`, cap=900/1500 | SR 0.62 —— Phase 5 最佳但仍 < baseline s=20（§20.10）|

## 当前结论（Phase 0-5.2 全流程完，2026-04-20 最终更新 §20.12）

**⚠️ 单维度参数扫易陷 local optimum**。Phase 0-5.2 一路 sweep 5 个维度（策略 × size × capital × cap × OFI × regime），最终 **SR 王 = MidPriceStrategy(size=20) @ $500k**。

### Final SR 排名（生产可接受，lvg ≤ 10×）

| 排名 | 策略 | Capital | SR | Lvg | ROI/8h | Sum/8h | 月化粗估 | 出处 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 🥇 | **MidPrice s=20** | **$500k** | **0.93** | **4.80×** | 0.84% | $4,205 | ~76% | §20.12 |
| 🥈 | MidPrice s=20 | $1M | 0.93 | 2.40× | 0.42% | $4,205 | ~38% | §20.12 |
| 🥉 | MidPrice s=30 | $500k | 0.91 | 6.31× | 1.12% | $5,580 | ~101% | §20.12 |
| 4 | MidPrice s=50 | $500k | 0.90 | 8.97× | 1.69% | $8,467 | ~152% | §20.12（激进）|
| 5 | MidPrice s=5 | $100k | 0.80 | 8.14× | 1.15% | $1,149 | ~103% | §20.10（中间版）|

### SR 王位更迭史（全程）

```
§17 multi-hour (10k baseline)     SR 0.65  MidPrice s=1 @ 10k
§18 P4v2 attempt                  SR 0.65  baseline 守擂成功
§20.5 P5.1 sweep @ 10k            SR 0.65  baseline 再次守擂
§20.10 Phase 5.2 @ 100k           SR 0.80  ⬆ MidPrice s=5 @ 100k
§20.11 size stress s∈{1..15}      SR 0.91  ⬆ MidPrice s=15 @ 100k (未饱和)
§20.12 size extension s∈{3..50}   SR 0.93  ⬆⭐ MidPrice s=20 @ 500k (峰值)
```

### 核心洞察（最终版，7 条）

1. **3D sweep 才发现真相**：strategy × size × capital 三维一起调。单维度 sweep 把 size=1 @ 10k 当"最优"，错了整整 43 个 SR 相对差距。
2. **Phase 5 家族全程输给 baseline**：无论 10k 还是 100k，无论 cap 松紧，OFI 变体 SR 都比同等 size 的 baseline 低。
3. **Phase 5 size 放大是毒药**：R5 s=5 SR 0.80，但 D3 OFI + s=5 **SR 从 0.46 崩到 -0.35**。信号在 size 放大下被 adverse selection 淹没。
4. **SR 饱和点来自 market depth，不是 adverse selection**：§20.12 显示 fills/contract 从 s=1 的 10,143 衰减到 s=50 的 704（6.9% 相对 s=1）。SR 在 s=20 达峰 0.93，之后持平略降——book 顶端撑不住更大 size。
5. **Capital 是隐藏维度**：capital 不改变 sim 行为，只改变 lvg 分母和 ROI% 分母。SR 与 capital 无关，但"生产可行性"完全由 capital 决定。后处理分析比 2D sweep 省 5×（§20.12.2）。
6. **Polars 向量化对这个 workload 无用**（§20.11.4-7）：不是所有优化都靠谱。Python event loop 瓶颈在 iteration overhead 而不是 dict BBO 查询。Cython 才是正道（没做）。
7. **教训**：reality check 必须 3D+ sweep。profile-driven 优化 >> intuition-driven rewrite。

### 推荐实盘方案（§20.12 最终版，盖棺定论）

**🎯 首选**：`MidPriceStrategy(size=20, requote_ms=100)` @ **$500,000 USDT**
- SR 0.93（Phase 0-5.2 最高）
- Max Lvg 4.80×（健康，远低于 10× 红线）
- 月化 ROI ~76%（粗估，需实盘校准）
- Max DD $7,592 = 1.5% of capital
- **风控外挂**：daily loss stop -$10,000 + max_inv=3,000 contracts + §19 其余 5 kill switch

**🛡 保守版**：`s=20 @ $1M` — SR 同，lvg 2.40× 极低，ROI ~38%，适合闲置资金多场景

**🔥 激进版**：`s=50 @ $500k` — SR 0.90，lvg 8.97×（临界），月化 ~152%，需激进 margin + 更快 kill switch

**给任务方的答卷**：
- **Strategy**：MidPriceStrategy s=20，接 BBO 对称挂单，requote 100ms
- **Capital**：$500,000 USDT（首选）或 $1M（保守）
- **风控**：外挂 7 kill switch（§19），**特别注意** daily_loss -$10k + max_inv 3,000
- **预期**：SR 0.93 / Max DD $7,592 / 月化 ~76%
- **风险披露**：4.80× peak lvg 适配标准 margin；D14/D30 趋势日单小时 $2-3k drawdown 正常
- **Phase 5 家族不推荐**：所有 OFI/skew/cap 变体在整个 parameter space 都输给 baseline s=20
- **不建议做 size > 50 的继续实验**：§20.12 已证明 SR 在 s=20 达峰，再大只是 PnL 绝对值涨+更高 lvg

## 待问任务方 / 待确认

- [ ] Turnover 500×/月 是**硬门槛**（不达标 fail）还是**软目标**？**→ 目前按软目标处理**
- [ ] Sharpe vs Calmar 评估权重？**→ 已按 SR 主 metric 优化**
- [ ] `network_up_latency_ms=0.25` 对称假设 OK 吗？
- [ ] baseline 21× lvg 可接受吗？若不可，愿意接受 SR 从 0.65 降到 0.14 换 lvg 到 5× 吗？（Phase 5.1 D 的 tradeoff）

## 下次会话重要提醒

- 后台任务启动**必须加 `-u`**（Python unbuffered），且用 `> log.file 2>&1 &` 不要 pipe 到 tail（会被 buffer 吞，§18 血泪教训）
- ⭐ **最终 SR 王 = MidPrice s=20 @ $500k**（§20.12），SR 0.93，lvg 4.80×，月化 ~76%
- 🚫 **千万不要再把 "size=1 baseline" 或 "s=5 @ 100k" 当默认最优**——都已被 s=20 @ 500k 超越
- **Phase 5 家族全输**（§20.5 + §20.10 + §20.11 + §20.12 都验证）：OFI/skew/cap 任何变体在任何 parameter combo 下都输给 baseline size=N。**不要再调 P5 参数**
- ⚠️ **3D+ sweep 纪律**：strategy × size × capital 至少三轴。单维度 sweep 多次把"局部最优"当"全局最优"骗了 Phase 2-5.1 全部回归测试
- **Polars 向量化 sim 失败**（§20.11.4-7）：Stage 6 门槛 0.93-1.04×，没达 2×。**不要再尝试纯 polars 路线**。要真加速走 Cython
- ⚠️ **Profile 先于 Optimize**：§20.11.5 的反面教材——凭感觉判断瓶颈（BBO 查询）错了，实际瓶颈在 Python iteration overhead
- **SR 饱和点 = s=20**（§20.12）：market depth 决定。不建议做 s > 50 的实验
- **Capital 是暗维度**：不影响 sim 行为，只改 lvg/ROI 分母。post-hoc 分析一次 sim 看多 capital 视角最省
- 若任务方要求"更激进 alpha"：**不是再调 sizing**（已到 SR 0.93 天花板），而是**换 alpha source**（queue-reactive、price impact model、trade burst signal）
- **预算 budget**：2026-04-20 perf pass 后（§21.3）单 config 1h 窗口 ~2s（原 ~5–8s），重窗口 / 多 config sweep 应等比例缩短 ~3×。具体数字要重测。
- **Profile 优先于重写**：§21.3 教训——用户问"要不要用 C 全量重写"，profile 发现 sim+strategy 自身 < 5%，真正热点 76% 在 `iter_events` + `max/min`，Cython 三步即拿到 3×。不 profile 就改写是 §20.11.5 覆辙
- 实盘前 7 个 kill switch 必须上（§19）；size 必须 round 到整数合约（§21 欠债）
- **118 tests 全过**（含 9 个 vectorized sim tests），code clean
- 完整决策过程与数据见 [docs/setup-log.md](docs/setup-log.md)（22 节，关键节 §17 / §18 / §19 / §20 / §20.10 / **§20.12 最终结论**）
