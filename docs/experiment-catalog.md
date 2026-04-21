# Experiment Catalog — 2026-04-21 snapshot

本项目自 Phase 0（2026-03-xx）到暂停点（2026-04-21）的全部回测实验清单。
每一条给出**脚本路径 · 研究目的 · 策略与参数 · 资金 · 数据窗口 · sweep 维度 · 产出文件 · 结论**。

> **重要前置**：
> - [CLAUDE.md](../CLAUDE.md) 顶部已声明"§20.12 SR 王"结论不是最终结论。
> - [pause-summary-2026-04-21.md](./pause-summary-2026-04-21.md) 是暂停时的单页总结。
> - 本文档是**事实清单**（每个实验跑过什么、看到什么），不重复暂停总结里的判断。

---

## 目录

| Phase | 主题 | 实验脚本数 | 资金 | 时间跨度 |
|---|---|---:|---|---|
| 0 | 烟囱测试、数据验证 | 2 | $10k | 1h |
| 1-2 | Baseline + latency sensitivity | 1 | $10k | 1h × 6 latency |
| 2-4 | 多 regime + inventory 管理 | 6 | $10k | 1h / 8win / 24h |
| 4v2 | DrawdownStop 风控 | 3 | $10k | 1h / 8win |
| 5.0-5.1 | Multi-level / OFI / skew | 5 | $10k | 1h × 8win |
| 5.2 | Size × capital 扩展 | 3 | $100k / $500k | 1h × 8win |
| Full-month + risk | Daily-stop / skew / toxicity / σ-adaptive | 6 | $500k | 7 days / 14 days / 31 days |

---

## Phase 0 — Smoke & Data

| # | 脚本 | 目的 | 策略·参数 | 资金 | 窗口 | Sweep | 输出 | 结论 |
|---|---|---|---|---:|---|---|---|---|
| 0.1 | [notebooks/smoke_baseline_1h.py](../notebooks/smoke_baseline_1h.py) | 1h baseline 能跑通、全 metrics 落地 | `MidPriceStrategy(size=1, requote_ms=100)` | $10k | 1h 2026-01-01 00:00 UTC | — | console | 1h ≈ 2s，sanity 通过 |
| 0.2 | [notebooks/benchmark_vectorized.py](../notebooks/benchmark_vectorized.py) | Legacy vs vectorized sim 路径对比（D14 20:00 一小时）| `MidPriceStrategy(size=1)` | $10k | 1h 2026-01-14 20:00 UTC | legacy vs vec | console | 向量化提速 < 2×，不够（§21.3 后续用 Cython 取得 3×）|

---

## Phase 1-2 — Baseline + Latency Sensitivity

| # | 脚本 | 目的 | 策略·参数 | 资金 | 窗口 | Sweep | 输出 | 结论 |
|---|---|---|---|---:|---|---|---|---|
| 2.1 | [notebooks/latency_sweep.py](../notebooks/latency_sweep.py) | 三策略 × 六 latency 档位的稳健性矩阵 | P2 `MidPrice(s=1)` / P3 `Microprice(s=1, thresh=0.1t)` / P4 `InventoryAware(s=1, max=10)` | $10k | 1h 2026-01-01 00:00 | latency ∈ {0.5, 1, 1.5, 3, 5, 10}ms × 3 strats | [results/latency_sweep.parquet](../results/latency_sweep.parquet)（18 行）| P2 对 latency 最稳；P3 随延迟衰减最严重 |

---

## Phase 2-4 — Multi-Regime & Inventory 管理

| # | 脚本 | 目的 | 策略·参数 | 资金 | 窗口 | Sweep | 输出 | 结论 |
|---|---|---|---|---:|---|---|---|---|
| 3.1 | [notebooks/compare_phase2_vs_phase3.py](../notebooks/compare_phase2_vs_phase3.py) | P2 vs P3 单点对比 | P2 `s=1` / P3 `s=1, thresh=0.1t` | $10k | 1h 2026-01-01 00:00 | — | console | P3 < P2 |
| 3.2 | [notebooks/compare_phase3_vs_phase4.py](../notebooks/compare_phase3_vs_phase4.py) | P3 vs P4（硬 cap）| P3 `s=1` / P4 `InventoryAware(s=3, max_pos=10, hard)` | $10k | 1h 2026-01-01 00:00 | — | pickle + png | P4 lvg 受控但 PnL 极低 |
| 3.3 | [notebooks/fullday_phase2_vs_phase3.py](../notebooks/fullday_phase2_vs_phase3.py) | 24h 全天 P2 vs P3 | P2 `s=1` / P3 `s=1, thresh=0.1t` | $10k | 24h 2026-01-01 UTC | — | pickle + png | P2 稳胜 |
| 3.4 | [notebooks/fullday_phase4.py](../notebooks/fullday_phase4.py) | 24h P4 hard cap | `InventoryAware(s=1, max=10, hard)` | $10k | 24h 2026-01-01 UTC | — | pickle + png | peak_lvg ≤ 1×，但 PnL 低 |
| 3.5 | [notebooks/multi_hour_sample.py](../notebooks/multi_hour_sample.py) | 8 个跨 regime 窗口（calm/busy/weekday/weekend）| P2 / P3 / P4 均 s=1 | $10k | 8× 1h 分布全月 | windows × 3 strats | [results/multi_hour/summary.parquet](../results/multi_hour/summary.parquet)（24 行）| P2 均值 +$24/h 最优；P3/P4 全亏 |
| 3.6 | [notebooks/param_sweep.py](../notebooks/param_sweep.py) | 参数 grid demo | P3 `size × thresh` / P4 `size × max_pos` 各 2×2 | $10k | 1h 2026-01-01 00:00 | 4 个组合 | [results/param_sweep/demo.parquet](../results/param_sweep/demo.parquet)（4 行）| smoke pass，无胜者 |

---

## Phase 4v2 — DrawdownStop 风控

| # | 脚本 | 目的 | 策略·参数 | 资金 | 窗口 | Sweep | 输出 | 结论 |
|---|---|---|---|---:|---|---|---|---|
| 4v2.1 | [notebooks/test_phase4_v2_quick.py](../notebooks/test_phase4_v2_quick.py) | 2 窗口快测 DrawdownStop | DD 触发 ∈ {$25, $50, $100} | $10k | 2× 1h | 3 DD 档 × 2 win | console | 小亏损窗口上无收益 |
| 4v2.2 | [notebooks/test_phase4_v2.py](../notebooks/test_phase4_v2.py) | 8 窗口完整 | P2 / P4 hard / P4v2 DD=50/25 | $10k | 8× 1h | 3 strat × 8 win | console | P4v2 ≈ P2，**非改进** |
| 4v2.3 | [notebooks/test_phase4_v2_full.py](../notebooks/test_phase4_v2_full.py) | 剔除弱配置复核 | P2 / P4 hard / P4v2 DD=50/25 | $10k | 8× 1h | 3 strat × 8 win | [results/phase4_v2/](../results/phase4_v2/)（`comparison_3strat_8win.parquet` + `quick_2win.parquet`）| P4v2 仍不优于 baseline |

---

## Phase 5.0 / 5.0b / 5.1 — Multi-Level / Skew / OFI

| # | 脚本 | 目的 | 策略·参数 | 资金 | 窗口 | Sweep | 输出 | 结论 |
|---|---|---|---|---:|---|---|---|---|
| 5.0 | [notebooks/test_phase5_full.py](../notebooks/test_phase5_full.py) | Multi-Level skew + inside-spread MVP | `MultiLevelSkewStrategy(n_levels∈{1,3}, base_size=1, skew_coef=0.1t, inside_threshold=3t)` | $10k | 8× 1h | n_levels × 8 win | [results/phase5/comparison_phase5_8win.parquet](../results/phase5/comparison_phase5_8win.parquet)（16 行）| n=1/3 均弱于 P2 |
| 5.0b | [notebooks/test_phase5b_full.py](../notebooks/test_phase5b_full.py) | Skew 饱和修复 + taper cap | `MultiLevelSkew(max_skew=50t, max_pos_soft=15, max_pos_hard=25)` n_levels∈{1,2} | $10k | 8× 1h | 2 × 8 | [results/phase5b/comparison_phase5b_8win.parquet](../results/phase5b/comparison_phase5b_8win.parquet)（16 行）| sum_pnl ≈ -$517，**仍输 baseline** |
| 5.0b.p | [notebooks/test_phase5b_parallel.py](../notebooks/test_phase5b_parallel.py) | 上一个的并行化版本 | 同 5.0b | $10k | 8× 1h | 同 5.0b，并行 8 worker | 同 5.0b 输出 | 加速 3×，结论不变 |
| 5.1.p | [notebooks/test_phase51_parallel.py](../notebooks/test_phase51_parallel.py) | OFI 3 变体比较 | 无 OFI / OFI=0.3t / OFI=0.3t+taper_relief=0.5 | $10k | 8× 1h | 3 × 8 | [results/phase51/comparison_phase51_8win.parquet](../results/phase51/comparison_phase51_8win.parquet)（24 行）| OFI 无增益（sum_pnl ≈ -$72）|
| 5.1.s | [notebooks/test_phase51_sweep.py](../notebooks/test_phase51_sweep.py) | Cap × OFI 强度 sweep | cap_soft/hard ∈ {15/25, 30/50}；OFI ∈ {0.3, 0.6} | $10k | 8× 1h | 5 configs × 8 win | [results/phase51_sweep/comparison_sweep_8win.parquet](../results/phase51_sweep/comparison_sweep_8win.parquet)（40 行）| 所有 config 都输 baseline |

---

## Phase 5.2 — Size × Capital 扩展（"SR 王"出处）

| # | 脚本 | 目的 | 策略·参数 | 资金 | 窗口 | Sweep | 输出 | 结论 |
|---|---|---|---|---:|---|---|---|---|
| 5.2.a | [notebooks/test_baseline_size_sweep.py](../notebooks/test_baseline_size_sweep.py) | Baseline 在更大资金下的 size stress | `MidPrice(size ∈ {1,3,5,8,10,15})` | $100k | 8× 1h | 6 sizes × 8 win | [results/baseline_size/size_sweep_100k.parquet](../results/baseline_size/size_sweep_100k.parquet)（48 行）| size=15 8 窗口均值 +$411/h，SR 升到 0.91（§20.11）|
| 5.2.b | [notebooks/test_size_extension_sweep.py](../notebooks/test_size_extension_sweep.py) | 把 size 扩到 50，后处理多 capital 视角 | `MidPrice(size ∈ {3,5,10,20,30,50})` | 主 $500k（post-hoc 5 档）| 8× 1h | 6 sizes × 8 win，post-hoc capital ∈ {$100k,$250k,$500k,$1M,$2M} | [results/size_extension/size_sweep_extended.parquet](../results/size_extension/size_sweep_extended.parquet)（48 行）| **原"SR 王"**：s=20 @ $500k，8 窗口 sum_pnl +$4,205，SR 0.93，lvg 4.80×（§20.12）|
| 5.2.c | [notebooks/test_phase52_scale_sweep.py](../notebooks/test_phase52_scale_sweep.py) | Cap × size × OFI 折衷图 | 9 strats（base s∈{1,5}，D1-D5 cap 变体）| $100k | 8× 1h | 9 × 8 | [results/phase52/scale_sweep_100k.parquet](../results/phase52/scale_sweep_100k.parquet)（72 行）| R5 base（s=5 无 cap）+$1,149 最好，但绝对 SR 仍 < Baseline s=20 @ $500k |

---

## Full-Month 与 Rescue-Path 实验（暂停前最后一批）

> 所有实验都用 `MultiLevelSkewStrategy` 的参数化入口：`base_size=20`, `skew_coef=0`（除非 sweep 明确改），`cap_soft=1500`, `cap_hard=2500`, `OFI=off`, `requote_ms=100`，这是"**capped baseline**"的骨架。

| # | 脚本 | 目的 | 策略·参数（相对 capped baseline 的 diff）| 资金 | 窗口 | Sweep | 输出 | 结论 |
|---|---|---|---|---:|---|---|---|---|
| FM.1 | [notebooks/test_full_month_backtest.py](../notebooks/test_full_month_backtest.py) | "SR 王"单日独立 31 天复现 | `MidPriceStrategy(size=20, requote_ms=100)`**（无 cap）**| $500k | 31 days（部分完成 14 天）| 31 days parallel | [results/full_month/mid_s20_cap500k_PARTIAL_14days.parquet](../results/full_month/mid_s20_cap500k_PARTIAL_14days.parquet)（14 行）| 14 天累计约 **-$212k**，inventory 无约束日趋势爆仓（pause-summary §1）|
| FM.2 | [notebooks/test_full_month_capped.py](../notebooks/test_full_month_capped.py) | 加 cap 1500/2500 后的全月验证 | capped baseline | $500k | 31 days | 31 days | （输出路径同 full_month/） | capped baseline 是后续所有 rescue sweep 的对照 |
| IS.1 | [notebooks/test_inv_skew_sweep.py](../notebooks/test_inv_skew_sweep.py) | 线性 inventory skew 能否救 day 6/7 | `skew_coef ∈ {0.0, 0.005, 0.02, 0.05} ticks/contract` | $500k | 7 days 2026-01-01..07 | 4 skew × 7 day | [results/inv_skew_sweep/sweep_rbb-MINI-PRO-AHP.parquet](../results/inv_skew_sweep/sweep_rbb-MINI-PRO-AHP.parquet)（28 行）| **skew=0** 最好（sum_pnl ≈ **+$18,207**，7 天），任何 > 0 都更差 |
| SS.1 | [notebooks/test_sigma_skew_sweep.py](../notebooks/test_sigma_skew_sweep.py) | σ-adaptive 乘子是否能救 | `enable_sigma_adaptive=True`, `skew_coef ∈ {0.0, 0.005, 0.02, 0.05}` | $500k | 7 days | 4 × 7 | [results/sigma_skew_sweep/sweep_rbb-MINI-PRO-AHP.parquet](../results/sigma_skew_sweep/sweep_rbb-MINI-PRO-AHP.parquet)（28 行）| **全输** skew=0 baseline |
| TX.1 | [notebooks/test_toxicity_sweep.py](../notebooks/test_toxicity_sweep.py) | Toxicity filter：在 informed flow regime widen 报价 | `enable_toxicity=True`, `toxicity_threshold ∈ {0.0, 0.3, 0.5, 0.7}`, widen 5t, halflife 30s | $500k | 7 days | 4 threshold × 7 day | [results/toxicity_sweep/sweep_rbb-MINI-PRO-AHP.parquet](../results/toxicity_sweep/sweep_rbb-MINI-PRO-AHP.parquet)（28 行）| 无阈值超过 baseline +$18,207 |
| DS.1 | [notebooks/test_daily_stop_sweep.py](../notebooks/test_daily_stop_sweep.py) | 日内亏损止损（halt + flatten at opposite BBO + 2bps taker）| `enable_daily_stop=True`, `daily_stop_usdt ∈ {0 (no-stop), 10k, 15k, 20k, (25k/30k partial)}` | $500k | 7 days | 5 stops × 7 day（33/42 rows 已跑）| [results/daily_stop_sweep/sweep_rbb-MINI-PRO-AHP.parquet](../results/daily_stop_sweep/sweep_rbb-MINI-PRO-AHP.parquet)（33 行）| 7 天 sum：no-stop +$18,207 / $10k **+$49,179** / $15k **+$61,909** / $20k **+$51,975**；drag ≈ $500/halt |
| ID.1 | [notebooks/dump_intraday_pnl.py](../notebooks/dump_intraday_pnl.py) | 每日 1440 点分钟级 PnL 曲线 + fill 明细 | capped baseline（skew=0, cap=1500/2500）| $500k | **31 days**（全月 2026-01）| 31 days | [results/intraday_baseline/pnl_*.parquet + fills_*.parquet](../results/intraday_baseline/)（62 文件）| 全月 31 天 no-stop 合计 **-$485,597**（单日最差 -$126,378 day 31）|
| ID.2 | [notebooks/analyze_intraday_stops.py](../notebooks/analyze_intraday_stops.py) | 从 ID.1 曲线 post-hoc 模拟 stop | 纯分析工具，无 sim | — | 31 days | stop ∈ {10k…50k} | console | -$10k stop 31 天 **-$56,915**，-$15k → -$122k；最佳 -$10k 相对 no-stop 改善 +$428,682 |

---

## Parquet schema 速查

- **1h 窗口类**（phase5 / phase5b / phase51 / phase51_sweep / phase52 / baseline_size / size_extension）列：`window, strategy|size, fills, total_pnl, peak_lvg, max_dd, peak_inv, [notional_usdt, final_mid]`
- **单日窗口类**（inv_skew_sweep / sigma_skew_sweep / toxicity_sweep / daily_stop_sweep）列：`<sweep_key>, day, fills, total_pnl, return_pct, peak_lvg, peak_abs_inv, final_inv, max_dd_usdt, turnover_x, notional_usdt, rebate_usdt, intraday_sharpe, runtime_s, [halted]`
- **Full-month**：`day, fills, n_bid_fills, n_ask_fills, total_pnl, return_pct, peak_lvg, peak_abs_inv, final_inv, max_dd_usdt, turnover_x, notional_usdt, rebate_usdt, duration_h, intraday_sharpe, intraday_calmar, annualized_vol, runtime_s`
- **Intraday baseline**：`pnl_*.parquet` = `ts + pnl`（per 60s snapshot），`fills_*.parquet` = `order_id, ts, side, price, size, rebate`

---

## 关键"胜负"数字一览

| 窗口范围 | 配置 | sum_pnl | 备注 |
|---|---|---:|---|
| 8 × 1h | MidPrice s=20 @ $500k | **+$4,205** | 原 §20.12 SR 王（SR 0.93, lvg 4.80×）|
| 7 days | capped baseline (skew=0) | **+$18,207** | Rescue-path 所有方案的对照 |
| 7 days | skew=0.05 | -$279k（类似级别）| inv_skew_sweep 的 worst end |
| 7 days | σ-adaptive 最佳档 | 均 < baseline | sigma_skew_sweep 无胜者 |
| 7 days | toxicity threshold sweep 最佳档 | < baseline | toxicity_sweep 无胜者 |
| 7 days | daily_stop=$10k | **+$49,179** | drag $351（3 次 halt）|
| 7 days | daily_stop=$15k | **+$61,909** | drag $1,143（2 次 halt）|
| 7 days | daily_stop=$20k | +$51,975 | drag $1,077（2 次 halt）|
| 14 days | uncapped MidPrice s=20 | **-$211.8k** | full-month PARTIAL，inventory 爆仓 |
| 31 days | capped baseline no-stop | **-$485,597** | intraday dump 真 sim |
| 31 days | post-hoc daily_stop=$10k | -$56,915 | analyze_intraday_stops 推断 |
| 31 days | post-hoc daily_stop=$15k | -$122,459 | 仍亏 |

---

## 命名/目录备忘

- `results/<phase>/...parquet` 里的 `sweep_rbb-MINI-PRO-AHP.parquet` 的 `rbb-MINI-PRO-AHP` 是运行 host name，单机产出。
- 单日 sweep（inv_skew / sigma_skew / toxicity / daily_stop）都在 days 2026-01-01..07。
- `results/intraday_baseline/` 是本地可再生中间材料（按 pause summary 不会入库）。
- 全月 capped sim 是 [results/full_month/mid_s20_cap500k_PARTIAL_14days.parquet](../results/full_month/mid_s20_cap500k_PARTIAL_14days.parquet) （14 天 partial），之后 31-day 证据从 `intraday_baseline` 真实 sim 汇总而来。

---

## 还未做过的实验（下次重启建议清单）

从 catalog 对照 pause summary §"如果未来要重启"：

1. **capped baseline + daily_stop 的 31 天真实 sim**（不是 post-hoc 推断）——目前只有 post-hoc 和 7 天真实 sim
2. **Active unwind on skew saturation**（仓位打满时主动跨 spread 吃单平仓）——代码未实现
3. **Long-window flow detector**（1-5 min aggressor EWMA，对照失败过的 30s toxicity）——代码未实现
4. **Step-back quoting**（bid=bb-N·tick / ask=ba+N·tick 而不是贴 BBO）——代码当前 `inside_threshold_ticks=999` 等于永远贴 BBO，未做 step-back sweep
5. **BIG_WIN / BLOWUP / RANGE 分类后的 regime detector 前瞻性验证**（仅有 post-hoc shape 统计）

### 已试过的 A-S 家族（勘误）

`test_sigma_skew_sweep.py` 的 σ-adaptive skew 等价于**去掉时间衰减项的 Avellaneda-Stoikov**（"quasi-A-S"）：
```
regime = σ_fast² / σ_slow²
effective_skew = regime × skew_coef × inv   # ≈ q × γ × σ²
```
`skew_coef` 承担 γ 角色，`regime` 是 σ² 的自适应归一版——A-S 的 `inv × γ × σ²` 三项都在，只差 `(T-t)`（实务 MM 常省略）。该 sweep 所有 coef 档都输 skew=0 baseline，**A-S 族视为已被证伪**。
显式时间衰减变体在工程上近似于 daily stop，不另列。

