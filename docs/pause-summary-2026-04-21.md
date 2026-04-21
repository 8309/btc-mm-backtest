# Pause Summary — 2026-04-21

本项目在 `2026-04-21` 暂停。后续如果有人要重启，请**先读本文**，再去翻 [setup-log](./setup-log.md) 和旧结论文档。

## 一句话结论

我们没有找到一个足够可信的、可直接继续投入时间的 `BTC-USDT-SWAP` 顶层盘口小做市方案。

更具体地说：

1. 早期那条“`MidPriceStrategy(size=20) @ $500k` 是 SR 王”的结论，**只是 1h window sweep 里的局部胜利**，不能再当最终答案。
2. 连续天 / full-month 方向上，真正暴露出来的问题是 **inventory blow-up + adverse selection**，而不是“再把 skew 调精细一点就行”。
3. 现阶段最值得保留的路线不是继续调对称双边 BBO 做市，而是：**capped baseline + real daily stop**。但它只在 7 天子集上看起来有希望，**还没做 full-month validation**。

## 这次暂停前，我们真正确认了什么

### 1. 旧的“SR 王”不能直接用

`CLAUDE.md` 里那条 `MidPrice s=20 @ $500k` 的高 SR 结论，来自短窗口 / 分段 sweep。后续连续日验证显示：

- 无 cap 的 `MidPrice` 会在趋势日把 inventory 越滚越大
- 看起来漂亮的 1h 结果，并不能代表连续运行的存活性

`COLLAB.md` 里已经留下了这个反证：`MidPrice s=20 @ $500k` 在 full-month 连续模拟的前 14/31 天里，累计曾亏到约 `-212k`，根因就是 inventory 没被有效约束。

### 2. “单靠 skew 救回来”这条路基本被证伪了

我们把 7 天子集的 rescue path 系统试了一轮，结论相当一致：

- `results/inv_skew_sweep/sweep_rbb-MINI-PRO-AHP.parquet`
  - 线性 inventory skew 没救回来
  - `skew_coef=0.0` 的 cap-only baseline 反而最好，7 天 `sum_pnl ≈ +18,206`
  - 更强 skew 直接把结果推向更差
- `results/sigma_skew_sweep/sweep_rbb-MINI-PRO-AHP.parquet`
  - sigma-adaptive skew 也没有翻盘
  - 全部主配置都明显差于 `skew=0.0`
- `results/toxicity_sweep/sweep_rbb-MINI-PRO-AHP.parquet`
  - toxicity widen 确实有帮助
  - 但最好配置依然**没有超过** cap-only baseline

这几组结果合在一起，已经足够支持一个很朴素的判断：

> 问题不只是“skew 不够聪明”，而是这套顶层 BBO maker 框架本身就很容易被趋势和毒流击穿。

### 3. 目前唯一还值得认真验证的，是 `daily stop`

`results/daily_stop_sweep/sweep_rbb-MINI-PRO-AHP.parquet` 给出了当前最有希望的方向：

- 完整配置只有 `daily_stop ∈ {0, 10k, 15k, 20k}`
- `25k` 和 `30k` 在当前 parquet 里是**未跑完的 partial result**，不要拿来下结论

7 天子集上的完整结果里：

- baseline `daily_stop=0`
  - `sum_pnl ≈ +18,206`
  - `worst_dd ≈ 73,029`
- `daily_stop=20k`
  - `sum_pnl ≈ +51,976`
  - `worst_dd ≈ 32,870`

这说明：

- 真正有价值的不是把 quote 再挪半个 tick
- 而是**当日内亏损开始失控时，承认该停手，并且强制 flatten**

但这条线目前只是在 7 天子集上成立，**没有 full-month 证据**。暂停前不该把它包装成“已解决”。

## 研究层面的最终判断

如果继续研究，最该记住的不是某个参数，而是下面这几个更底层的判断：

1. `rebate` 很可能不足以稳定覆盖 `adverse selection`
2. `spread=1 tick` 的时候，所谓 maker “improve” 往往实际上已经接近 taker
3. 小做市商在主流 `BTC` 顶层盘口上，很可能没有太厚的纯双边做市空间
4. 再继续做大量参数 sweep，预期收益已经很低；除非 thesis 变了，否则大概率只是重复验证同一件事

所以暂停不是“项目做坏了”，而是**我们已经把现阶段最该知道的坏消息，尽量确认清楚了**。

## 工程层面的收获

这次暂停前，代码层面也不是零收获。

### 1. 仿真速度已经明显变快

`setup-log.md` §21.1–§21.3 记录了完整过程。结论是：

- 先做 profile，再做优化，是对的
- 通过轻量热路径优化 + `Cython` 化 `OrderBook.apply()` + BBO 增量追踪
- 1h 基准 workload 已从约 `15.7s` 压到约 `5.1s`
- 量级接近 **3× wallclock speedup**

这意味着如果未来有人要继续做 full-month validation，成本已经比之前低很多。

### 2. 真正热点已经比较清楚

现在最主要的瓶颈仍是：

- `iter_events`
- event dispatch / replay

而不是策略公式本身。也就是说，未来如果要再提速，重点应该放在 replay path，而不是继续折腾策略层微优化。

## 如果未来要重启，建议从哪里开始

只建议做下面这条最短路径：

1. 先读 `docs/setup-log.md` 的 §20.10 之后部分和 §21.* 性能记录
2. 读 `COLLAB.md` 里 full-month 反证那段
3. 从这些 notebook 开始：
   - `notebooks/test_inv_skew_sweep.py`
   - `notebooks/test_sigma_skew_sweep.py`
   - `notebooks/test_toxicity_sweep.py`
   - `notebooks/test_daily_stop_sweep.py`
4. 第一优先级不是新策略，而是：
   - 把 `capped baseline + daily stop` 做 full-month validation
   - 明确它到底只是 7-day 偶然，还是确实能稳定降低 blow-up risk
5. 如果 full-month 仍然不行，就别再围着同一个顶层 maker thesis 调参了，应该直接换 thesis

## 这次提交里保留了哪些证据

这次会把以下“小而关键”的实验产物留在仓库里：

- 各类 sweep notebook
- 小体积 parquet 结果：
  - `results/inv_skew_sweep/`
  - `results/sigma_skew_sweep/`
  - `results/toxicity_sweep/`
  - `results/daily_stop_sweep/`
- 文档和性能改造代码

这次**不会**把下面这些本地产物一起提交：

- `profiling/`
- `results/intraday_baseline/`

原因很简单：它们更像可再生的中间材料，不适合占用仓库历史。

## 最后一句

如果未来有人重启这个 repo，最重要的不是“把哪个参数再扫细一点”，而是先问一句：

> 我们到底是在试图修一个本来就很薄的顶层 BTC maker edge，还是已经该换成别的交易 thesis 了？

带着这个问题重开，会比继续机械调参更有价值。
