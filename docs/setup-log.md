# Setup Log

记录项目从 0 到 ingest 能跑通的每一步决策、命令、踩的坑。按时间顺序。

---

## 1. 项目目标（2026-04-17）

- 标的：OKX `BTC-USDT-SWAP` 永续合约
- 数据窗口：2026-01（1 个月）
- 策略类型：**maker only**，利用 -0.5 bps rebate
- 性能门槛：换手 > 500×/月（≈17×/日）
- 评估指标：Sharpe Ratio、Calmar
- 回测骨架：见 `README.md`，路线图从 L2 重建 → baseline → fair-value → 库存管理 → 调优

---

## 2. L2 orderbook 数据源决策

三选一：

| 选项 | 结论 |
|---|---|
| tardis.dev（付费） | 同交易所同合约，~$30–100/月，是正解 |
| 自建 WS 实时采集 | **排除** —— 今天是 2026-04，没法回收 2026-01 的数据 |
| Binance 免费数据（data.binance.vision） | **排除** —— 交易所不匹配，L2 模拟依赖本交易所 book queue，Binance 数据对 OKX 无参考价值；且 Binance 免费 futures 数据只有 bookDepth 周期快照，没有 incremental L2 deltas |

**最终**：用户已从其他渠道获取了 OKX L2 400 档数据，跳过 tardis 采购。

---

## 3. 原始数据清点

```
okx trades btc 2026-01/        31 个 .zip，共 ~490 MB
okx ob btc 2026-01/            31 个 .tar.gz，共 ~13 GB（压缩）
```

### trades 格式（.zip 内含 .csv）
```
instrument_name, trade_id, side, price, size, created_time
BTC-USDT-SWAP, 2072593940, buy, 87900.0, 111.37, 1767196800002
```
- `created_time`：ms epoch
- `side`：taker 方向

### ob 格式（.tar.gz 内含一个 .data，JSONL）
```json
{"instId":"BTC-USDT-SWAP","action":"snapshot|update","ts":"1767225600004",
 "asks":[["87593.1","818.6","35"], ...],
 "bids":[...]}
```
- OKX `books` 频道原始 WS 消息
- 每档三元组：`[price, size, num_orders]`（deprecated 字段已剔除）
- 首条 `snapshot` 给出 400 档全量，之后是 `update`（增量 diff，`size=0` 表示删除）
- `ts` 是 ms epoch **字符串**，需要 cast

---

## 4. 存储方案：U 盘 + 软链

### 背景约束
- 内置盘（233 GiB 总）剩 33 GiB 可用，85% 占用
- 解压后 ob 预计 70–100 GB JSONL，内置盘放不下
- 便携 SSD `/Volumes/Backup`（931 GiB，649 GiB 可用，最大 ~400 MB/s，exFAT 格式）

### 最终布局
```
/Volumes/Backup/btc-backtesting/
├── okx ob btc 2026-01/       # 13 GB，31 个 tar.gz
├── okx trades btc 2026-01/   # 502 MB，31 个 zip
└── processed/                # 预留给 parquet（未使用）
```

项目内软链：
```
data/raw/ob      -> /Volumes/Backup/btc-backtesting/okx ob btc 2026-01
data/raw/trades  -> /Volumes/Backup/btc-backtesting/okx trades btc 2026-01
data/processed/  # 真实目录放内置盘（读速快，回测迭代用）
```

### 迁移踩的坑

1. **U 盘目录名不一致**：我起初以项目名 `btc-mm-backtest` 在 U 盘找，实际用户已用 `btc-backtesting` 搬好 ob，浪费了几轮确认。教训：确认状态前先 `find` 再 `ls`。

2. **cp 不是 mv**：用户之前的搬运是 cp，内置盘源还在，需要手动 rm 才能回收 13 G 空间。

3. **exFAT AppleDouble**：cp 到 exFAT 会生成大量 `._BTC-USDT-SWAP-...` 的 metadata 小文件。ingest 的 glob 必须过滤 `._*`。

### 关键验证命令
```bash
# 校验 tar.gz 没坏（抽查）
tar -tzf file.tar.gz > /dev/null && echo OK

# 校验 zip 没坏
unzip -t file.zip > /dev/null && echo OK
```
抽样策略：首、中、尾 + 中间 2 个，5 个全过再动 rm。

---

## 5. Python 环境

### 决策：venv + pip（放弃 micromamba）

尝试过的 3 个方案：

1. **micromamba create -n btc-mm ...** → 失败
   - 报错：`__osx >=11.0 *, which is missing on the system`
   - 原因：micromamba 虚拟包 subdir 检测异常（系统实际是 macOS 15）
   - 没继续 debug，换方案

2. **系统 python3** → 失败
   - 系统 Python 3.10.8，项目要求 >=3.11

3. **借用现有 micromamba env 的 py3.11 + venv** → ✅
   ```bash
   ~/micromamba/envs/quantlint-py311/bin/python -m venv .venv
   .venv/bin/pip install -e ".[dev]"
   ```

### llvmlite / numba 坑

初次 `pip install -e ".[dev]"` 失败：
```
ERROR: Failed building wheel for llvmlite
```
原因：Apple Silicon 上 llvmlite 缺 wheel 要从源码编译，缺 LLVM 依赖。

**修复**：把 `numba` 从必需依赖挪到可选：
```toml
dependencies = [..., # 去掉 numba]
[project.optional-dependencies]
sim = ["numba"]  # 将来 simulator 需要时再装
```

ingest 阶段用不到 numba，延后解决。

### 最终依赖版本
- Python 3.11.14
- polars 1.39.3
- pyarrow 23.0.1
- typer 0.24.1

---

## 6. Ingest 设计决策

### Q1. OB schema：**long format**
```
ts: i64 (ms) | seq: u32 | action: str | side: str | price: f64 | size: f64 | num_orders: u32
```
- 每行 = 一档 level 更新
- 一个事件（snapshot/update）展开成多行

**为什么不用 wide format**（400 档展平成 1600 列）：
- 增量 update 通常只变 3–10 档，wide 要重建完整快照才能写一行，稀疏浪费空间
- 列爆炸影响 parquet 写入和压缩效率
- 策略 feature 只关心 top 5–20 档，long + polars groupby 足够

### Q2. 解压策略：**流式**

`tar -xzOf file.tar.gz | python` 管道进 ingest，不落地中间 `.data` 文件。

理由：
- 解开约 70–100 GB 中间文件，U 盘容量挤、exFAT 写慢
- ingest 一次性任务，写 parquet 后不再读 raw
- tar 解压 CPU 开销相对 JSON 解析可忽略

实现在 `src/btc_mm/ingest.py::_iter_book_events()` 用 `subprocess.Popen`。

### Q3. 输出布局
```
data/processed/
├── ob/2026-01-01.parquet
├── ob/2026-01-02.parquet
├── ...
├── trades/2026-01-01.parquet
└── ...
```
- 一天一文件，扁平（不用 Hive 分区），polars `scan_parquet("*.parquet")` glob 即可
- zstd level 3 压缩
- row group batched 50 万行

### Q4. AppleDouble 过滤
```python
_list_raw = lambda d, ext: sorted(
    p for p in d.iterdir()
    if p.name.endswith(ext) and not p.name.startswith("._")
)
```

---

## 7. Day-01 Smoke Test 结果

```
trades  2026-01-01: 1,234,903 trades, 5.7 MB, 0.5s
ob      2026-01-01: 5,420,651 events -> 50,992,298 rows, 256.2 MB, 105.4s
```

### 验证通过
- Schema 类型正确
- OB 首个 snapshot (seq=0) 有 800 行（400 bid + 400 ask）
- 最优价 bid 87593.0 / ask 87593.1，spread 0.1 USDT = 1 tick，BBO 合理
- OB 时间跨度正好 86,400 秒 = 1 整天（UTC）
- Trades buy/sell 分布均衡（631k / 603k）
- 一天 96 次 snapshot（每 15 分钟一次，WS 定期刷新）

### 全月预估
- trades: 31 × 0.5s ≈ **15 秒**
- ob: 31 × ~150s ≈ **60–75 分钟**
- 总 parquet 体积预计 12–18 GB（放内置盘）

---

## 8. 发现：两数据源时区错位 ⚠️

| 文件 | 时区基准 | 实际 UTC 范围 |
|---|---|---|
| `trades/2026-01-01.zip` | **UTC+8（北京/新加坡）** | Dec 31 16:00 → Jan 1 16:00 |
| `ob/2026-01-01.tar.gz` | **UTC** | Jan 1 00:00 → Jan 2 00:00 |

**影响**：全月 ingest 无损（31 天完整覆盖），但按"日"分析时两个文件不能直接对齐。UTC Jan 1 的完整 trades 需要 trades file `01-01` + `01-02` 合起来。

**处理方式**：ingest 保持现状（parquet `ts` 都是绝对 UTC ms，正确）。下游 loader 按 UTC 时间范围过滤即可，不另做 re-shard。

---

## 9. Latency 实测（2026-04-18）

任务方只说"retail 场景，自己测 latency"，所以实测了到 OKX 的真实网络延迟。

### 方法
- **ICMP ping** → `www.okx.com`：去 Cloudflare 边缘，和交易无关（参考）
- **HTTPS REST RTT** → `www.okx.com/api/v5/public/time`：过 CDN 回源
- **WS ping RTT** → `wss://ws.okx.com:8443/ws/v5/public`（发 `ping` 收 `pong`，30 次采样）

### 结果

| 层级 | RTT (ms) | 说明 |
|---|---|---|
| ICMP → Cloudflare edge | 4.1–5.6 (mean 4.87) | CDN 边缘，和 MM 无关 |
| HTTPS REST（新连接） | 63–170 | 含 DNS + TCP + TLS + 回源 |
| HTTPS REST（持久连接） | 48–92 (p50 53) | 真实 request RTT |
| **WS ping RTT** | **43.9–46.1 (p50 44.7)** | **最真实的 MM 延迟代理** |

WS 分布极紧（跨度 < 3 ms），说明 ISP 到 OKX 链路稳定，瓶颈是**地理距离**（OKX 机房在香港）。

### Retail 场景实测结论

- WS 单程 ≈ 22 ms
- 我这边是家宽 retail，无 VPS/colocation

### 但任务方后续澄清：**部署环境是 colo，不是 retail**

对方提供的时间预算：
- **推送信号 250 μs**（MD：交易所 → 我，含网络下行 + 解码）
- **判断加仓逻辑到发出下单 1 ms**（纯本机 CPU 时间，encode + send 调用）
- **网络上行（我 → 交易所）** 追问确认需要**单独算上**，按对称网络假设 ≈ 250 μs

**总 decision-to-effect 延迟 = 0.25 + 1.0 + 0.25 = 1.5 ms**

### Simulator 三段拆分

`MakerSimulator` 接受三个独立参数（都是 `float ms`）：

```python
MakerSimulator(
    md_latency_ms=0.25,            # 交易所 → 我
    logic_latency_ms=1.0,          # 本机 CPU
    network_up_latency_ms=0.25,    # 我 → 交易所
)
# sim.latency_ms = 1.5 (自动求和)
```

也可用单参数模式（sweep 扫总延迟时方便）：
```python
MakerSimulator(latency_ms=1.5)  # md=0, network_up=0, logic=total
```

**Sensitivity sweep** 计划：最终报告扫 `{0.5, 1.0, 1.5, 3, 5, 10}` ms 看 colo 范围内 PnL 曲线。

### 复现命令

```bash
# ICMP + HTTPS
ping -c 5 www.okx.com
curl -o /dev/null -s -w "total=%{time_total}\n" https://www.okx.com/api/v5/public/time

# WS ping（需要 websockets 包）
.venv/bin/pip install websockets
.venv/bin/python -c "
import asyncio, time, websockets, statistics
async def main():
    async with websockets.connect('wss://ws.okx.com:8443/ws/v5/public', ping_interval=None) as ws:
        await ws.send('ping'); await ws.recv()
        t = []
        for _ in range(30):
            t0 = time.perf_counter(); await ws.send('ping'); await ws.recv()
            t.append((time.perf_counter()-t0)*1000)
            await asyncio.sleep(0.05)
        return t
s = asyncio.run(main())
print(f'p50={statistics.median(s):.1f}ms p95={sorted(s)[int(0.95*len(s))]:.1f}ms')
"
```

---

## 10. Phase 1：撮合模拟器

### 设计要点

`MakerSimulator` 在 `src/btc_mm/simulator.py`，维持一个 mutable `OrderBook` 并处理 maker-only 撮合。

**核心模型（MVP，保守版）**：
- **队列位置**：挂单时记录 `queue_ahead` = 该档当前总挂单量
- **只有 trade 消耗 queue_ahead**（不给撤单 credit） → 这**低估 fill** 但不会虚高
- **Fill 判定**：trade 先消耗 queue_ahead，再吃我；支持 partial fill
- **PnL**：`cash + inventory × mid × contract_size`；rebate 立即加入 cash

### 3 段 latency 可配置
`md_latency_ms + logic_latency_ms + network_up_latency_ms = total`。Pending 动作堆（heapq）按 effective_ts 调度，每个事件前 `step_to(ts)` 刷新。

### 关键注意
- **数据粒度 = 1 ms**：sub-ms 的 latency 差异在仿真里看不出（如 1.25 vs 1.5 ms 结果一致）。
- **Inventory 浮点**：Phase 4 的 size 缩放可能产生 < 1 张，实盘需 round 到整数合约。

### Tests
`tests/test_simulator.py` 19 个测试覆盖：latency 延迟生效、queue 消耗、部分成交、side 对称、PnL 记账、参数校验。

---

## 11. Phase 2：Baseline（对称 mid 报价）

### 策略
`MidPriceStrategy`：时间驱动，每 `requote_ms` 撤单重挂 BBO 两侧。**无信号、无库存管理**。

### 1 小时 smoke 结果（day-01 00:00–01:00 UTC, latency=1.5ms, size=1）

```
Total PnL   +0.55 USDT  (= rebate 8.96 − 成交 PnL 8.41)
Sharpe      +1.75 (1 小时样本不可信)
Fills       1,756
Turnover    179k USDT (17.9× 本金/hour → ~13,000×/月外推)
Peak lvg    1.41×
Adverse 1s  +0.92 bps
```

**结论**（1h 版本）：rebate 刚好抵消 adverse，+$0.55 的边际盈利全靠 rebate。

### ⚠️ 但**全天数字完全反转**（见 §14 全天 reality check）

```
                1 小时         全天 24h
PnL:           +0.55    →    -673.82 USDT    (= -6.74% of 10k)
Sharpe:        +1.75    →    -25.98
Peak lvg:      1.41×    →    11.48×          ← 爆仓级
Final inv:     -6       →    -78.4 contracts
Turnover:      17.9×    →    510.4×（月外推 15,313×）
```

1h 是**温和时段 cherry-pick**。Baseline 在 17:30 UTC 爆发期堆库存到 129 张（$1.1M notional），触发 11.48× 杠杆，然后大亏。  
**无 Phase 4 风控，baseline 在 10k 本金下不可交付**。

### Size sweep（同窗口）

| size | fills | turn× | PnL | peak lvg | adverse/$ |
|---:|---:|---:|---:|---:|---:|
| 1 | 1756 | 17.9× | **+0.55** | 1.41× | 4.7 bps |
| 3 | 2849 | 48.7× | -2.86 | 4.11× | 5.6 bps |
| 10 | 4478 | 133× | -13.04 | 11.5× | 6.0 bps |
| 30 | 6248 | 300× | -128.75 | **36.7×** | 9.3 bps |

**两个发现**：
1. **Baseline 在 size=1 是全局最优**；size 往上每步 adverse/$ 恶化，PnL 线性恶化
2. **杠杆爆炸式增长**（size=30 → 36.7×），说明**任何 size 扩张必须先做库存风控**（Phase 4）

外推：baseline 在 10k 本金上 turnover 上限约 **13,000×/月**，微正 PnL。扩大只亏。

---

## 12. Phase 3：Microprice + 事件驱动

### 策略
`MicropriceEventDrivenStrategy`：
- Fair value = **microprice**（量加权，EDA 已证明 std 0.42 ticks 是强信号）
- 触发条件：**BBO 换档 OR microprice 变化 ≥ threshold**
- **Spread filter**：spread > N ticks 时 pause 两侧

### 1 小时对比（vs baseline, latency=1.5ms, size=1）

| 策略 | Fills | Turn× | PnL | Sharpe | adverse/$ | 净 bps/$ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1756 | 17.9× | +0.55 | +1.75 | -0.47 | +0.03 |
| Phase 3 thresh=0.3 | 2073 | 33.1× | +3.05 | +13.85 | -0.41 | +0.09 |
| **Phase 3 thresh=0.1** | **2268** | **28.4×** | **+4.77** | **+36** | **-0.33** | **+0.17** |

### 核心洞察

1. **同时在两个维度改善**（不是 tradeoff）：更多 turnover + 更低 adverse/$
2. **Tighter threshold 更好**（0.1 > 0.3）：更紧 = 更快重挂 = 更少 stale quote → 更低 adverse。这**完全依赖 colo latency**，retail 50ms 下会反向（撤不及时）
3. **Adverse 成本下降 30%**（0.47 → 0.33 bps/$）：microprice + 事件驱动的 alpha 来源

### 粗外推
```
Phase 3 @ 0.1:  0.17 bps × 28k× 月 turnover × 12 = 57%/年（未复利简单年化）
vs baseline:                                          = 4.7%/年
```

**Phase 3 约 10 倍 baseline 收益率**，但单小时样本 noise 主导，需全天验证。

---

## 13. Phase 4：Inventory 管理（MAX_POS + 可选 skew）

### 策略
`InventoryAwareStrategy` 继承 Phase 3，加 `max_position_contracts` 硬上限 + 两种模式：
- **hard**（默认）：`|inv| >= MAX_POS` 时停止加仓那一侧。纯风控。
- **linear**：size 线性缩放，到 MAX_POS 时归 0。主动均值回归。

### 1 小时结果（同 trending regime）

| 配置 | PnL | Peak lvg | adverse/$ |
|---|---:|---:|---:|
| Phase 3 size=1 无 cap | **+4.77** | 1.36× | -0.33 |
| Phase 4 hard size=1 max=10 | -4.37 | **0.96×** | -0.68 |
| Phase 4 hard size=3 max=10 | -20.74 | **1.10×** | -0.91 |
| Phase 4 hard size=3 max=20 | -20.90 | 1.99× | -0.84 |
| Phase 4 hard size=5 max=20 | -36.13 | 2.04× | -0.95 |
| Phase 4 linear size=1 max=10 | -6.61 | 0.64× | -0.80 |

### 核心发现：**Phase 4 是风控，不是 alpha**

1. **风控工作得很好**：
   - Baseline size=3 杠杆 4.11× → **Phase 4 size=3 杠杆 1.10×**（降 73%）
   - 同 size 下，Phase 4 把杠杆锁在 cap 以内

2. **但这小时 Phase 4 反而亏 PnL**：
   - 同 size=1：Phase 3 +$4.77 vs Phase 4 -$4.37
   - 原因：这 1 小时是**强趋势**（mid 涨 $53），让 inventory 自然漂移（Phase 3）反而是 MTM 友好的
   - Phase 4 强制 flatten → 被迫在**上涨中 buy low sell high → 逆趋势交易 → 亏**

3. **Linear skew 最糟**：主动缩 size 放大反趋势效应

### 结论 & 何时用

- **生产环境**：必须用 Phase 4 hard（没风控上实盘分分钟爆仓）
- **1 小时优化**：Phase 3 纯 alpha，Phase 4 损 PnL
- **全天 / 全月平均**：待数据（趋势和均值回归时段混合，Phase 4 可能打平或优）
- **Linear 模式**：在 mean-reverting regime 才赚，需要 regime detector 才能用

### Tests
`tests/test_strategy.py` 17 个测试覆盖 baseline、microprice 触发逻辑、spread filter、hard cap、linear skew。

---

## 14. ⚠️ Simulator 性能 bug + 全天 reality check

### Bug：O(N²) 扫描（2026-04-18 下午发现）

**现象**：Phase 3 全天跑了 2h 不出结果，log 0 字节，CPU 98% 占满。  
**诊断**：py-spy dump 看到栈在 `simulator.py:166` 的 list comprehension：
```python
candidates = [
    o for o in self.orders.values()      # ← 扫所有历史订单
    if o.is_alive and o.side == my_side ...
]
```
**根因**：`self.orders` dict 只 **add，never remove**。每次撤单/成交只设 `is_alive=False`，不 pop。Phase 3 每个 event 撤挂 2 张，全天 5M events → orders dict 累计 **~10M 条**。每笔 trade 扫整个 dict = 全天 `1.2M × 10M = 1.2 × 10¹³` 次比较。

### 修复

新增 `_alive_orders: dict[int, MakerOrder]` 只放活单：

| 事件 | 动作 |
|---|---|
| `_do_place` | 同时写 `orders` 和 `_alive_orders` |
| `_do_cancel` | `pop` from `_alive_orders`（保留 `orders` 做 post-hoc） |
| `on_trade` 成交耗尽 | `pop` from `_alive_orders` |
| `on_trade` 扫候选 | 只扫 `_alive_orders.values()`（活单数 ≤ 几十） |

### 修后性能

| 场景 | 修前 | 修后 |
|---|---:|---:|
| 1h baseline | 46 s | **15 s** |
| 1h P3 thresh=0.1 | 41 s | **25 s** |
| 全天 baseline | 跑不完（>2 h）| **5.8 min** |
| 全天 P3（估计）| 不可接受 | ~15-25 min |

### Reality check：全天 Baseline vs 1h

1h 温和时段的 baseline 数字严重误导。修 bug 后直接跑全天：

```
Duration       : 23.98 hours
Total PnL      : -673.82 USDT  (-6.74% of 10k capital)
Sharpe (annl.) : -25.98
Calmar         : -309.65
Max drawdown   : 795.23 USDT
Annl. vol      : 94.80%

Fills          : 49,998   (bid 24,425 / ask 25,573)
Turnover       : 5,103,732 USDT  = 510.4× capital  (月化外推 15,313×)
Rebate total   : +255.19
Trading PnL    : -929.00
Peak abs inv   : 129.3 contracts  (leverage 11.48×)
Final inv      : -78.4 contracts

Adverse 1s/10s/60s : 0.80 / 1.06 / 1.22 bps
```

**教训**：
1. **任何 1-hour 结论必须全天或 multi-regime 验证**。趋势爆发 / 低流动性时段对做市策略的影响是**数量级**的。
2. **Phase 4 不是 optional**。没风控的 baseline 在 10k 本金下**本金亏 6.7% / 日**，月化不可行。
3. **Turnover 510.4×/日 自然达到 500× 月化门槛**，证明 500× 是工业做市的自然流量。

---

## 15. Latency sweep 结果（2026-04-18）

6 个延迟点 × 3 策略 × 1 小时窗口（UTC 2026-01-01 00:00）：

### Net bps/$

```
strategy         0.5ms   1.0ms   1.5ms   3.0ms   5.0ms   10.0ms
P2 baseline     +0.029  +0.029  +0.031  +0.048  +0.035  +0.153
P3 micro        +0.215  +0.215  +0.168  +0.100  +0.185  +0.137
P4 hard size=1  -0.207  -0.207  -0.176  -0.033  +0.058  +0.147
```

### 三个发现

**1. 策略 >> latency**。P3 vs baseline 差距 ~0.17 bps；P3 内部 0.5ms 和 10ms 差距 ~0.08 bps。**"自己测 latency"的沙箱范围内，latency 不是决胜因素**。

**2. P4 随 latency 增大 PnL 变好**（反直觉）。  
趋势 1h 窗口里 P4 的 cap 强制 inventory 回归。低 latency = cancel 执行快 = 更积极逆势交易 = 更多亏。高 latency = cancel 不及 = 被迫持有 inventory 漂移 = 跟 P3 行为趋同 = 更少亏。  
**对应生产含义**：如果做 mean-reversion 类的 inventory 管理，colo 不是总是更好。

**3. Adverse_1s 几乎不随 latency 变**（0.80-0.92 bps）。  
说明 latency 影响的是**决策频率和库存路径**，不是 per-fill 质量。

### ⚠️ Caveats
- 单小时样本，Sharpe/PnL noise 主导
- 需全天 × latency sweep 才能下定论
- 1 ms 数据粒度下 sub-ms 差异看不出（0.5 vs 1.0 行完全一样）

---

## 16. 全天 Phase 3 + Phase 4：三策略的 Reality check 矩阵

### 三策略 full-day 2026-01-01 UTC

```
               Baseline      Phase 3         Phase 4 hard
               (mid+timer)   (micro+event)   (size=1 max=10)
───────────────────────────────────────────────────────────
PnL            -$673.82      -$1,419.79      -$373.64
Return         -6.74%        -14.20%         -3.74%
Sharpe         -25.98        -26.85          -124.27  (*注 1)
Max drawdown   $795.23       $1,770.79       $378.25
Annl. vol      94.80%        193.15%         10.99%
───────────────────────────────────────────────────────────
Fills          49,998        55,131          42,648
Turnover       510.4×        784.1×          612.8×
Rebate total   +$255.19      +$392.06        +$306.40
Trading PnL    -$929.00      -$1,811.85      -$680.04
───────────────────────────────────────────────────────────
Peak abs inv   129.3         281.5           **11.0**
Peak leverage  11.48×        **25.00×**      **0.97×**
Final inv      -78.4         -240.6          **-0.3**
───────────────────────────────────────────────────────────
Adv 1s         0.80 bps      0.91 bps        0.88 bps
Adv 10s        1.06          1.17            1.16
Adv 60s        1.22          1.36            1.30
```

*注 1：Phase 4 Sharpe -124 并非比 baseline 更差；是低 vol + 小负均值的数学表象。
实际 Phase 4 是唯一生产可用（杠杆 < 1×，drawdown 1/5 of P3）。*

### Phase 4 的 PnL 曲线是**直线下滑**（看 `results/fullday/phase4_hard_s1_m10.png`）

- 无 cliff（对比 baseline/P3 在 17h 后断崖）
- Drawdown 均匀累计到 -$370（对比 P3 的 -$1770 末段暴跌）
- Inventory 方波在 ±10 间高频振荡（cap 上下边界清晰）

**说明**：Phase 4 把"风控"和"alpha"解耦了。其 PnL 曲线**只剩纯 alpha**（rebate 累计 vs adverse 累计）。

### 关键结论：day-01 全天**所有 maker 策略都亏**

```
rebate 收入 ~$300/天 on 10k 本金
adverse 支出 ~$600-1800/天 取决于策略
差额 ~$300-1500/天 = 策略本身 alpha 不够
```

**含义**：
1. **colo + 10k 资金 + 1.5ms latency 做 pure maker 在 day-01 这种日子是负期望**
2. **Phase 4 只是把"风控失败+alpha 不足"拆出 alpha 不足部分**
3. **要赚钱需要 alpha 而不仅是风控** —— Phase 5 方向应是 regime filter / microprice 增强 / 选时段 pause

### Turnover 目标完成

| 策略 | 日 turnover × | 月外推 |
|---|---:|---:|
| Baseline | 510× | 15,313× |
| Phase 3 | 784× | 23,523× |
| Phase 4 | 613× | 18,384× |

**全部远超 500× 月门槛**。这个硬门槛在 colo 场景下**不是约束**。

---

## 17. Multi-hour reality check（**颠覆之前结论**）

Day-01 单日不代表全月。跨月 sample 8 个 1-小时窗口（diverse regimes）重新验证。

### 窗口设计
```
D1 00:00  day1 midnight        calm
D1 17:00  day1 17:00 UTC       17:30 spike (EDA 发现)
D7 08:00  day7 Asian/Euro      normal handover
D11 14:00 day11 Sunday         weekend low activity
D14 20:00 day14 US evening     high activity
D21 02:00 day21 Asian morning  moderate
D25 12:00 day25 Sunday midday  weekend quiet
D30 16:00 day30 end-of-month   peak activity (EDA 显示 154M events)
```

### 结果

| 窗口 | Baseline | P3 micro | P4 hard |
|---|---:|---:|---:|
| D1 00:00 | +0.55 | +4.77 | -4.37 |
| D1 17:00 | -128.43 | -149.53 | -74.98 |
| D7 08:00 | +93.25 | +44.60 | -16.17 |
| D11 Sun | -101.33 | -157.08 | -31.45 |
| D14 20:00 | +261.57 | +277.12 | -126.93 |
| D21 02:00 | +37.77 | +37.08 | -37.92 |
| D25 Sun | +2.79 | -102.61 | -18.67 |
| D30 16:00 | +56.92 | +241.62 | -204.33 |
| **Sum** | **+223.10** | **+195.97** | **-514.83** |
| Mean/h | +27.89 | +24.50 | -64.35 |
| Std | 120.91 | 165.33 | 69.08 |
| Win rate | **6/8** | 5/8 | **0/8** |

### 关键发现

**1. Baseline 跨 regime 平均最好**  
8 个窗口总 +$223，6/8 赚钱。外推 8h × 3 = 24h/day → +$670/天（如果有代表性）。
与 day-01 全天的 -$674 矛盾 → **day-01 特别坏**，不是代表性日。

**2. Phase 3 不是稳健 alpha**  
Sum +$196（比 baseline 少 $27）+ std 最高（$165）= 同样的平均 + 更大波动 = **worse Sharpe**。
1h 00:00 那个 "P3 最好" 是 cherry-pick 样本。

**3. Phase 4 hard 在每个 regime 都亏（0/8 正）**  
Sum -$515，平均 -$64/h。**cap inventory 的设计本身错了**。

### P4 hard 失败的根因（新理论）

**趋势市场里 P4 强制逆势交易**：
```
市场上涨 → ask fill 多 → inv 走空 → 到 -10 cap
到 cap 后只挂 bid，但市场还涨 → bid fill 在更高价 → 买高
(symmetric 情况市场下跌)

→ Cap 后每次"回归中心"都在不利方向成交
→ Rebate 被放大的 adverse 吃掉
```

**core insight**：**Inventory drift 是真实的 alpha 信号**（market flow imbalance），
P4 hard 把它砍掉，同时砍掉了上行收益和下行损失 —— 但上行被砍得更多（因为趋势市占比 > 反转市）。

### 教训

1. **单日 / 单小时数据都有偏**；跨 regime 采样才给真实画像
2. **"风控 = inventory cap" 是错设计**。真正的风控应按：
   - **PnL drawdown**（我赔了多少，不是持有多少）
   - **波动率**（市场疯了就 pause）
   - **一日最大亏损 kill switch**
3. **Baseline 很难超越**。复杂策略（P3/P4）加了假设 → 某些假设错了 → 整体更差

### 改进方向：Phase 4 v2

废弃 hard inventory cap，改为 **drawdown-based stop**：
```python
class DrawdownStopStrategy:
    # 当 cumulative PnL 从峰值回撤 > max_drawdown → 停止挂单
    # 当回撤恢复 → 重开
    # 不主动平仓，允许 inventory drift（尊重市场信号）
```

---

## 18. Phase 4 v2 实现 + sanity check（2026-04-19）

### 实现

新增 `DrawdownStopStrategy`（继承 `MicropriceEventDrivenStrategy`）：

```python
# src/btc_mm/strategy.py
def _decide_quotes(self, sim):
    mtm = sim.mark_to_market(sim.book.mid)
    if mtm > self._peak_mtm: self._peak_mtm = mtm
    drawdown = self._peak_mtm - mtm

    # 带 hysteresis 的 state machine
    if not self._paused and drawdown >= self.trigger_dd:
        self._paused = True           # 进入 pause
    elif self._paused and drawdown <= self.resume_dd:
        self._paused = False          # 退出 pause

    if self._paused: return None, None      # 不挂单
    return (sim.book.best_bid, self.size), (sim.book.best_ask, self.size)
```

关键参数：
- `trigger_drawdown_usdt`：进入 pause 的回撤阈值（默认 $50）
- `resume_drawdown_usdt`：恢复阈值（默认 $25，须 < trigger 形成 hysteresis）

+5 个 unit test 覆盖：normal quote / pause on trigger / resume on recovery / hysteresis 不翻转 / bad threshold 拒绝。全部 86 tests 通过。

### Quick sanity check（2 light windows）

**目的**：全量 8 × 5 = 40 configs 预估 1h+（重窗口 iter_events 要扫 16-20h），先用最轻的两个窗口（无扫描开销）快速验证 dd stop 方向对不对。

**窗口选择**：D1 00:00 calm（扫 1h）+ D21 02:00 Asia（扫 2h）= 最小扫描成本。

**策略**：baseline + P4 hard（参照）+ P4v2 三档阈值（25/12, 50/25, 100/50）。

**结果**：

| Window | max_dd | P2 baseline | P4 hard | dd=25/12 | dd=50/25 | dd=100/50 |
|---|---:|---:|---:|---:|---:|---:|
| D1 00:00 calm | $9 | +0.55 | -4.37 | +4.77 | +4.77 | +4.77 |
| D21 Asia AM | $41-63 | +37.77 | -37.92 | +30.47 | **+54.56** | +37.08 |
| **Sum** | | **+38.32** | **-42.29** | **+35.24** | **+59.33** | **+41.85** |
| Leverage (avg/max) | | 2.21/3.01x | 0.96/0.97x | 3.10/4.85x | 3.54/5.71x | 2.97/4.57x |

### 观察

**1. dd=50/25 是甜蜜点**（+55% over baseline）
- 在 D21 ($41-63 dd) 实际触发 pause → 避开继续亏损
- D1 calm ($9 dd) 从不触发 → 退化为纯 P3 event-driven

**2. D1 calm 三档 P4v2 完全一致（+4.77）** —— 因为 max_dd 才 $9，三个阈值（25/50/100）都不触发。这 +4.77 的优势**不是** drawdown stop 的功劳，而是继承自 P3 microprice 的收益（baseline 没用 microprice）。

**3. dd=25/12 过度敏感** —— trigger 太早把 P3 alpha 也 pause 掉（+35.24 < baseline +38.32）。

**4. dd=100/50 永不触发** —— D21 max_dd $63 < $100，退化成 P3 naked；$41.85 ≈ baseline。

**5. P4 hard 再次确认亏（0/2 wins）** —— 与 §17 全 8-window 的 0/8 吻合。系统性问题，不是采样噪音。

**6. 杠杆代价**：P4v2 dd=50/25 avg 3.54x / max 5.71x，显著高于 baseline（2.21/3.01x）。这是**设计代价** —— P4v2 接受 inventory 漂移作为 signal，只管 PnL 回撤不管仓位规模。

### 决策

基于 quick 结论跑完整 8 window，砍掉次优配置：
- 保留：baseline（参照） + P4 hard（参照，预期亏）+ dd=50/25（候选赢家）
- 砍掉：dd=25/12（过敏感）+ dd=100/50（阈值太高等于不用）

24 configs（3 × 8）替代原 40 configs，用时 **63.1 min**。结果 `results/phase4_v2/comparison_3strat_8win.parquet`，脚本 `notebooks/test_phase4_v2_full.py`。

### Full 8-window 结果（**颠覆 quick 结论**）

| Strategy | Sum | Mean | Median | Std | Wins | Avg Lvg | Max Lvg | Sharpe* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 🥇 **P2 baseline** | **+$223.10** | +$27.89 | +$20.28 | $120.91 | **6/8** | 8.2× | 21.0× | **0.65** |
| 🥈 P4v2 dd=50/25 | +$65.72 | +$8.21 | +$24.68 | $126.95 | 5/8 | 5.1× | 10.0× | 0.18 |
| ❌ P4 hard m=10 | **-$514.83** | -$64.35 | -$34.69 | $69.08 | 0/8 | 1.0× | 1.1× | -2.64 |

\*Sharpe ≈ mean / std × √8 (粗略年化一小时样本)

**Per-window 矩阵**:

| Window | Baseline | P4 hard | dd=50/25 | P4v2 vs baseline |
|---|---:|---:|---:|---:|
| D1 00:00 calm | +0.55 | -4.37 | +4.77 | +4.22 ✓ |
| D1 17:00 spike | -128 | **-75** | -101 | +27 ✓ |
| D7 handover | **+93** | -16 | +45 | -48 ❌ |
| D11 Sun | -101 | **-31** | **-180** | **-79 ❌❌** |
| D14 US eve | **+262** | -127 | +171 | -91 ❌❌ |
| D21 Asia AM | +38 | -38 | **+55** | +17 ✓ |
| D25 Sun mid | **+3** | -19 | **-95** | **-98 ❌❌❌** |
| D30 EOM | +57 | -204 | **+166** | +109 ✓ |

### 结论：P4v2 败给 baseline

**1. Sharpe 3.6× 更差**：P4v2 0.18 vs baseline 0.65。**同等波动（std 127 vs 121）赚更少 = 更差 risk-adjusted return**。

**2. Quick sanity check 严重误导**  
Quick 选的 D1 calm + D21 Asia 恰好是 P4v2 **最擅长**的两个窗口（低 dd 环境）。加入真实多 regime 后，**4 个窗口 dd stop 机制帮倒忙**（D7, D11, D14, D25）。

**3. 灾难性失败模式**：D11 / D25 两个 Sunday 窗口
```
D11 Sun: baseline -101 → P4v2 -180  (多亏 $79, lvg 10.00×, max_dd $220)
D25 Sun: baseline  +3  → P4v2  -95  (从赚变亏 $98)
```
**根因**：趋势 + 周末低流动性 → dd 触发 pause → **只停新单，不平仓** → 现有仓位继续承压 MTM → 比不 pause 更惨。**这是 drawdown-stop 的设计缺陷**。

**4. Leverage vs PnL 的残酷取舍** —— **无免费午餐**
- Baseline: +$223 PnL，**21× 杠杆** (⚠️ 生产不可接受)
- P4 hard: 1.0× 杠杆，-$515 PnL（风控成本 = $738）
- P4v2: 10× 杠杆 + $66 PnL（中间路线但双双更差）

### Framework 诊断：5 层系统性问题

**整个"BBO + 风控开关"框架有根本问题**。逐层剖析：

**第 1 层（最浅）：所有策略都只在 BBO 挂单**
- P2/P3/P4/P4v2 本质都是挂 best_bid / best_ask，区别只是 requote 和风控逻辑
- 但 BTC-USDT-SWAP spread ~60-70% 时间是 1 tick，挂 BBO = queue 尾 = **adverse 高 fill 慢**
- 真正的做市有三种挂法（Join + queue mgmt / Improve inside / Pull back），我们只用了最差的

**第 2 层：P3 "event-driven" 其实是反向优化**
- 每次 cancel + re-place 丢失 queue position（重新到队尾）
- 1-tick spread 里丢位置 = 更多 adverse fill
- §17 数据：P3 sum PnL +$196（比 baseline 少 $27），std $165（最高）= **同均值更大波动 = 更差 Sharpe**
- **P3 不是稳健 alpha**，过去把它当 alpha source 是误判

**第 3 层：P4 / P4v2 都是"事后风控"**
- P4 hard：仓位到 cap 才反应 → 趋势里逆势
- P4v2：亏 $50 才 pause → 单向趋势里仓位继续亏到 -$180（D11）
- 两者都是**亏了才动手**
- 真正的做市做**事前定价**（continuous skew pricing），不是 binary on/off

**第 4 层：没有真正的 fair value 模型**
- Microprice 只用 L2 top-of-book，没用：
  - Trade imbalance（成交买卖流差）
  - OFI (Order Flow Imbalance)
  - Short-term vol / regime
  - Trend signal
- 在单向趋势里（D1 17:00, D11, D14），microprice 只是**滞后确认趋势**，不是 alpha

**第 5 层（最深）：约束下可能数学上无解**
- 10k USDT × 500× turnover = $5M notional/月 ≈ **2 fills/min**
- 平均 fill $60k notional × 0.5 bps rebate = $0.30/fill
- 若平均 adverse 1 bps（合理估计）= -$0.60/fill
- Net -$0.30 × 6 万 fills/月 = **-$18,000/月 期望亏**
- **高频挂 BBO + 无 alpha signal = 数学上负期望**

**核心诊断**：我们一直在**错的维度上优化**（加风控层），真正要改的是 **alpha source**（定价 + signal + queue position）。

### 吸取的教训（工程层面）

1. **长任务 stdout 不要 pipe 到 tail**：前一轮用 `| tail -80` 导致 stdout 被 pipe buffer 吞掉，59 min 的输出全丢，kill 时什么都没 flush 到 disk。正确做法：`> log.file 2>&1 &`。
2. **iter_events 无 predicate pushdown**：重窗口（D14 扫 20h / D30 扫 16h）导致每个策略独立从 00:00 扫起，5 策略 × D14 = 25 min 只为一个窗口。技术欠债记录在下一节 Open Items。
3. **增量保存 parquet**：新脚本每个窗口跑完后就 `write_parquet()`，避免重跑时全部从头。

---

## 19. Phase 5 设计：跳出 "BBO + 风控" 框架（2026-04-19）

### 动机

§18 诊断显示：在 "挂 BBO + 风控开关" 框架里调任何参数都是局部优化，数学上**负期望**。Phase 5 必须改**定价方式**（alpha source），不只是加风控层。

### 核心 4 改变

| 改变 | 问题 | 方案 | 理论依据 |
|---|---|---|---|
| **① Continuous skew pricing** | P4 binary cap → D11 灾难 | Inventory-linear price shift | Avellaneda-Stoikov (2008) |
| **② Inside-spread improvement** | 队尾 adverse 高 | Spread ≥ 2 tick 时挂 `bb±tick` | Empirical: 30% 时间的免费 alpha |
| **③ Multi-level layered quoting** | 单档 fill 即全仓 | 5 档金字塔 size | Citadel / Jump 实盘标配 |
| **④ Queue-reactive cancellation** | 挂在队尾等着被吃 | 前 queue 大单撤 → 自己也撤 | Huang-Jinquan-Rosenbaum (2015) |

### Phase 5.0 MVP 代码结构

```python
class Phase5MMStrategy(MicropriceEventDrivenStrategy):
    """AS skew + inside-spread + multi-level + queue-reactive. 准实盘架构。"""
    def __init__(
        self,
        base_size=1.0,
        # AS skew
        gamma=1.0, sigma_window_ms=300_000, max_skew_ticks=5,
        # Inside-spread
        inside_threshold_ticks=2, vol_guard_ticks=5,
        # Multi-level
        n_levels=5, level_spacing_ticks=1, size_multiplier=1.5,
        # Queue-reactive
        queue_watch_threshold=50,  # 前方总 size > 50 张触发注意
        tick=0.1, ...
    ):
        ...

    def _decide_quotes(self, sim):
        bb, ba = sim.book.best_bid, sim.book.best_ask
        mid = sim.book.mid
        inv = sim.inventory
        spread_ticks = round((ba - bb) / self.tick)
        sigma = self._compute_sigma()

        # —— ① AS reservation price (clamp 防爆) ——
        raw_skew_ticks = self.gamma * sigma**2 * inv / self.tick
        skew_ticks = max(-self.max_skew_ticks,
                         min(self.max_skew_ticks, raw_skew_ticks))
        r = mid - skew_ticks * self.tick

        # —— ② Base half-spread: inside or join (vol guard) ——
        if spread_ticks >= self.inside_threshold_ticks \
           and sigma < self.vol_guard_sigma:
            base_half = (spread_ticks - 1) * self.tick / 2  # inside by 1
        else:
            base_half = self.tick / 2                        # join BBO

        # —— ③ Multi-level quotes (金字塔 size) ——
        bid_quotes, ask_quotes = [], []
        for i in range(self.n_levels):
            offset = (base_half + i * self.level_spacing_ticks * self.tick)
            lvl_size = self.base_size * (self.size_multiplier ** i)
            bid_quotes.append((r - offset, lvl_size))
            ask_quotes.append((r + offset, lvl_size))

        # —— Size soft-taper by inventory ——
        bid_quotes = self._taper(bid_quotes, side="bid", inv=inv)
        ask_quotes = self._taper(ask_quotes, side="ask", inv=inv)

        # Safety: tick-round + never cross
        bid_quotes = [(floor(p/self.tick)*self.tick, s) for p, s in bid_quotes
                      if p < ba]
        ask_quotes = [(ceil(p/self.tick)*self.tick, s) for p, s in ask_quotes
                      if p > bb]

        return bid_quotes, ask_quotes  # 注意：返回 list 而非 single quote
    
    def on_book_event(self, event, sim):
        """Queue-reactive: 监测前队大单撤销 → 立刻撤自己"""
        if event.is_cancel and event.size > self.queue_watch_threshold:
            # 我挂在他后面的 level 都重新评估
            for order_id in self._own_orders_on_side(event.side):
                if self._queue_ahead(order_id) < event.size:  # 他撤前我在他后面
                    sim.cancel(order_id)   # 连带撤（让 _decide_quotes 重来）
```

**关键设计点**：
1. `_decide_quotes` 返回 `list` 而非 single quote（上层 `on_event` 需适配 multi-level place/cancel）
2. `sigma` 用 **5-min EWMA**（1-min 太噪，10-min 太滞后）
3. **Clamp skew_ticks** 防止 vol spike 时 r 飞出 book
4. **Vol guard** for inside-spread：σ 大时不 improve（避免 first-to-fill 在 spike 顶点）
5. **Queue-reactive** 需要新 hook `on_book_event`（当前 `Strategy` 只有 `on_event`），得改 base class

### 参数 sweep plan（只 2 × 2 × 2 = 8 configs）

| 维度 | 值 |
|---|---|
| `gamma` (AS risk aversion) | 0.5 / 2.0 |
| `inside_threshold_ticks` | 2 / 3 |
| `n_levels` | 3 / 5 |

其他参数（σ window, size multiplier, queue threshold）用默认，避免 param explosion。

### 分阶段 rollout（从 backtest 到实盘）

| Phase | 范围 | 目标 |
|---|---|---|
| **5.0** | 4 改变联合 backtest（8 window × 8 configs） | 确认能超 baseline +0.03 bps/$ |
| **5.1** | + OFI signal（§19 扩展） | +0.5 bps/$ alpha |
| **5.2** | + LSTM / Hawkes 替代 microprice | +1.0 bps/$（如果可及） |
| **5.3** | Paper trading 0.1 张 × 1 周 | 验证 sim-to-real 一致性 |
| **5.4** | Real money 1 张 × 1h/day | PnL 监控，发现 edge cases |
| **5.5** | Scale to full size + 24/7 | 生产 |

### 深化方向（Phase 5.1+）

**A. Signal 层**（下面详细展开 OFI + Hawkes）
**B. Queue-position estimation**：tracking 我在 queue 里第几位 → 动态决定 cancel
**C. Vol-adaptive size**：σ 飙升时 size 减半
**D. Basis signal**：OKX spot-perp 基差做 bias
**E. Regime filter**：双均线 / VPIN 判断趋势 vs 震荡，动态调 γ

### Signal 深入：OFI（Order Flow Imbalance）

**理论**（Cont, Kukanov & Stoikov 2014 《Price Impact of Order Book Events》）：

对每个 L2 book update 计算 contribution：
```
bid 侧:
  if Δbid_price > 0:  e = +bid_size_new        # 买压推高 BBO
  if Δbid_price = 0:  e = +(size_new - size_old)  # 加减挂单
  if Δbid_price < 0:  e = -bid_size_old        # 买压消失

ask 侧（对称）:
  if Δask_price < 0:  e = -ask_size_new        # 卖压压低 BBO
  if Δask_price = 0:  e = -(size_new - size_old)
  if Δask_price > 0:  e = +ask_size_old        # 卖压消失

OFI(t, Δt) = Σ e over window [t-Δt, t]
```

关键结论：`Δmid_price ≈ β · OFI`，R² 在 1-5s 窗口可达 **40-70%**。做市里做**高频领域最强的短期价格预测信号之一**。

**实现骨架**：

```python
class OFIAccumulator:
    def __init__(self, window_ms=1000):
        self._window_ms = window_ms
        self._events: deque[tuple[int, float]] = deque()  # (ts, contrib)
        self._sum = 0.0
        self._abs_sum = 0.0  # for normalization

    def on_book_update(self, ts, side, new_price, old_price, new_size, old_size):
        if side == "bid":
            if new_price > old_price:   e = +new_size
            elif new_price == old_price: e = new_size - old_size
            else:                        e = -old_size
        else:  # ask
            if new_price < old_price:   e = -new_size
            elif new_price == old_price: e = -(new_size - old_size)
            else:                        e = +old_size
        self._events.append((ts, e))
        self._sum += e
        self._abs_sum += abs(e)
        self._expire(ts)

    def _expire(self, ts):
        cutoff = ts - self._window_ms
        while self._events and self._events[0][0] < cutoff:
            _, e = self._events.popleft()
            self._sum -= e
            self._abs_sum -= abs(e)

    def normalized(self) -> float:
        return self._sum / (self._abs_sum + 1e-9)  # ∈ [-1, 1]
```

**在 Phase 5 里怎么用**：
```python
ofi_norm = self._ofi.normalized()  # [-1, 1]
fair_biased = mid + self.alpha_ofi * ofi_norm * self.tick
r = fair_biased - gamma * sigma**2 * inv * self.tick  # then AS skew
```

**Multi-level OFI**（deep book，更抗噪）：
```python
weights = [1.0, 0.5, 0.25, 0.125, 0.0625]
OFI_total = sum(w * ofi_l for w, ofi_l in zip(weights, ofi_per_level))
```

**坑**：
- L2 book state 必须精确同步（丢 update → OFI 反向污染），OKX 用 checksum 验证
- 低流量时段 OFI 噪声大，加 gate `if abs_sum < threshold: return 0`
- α_ofi 需要 **rolling regression on recent 10-min**，不同 regime 值不同

### Signal 深入：Hawkes Process（自激励点过程）

**什么是 Hawkes**：一个事件发生后**提高未来事件强度**，适合建模成交的 **clustering effect**：

```
λ(t) = μ + Σ_{τ_i < t} α · exp(-β · (t - τ_i))

μ = baseline intensity (无事件时的背景率)
α = excitation strength (每个事件推高 λ 多少)
β = decay rate (推高效果的衰减速度)
τ_i = past event times
```

物理直觉：一笔 buy → 瞬间 λ_buy ↑ by α → 下一笔更可能是 buy → cluster。然后按 `e^(-β·Δt)` 回归 μ。

**Multivariate Hawkes**（做市实用版）区分买卖交叉激励：
```
λ_buy(t)  = μ_b + Σ α_bb·e^(-β·Δt_buy)  + Σ α_bs·e^(-β·Δt_sell)
λ_sell(t) = μ_s + Σ α_ss·e^(-β·Δt_sell) + Σ α_sb·e^(-β·Δt_buy)

矩阵 [[α_bb, α_bs], [α_sb, α_ss]] 诊断 momentum vs reversal:
- α_bb / α_ss 大 → 同向激励（动量）
- α_bs / α_sb 大 → 反向激励（回归）
```

**MLE 参数估计**：
```
log L(μ, α, β) = Σ_i log λ(τ_i) - ∫₀^T λ(s) ds

用 scipy.optimize 或 tick 库：
  from tick.hawkes import HawkesExpKern
  learner = HawkesExpKern(decays=100.0)  # β 先固定
  learner.fit([buy_times_array, sell_times_array])
  mu, alpha = learner.baseline, learner.adjacency
```

典型需要 **≥1h 成交数据**，每天或每几小时 re-fit（非平稳）。

**做市里 3 种用法**：

**(i) 替代 OFI 作为 signal**：
```python
imbalance = λ_buy(t) - λ_sell(t)    # +: 买方激励占优
fair_bias = c * imbalance_normalized * tick
```
优势：考虑 **时间聚集**，比 raw OFI 更抗瞬时 spike noise。

**(ii) 预测下一笔成交时间**：
```python
expected_next_buy_ms = 1000.0 / λ_buy(t)  # 泊松近似
```
用于决定挂单 aggressiveness：λ 高 → 快速 fill 预期 → inside-spread 激进；λ 低 → BBO join 省力。

**(iii) Regime detection**：
```
if abs(μ_now - μ_baseline) > 3·σ_μ or abs(α_now - α_baseline) > 3·σ_α:
    # 市场进入新 regime (news / halt / spike)
    pause_or_widen_spread()
```

**OFI vs Hawkes（互补）**：
| 维度 | OFI | Hawkes |
|---|---|---|
| 数据源 | Book state changes（挂/撤单） | Trade arrivals（成交时点） |
| 信号物理 | **Book pressure**（挂单侧压力） | **Trade aggression**（吃单激励） |
| 计算成本 | O(1) 滚动累加 | O(N) MLE fit，周期性 |
| 抗噪 | 瞬时 spike 敏感 | 时间聚集抗瞬时 |
| 实盘频率 | 实时 tick-by-tick | 每小时 refit，实时 compute λ |

实盘里 JPM / Citadel 论文都**同时用**（feature fusion）。我们先 OFI（便宜），Hawkes 后置到 Phase 5.2。

**Hawkes 实盘坑**：
1. **非平稳**：每小时 refit；overnight regime shift 严重
2. **Exponential kernel 过简化**：真实衰减是 power-law `α·(t-τ)^(-γ)`，但 MLE 更难
3. **α / β 耦合 identifiability**：小数据集拟合不稳，typical 需要 fix β = 1/decay_seconds 再 fit α
4. **Multivariate 维数爆炸**：N asset → N² 个 α，不现实（固定先做 bivariate buy/sell）

**推荐路径**：
- Phase 5.1：**先只加 OFI**（实现 50 行，立即见效）
- Phase 5.2：**如果 OFI R² > 30%** → 加 Hawkes 作为补充 signal
- Phase 5.2：**如果 OFI 不够** → 直接跳 LSTM（supervised learning on trade+book features）

### 其他深化方向（暂记录）

**B. Queue-position estimation**：每个 order 追踪前面总 size，trade 来时减，cancel 来时估算（大单 cancel → 前方 "hollow"）。Huang-Jinquan-Rosenbaum 2015 给 queue Markov chain 建模。

**C. Vol-adaptive size**：`size_actual = base_size * min(1, σ_ref / σ_current)`，σ 飙升时缩单（adverse 期避开）。

**D. Basis signal (spot-perp)**：OKX spot mid 和 perp mid 基差 `b = perp - spot`。`b > 0` 偏 contango，做市 quote 可 bias：
```
bid_shift = -c * max(0, b) * tick   # contango 时 bid 更保守
ask_shift = -c * min(0, b) * tick   # backwardation 时 ask 更保守
```
同时吃 rebate + funding convergence。

**E. Regime filter**：MA20 vs MA200 （双均线）判断 trend/range，trending 市场调高 `gamma`（更强 skew 主动去库存），range 市场调低 gamma。

### 实盘 kill switch（Phase 5.4 前必须上）

1. **Daily loss limit**: PnL < -$500 → stop for day
2. **Max inventory**: |inv| > 20 张 → forced unwind via taker
3. **Latency watchdog**: RTT > 10ms → pause
4. **Spread anomaly**: spread > 20 tick → pause
5. **Book checksum**: OKX L2 snapshot mismatch → force resync + pause
6. **Connection heartbeat**: WS 断 > 1s → cancel all + pause
7. **Fill rate alarm**: 15 min 无 fill → alert（策略可能 degenerate）

### 为什么这次不会重蹈 P4v2 覆辙

| P4v2 的问题 | Phase 5 的解 |
|---|---|
| Binary pause → 仓位继续亏 | Continuous skew → 自动主动去库存 |
| 挂 BBO 队尾 | Inside-spread 抢队首 |
| 单档 fill = 全仓 | Multi-level 分摊风险 |
| Quick sanity 选轻窗口骗人 | 从一开始就跑全 8 window |
| 只有风控，没 alpha | AS + inside-spread 是真 edge + 为 OFI 铺路 |

---

## 20. Phase 5 执行结果：MVP → 5.0b → 5.1 → sweep（2026-04-20）

§19 是设计，本节是**实际跑完数据后的复盘**。结论：**Phase 5 家族在"生产可接受风险"下没能打败 baseline**。这是个不算惊艳但很有说服力的 empirical result，值得认真归档。

### 20.1 Phase 5.0 MVP：跑出 +$13k PnL 的"成功"其实是 bug

**配置**（`MultiLevelSkewStrategy` 初版，`notebooks/test_phase5_parallel.py`）：

```python
MultiLevelSkewStrategy(
    base_size=1.0, n_levels=3, level_spacing_ticks=1.0, size_multiplier=1.5,
    skew_coef_ticks=0.1, max_skew_ticks=5.0,   # ← bug 在这
    inside_threshold_ticks=3, inside_depth_ticks=1,
    requote_ms=50, fair_move_threshold_ticks=0.3, spread_filter_ticks=10,
)
```

**8-window 结果**：

| 变体 | Sum | Mean | Std | Wins | Max Lvg | Max DD | SR |
|---|---:|---:|---:|---:|---:|---:|---:|
| P5 n=3 (full MVP) | **+$13,468** | $1,684 | 2,310 | 5/8 | **506×** | $18,154 | 2.06 |
| P5 n=1 (skew+inside) | +$3,017 | $377 | 838 | 4/8 | 184× | $6,500 | 1.27 |

**"成功"是假的**：506× 杠杆 = 10k 资金扛 5,060k 名义仓位，任何生产系统第 5 分钟就被风控强平。这不是 alpha，是**数学幻觉**。

**根因：skew saturation（饱和）bug**：

```
skew 公式：skew_ticks = inv_contracts × skew_coef_ticks = inv × 0.1
↓
当 inv = 50 张：skew = 5 tick
当 inv = 100 张：skew = 10 tick，但被 max_skew_ticks=5 clamp 回 5 tick
↓
inv ≥ 50 之后 skew 就不再增长 → 去库存动力"饱和"
↓
偏偏此时还开 inside-spread quoting（挂 BBO±1tick），持续被动吃进
↓
inv 一路滚到 500+，"扛到市场反转赚钱"，但这是 lucky variance 不是 alpha
```

`max_skew_ticks` 这个参数本意是防止极端倾斜，但用小值（=5）实际上**关闭了大 inventory 下的去库存机制**。

### 20.2 Phase 5.0b：加 hard cap 后 PnL 塌方

**修复**（`src/btc_mm/strategy.py` commit）：

1. `max_skew_ticks` 从 5 抬到 **50**（基本等于不 clamp，让 linear skew 完整工作）
2. 新增 **two-stage inventory cap**：
   - `max_pos_soft_contracts=15`：软 cap，开始线性衰减 size
   - `max_pos_hard_contracts=25`：硬 cap，完全停止增仓方向
3. `n_levels` 默认从 3 改回 **1**（多档在 cap 存在时只放大成交数不提升 alpha）

**新增 helper**：

```python
def _size_scale(self, inv: float, side: str) -> float:
    """Size taper between soft/hard cap. 0 = skip, 1 = full size."""
    signed_inv = inv if side == "bid" else -inv
    if signed_inv <= self.max_pos_soft: return 1.0
    if signed_inv >= self.max_pos_hard: return 0.0
    span = self.max_pos_hard - self.max_pos_soft
    return max(0.0, 1.0 - (signed_inv - self.max_pos_soft) / span)
```

**结果**（`results/phase5b/comparison_phase5b_8win.parquet`）：

| 策略 | Sum | Mean | Std | Wins | Max Lvg | Max DD | SR |
|---|---:|---:|---:|---:|---:|---:|---:|
| P5b (no OFI) | **-$62** | -$7.70 | 57 | 2/8 | **2.44×** | $129 | -0.38 |
| P2 baseline（对比） | +$223 | $27.9 | 121 | 6/8 | 21× | $497 | 0.65 |

**风控真的管用了**：max_lvg 从 506× 降到 2.44×，DD 从 $18k 降到 $129。但 **PnL 也从 +$13k 塌到 -$62**。

> 用户原话："那我把资金加到 2w 是不是就可以了" → 不行，问题不是资金不够，是 cap 吃掉了趋势中该赚的钱。

### 20.3 Phase 5.1：OFI 信号补偿 cap tax

**动机**：risk-controlled 之后 PnL 负，说明 cap 是 **alpha 税**。想办法让策略**区分"好仓位"vs"坏仓位"**——如果 inventory 方向与订单流方向一致（趋势顺势仓），就多放行；反之才压缩。

**OFI（Order Flow Imbalance, Cont-Kukanov 2014）**：

```python
# 每次 BBO 变化贡献一个 OFI 增量：
# bid side: Δbb > 0 → +new_bid_sz（bid 抬价）
#           Δbb = 0 → new_sz - old_sz（同价增量）
#           Δbb < 0 → -old_bid_sz（bid 掉价 = 买力撤退）
# ask side: 对称，符号反转
# 滚动 1s 窗口累加，归一化到 [-1, +1]
```

**集成**（`enable_ofi=True` 时）：
- **Bias center**：quoting center 从 mid 偏移 `ofi_norm × ofi_bias_coef_ticks`（bid 多时推高 center）
- **Taper relief**：当 inventory 方向与 OFI 同向（顺势），`_size_scale` 放宽 `(1 + relief × ofi_norm)` 倍

**8 tests 覆盖**（`tests/test_strategy.py`）：OFI 启用/禁用、正负信号、窗口过期、偏移方向、taper relief 对齐/反向、参数校验。**109/109 tests 通过**。

**Phase 5.1 初测**（A=bias only, B=bias+relief, R=reference）：

| 策略 | Sum | Mean | Std | Wins | Max Lvg | SR |
|---|---:|---:|---:|---:|---:|---:|
| P5.1 A (bias only) | -$11 | -$1.37 | 54 | 4/8 | 2.44× | -0.07 |
| P5.1 B (+relief) | -$18 | ... | ... | ... | ... | ... |
| P5b 参照 | -$62 | -$7.7 | 57 | 2/8 | 2.44× | -0.38 |

OFI 从 -$62 → -$11 改善 +$51，但仍负。说明 **cap=25 太紧，OFI 信号拉不动**。

### 20.4 Predicate pushdown：7.4× 速度提升

**问题**：D14/D30 重窗口 × 40 配置的 sweep 本该 22+ min，因为每个 worker 从 00:00 扫到目标小时（D14 20:00 需扫 20h 无用数据）。

**修**（`src/btc_mm/orderbook.py iter_events`）：

```python
if start_ts is not None or end_ts is not None:
    # Pyarrow DNF filter: outer list = OR, inner list = AND.
    clause: list[tuple] = []
    if start_ts is not None:
        clause.append(("ts", ">=", start_ts))
    if end_ts is not None:
        clause.append(("ts", "<", end_ts))
    table = pq.read_table(str(parquet_path), columns=cols, filters=[clause])
    batches = table.to_batches(max_chunksize=batch_size)
else:
    pf = pq.ParquetFile(str(parquet_path))
    batches = pf.iter_batches(batch_size=batch_size, columns=cols)
```

Parquet row-group 自带 `ts_min/ts_max` 元数据，DNF filter 让 pyarrow 整组 skip 掉不重叠的 row group。`backtest.py` 的 `book_iter` 同步透传 `start_ts/end_ts`。

**实测**：D14 单窗口 340s → 45.8s（**7.4×**）。sweep 从预估 22 min 降到 **5.9 min**。

### 20.5 Phase 5.1 参数 sweep：最终 verdict

**设计**（`notebooks/test_phase51_sweep.py`）：双因子网格 5 变体 × 8 windows = 40 configs，8-worker 并行。

| Variant | OFI coef | Soft cap | Hard cap |
|---|---:|---:|---:|
| R | - (off) | 15 | 25 |
| A | 0.3 | 15 | 25 |
| B | 0.6 | 15 | 25 |
| C | 0.3 | 30 | 50 |
| D | 0.6 | 30 | 50 |

**5.9 min 跑完，SR 排名**：

| 排名 | Variant | Sum | Mean | Std | Wins | Max Lvg | Max DD | SR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **D** ofi=.6 c=50 | **+$46** | $5.76 | 113 | 4/8 | **4.88×** | $257 | **0.14** |
| 2 | C ofi=.3 c=50 | +$19 | $2.39 | 104 | 4/8 | 4.88× | $257 | 0.06 |
| 3 | A ofi=.3 c=25 | -$11 | -$1.37 | 54 | 4/8 | 2.44× | $129 | -0.07 |
| 4 | R (no OFI) | -$62 | -$7.7 | 57 | 2/8 | 2.44× | $129 | -0.38 |
| 5 | B ofi=.6 c=25 | -$174 | -$21.8 | 34 | 2/8 | 2.44× | $199 | -1.79 |

**PnL matrix（8 windows × 5 variants）**：

| Window | R | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| D1 calm | -19 | +3 | +3 | +6 | +3 |
| D1 spike | -68 | -36 | -27 | -73 | -68 |
| D7 handover | -39 | -37 | **+27** | -65 | -66 |
| D11 Sun | -56 | -56 | -3 | -98 | +3 |
| **D14 US eve** | +94 | +93 | -80 | **+189** | **+188** |
| D21 Asia | -0 | +2 | -3 | **+28** | -99 |
| D25 Sun mid | -35 | -42 | -45 | -84 | -84 |
| **D30 EOM** | +60 | +63 | -45 | +116 | **+168** |

### 20.6 四条结论

**Q1：D 能否超 baseline PnL +$223？** → ❌ 只 +$46

**Q2：D 的 max lvg 是否超 10×？** → ✅ 只 4.88×（生产可接受）

**Q3：SR sweet spot 在哪？** → ❌ **无变体超过 baseline 0.65**

**Q4：OFI 值得加吗？** → 🤔 regime-dependent：
- **趋势窗口 OFI 大赢**（D14: R+$94→D+$188；D30: R+$60→D+$168；D11: R-$56→D+$3）
- **震荡/衔接窗口 OFI 反而输**（D7: -$39→-$66；D25: -$35→-$84；D21: -$0→-$99）
- 净 +$108 但 std 也放大 (57→113)，SR 改善有限

### 20.7 发现的三条规律

1. **Cap 30/50 >> Cap 15/25**：cap=50 两变体 (C/D) 正 PnL；cap=25 三变体 (A/R/B) 全负。**紧 cap 太早砍掉 trending inventory**。

2. **B 异常最差（-$174, SR -1.79）**：强 OFI (0.6) + 紧 cap (25) = **信号与风控互相干扰**的典型 anti-pattern。OFI 拉 center → inv 秒撞 cap → 强制对冲方向 → 信号又再拉回来 → churn。**信号强度必须与风控容量匹配**。

3. **风控就是 alpha 税**：P5 MVP 裸奔 SR 2.06 / lvg 506× → 套上 cap=50 后 SR 0.14 / lvg 4.88×。**整个 cap 框架在吃 PnL**。

### 20.8 全 phases ranking（生产视角）

| 策略 | SR | Max Lvg | Sum | 生产可用？ |
|---|---:|---:|---:|---|
| P5 n=3 (MVP) | 2.06 | 506× | +$13k | ❌ 数学幻觉 |
| P5 n=1 (inside) | 1.27 | 184× | +$3k | ❌ 数学幻觉 |
| **P2 baseline s=1** | **0.65** | 21× | **+$223** | ⚠️ lvg 偏高需外挂风控 |
| P4v2 dd=50/25 | 0.18 | 10× | +$66 | ✅ 但 PnL 弱 |
| **D ofi=.6 c=50** | 0.14 | **4.88×** | +$46 | ✅ 风控最佳，PnL 弱 |
| A ofi=.3 c=25 | -0.07 | 2.44× | -$11 | ✅ 但亏钱 |
| R / P5b | -0.38 | 2.44× | -$62 | ❌ 亏钱 |
| B ofi=.6 c=25 | -1.79 | 2.44× | -$174 | ❌ signal×risk 冲突 |
| P4 hard m=10 | -2.63 | 1.06× | -$515 | ❌ binary 风控已知失败 |

### 20.9 最终洞察（不再调 cap 参数）

**Phase 5 架构性上限**：10k 资金 + 500× turnover 软目标 + 挂 BBO 的前提下，任何把 lvg 压到 <10× 的 in-quote cap 都会吃掉大部分 alpha。这不是调参能解决的。

**三个实操方向**（若要继续做下去）：

1. **放弃 in-quote cap，改外挂 portfolio 风控**：baseline s=1 + daily loss stop + forced unwind（§19 kill switch 列表的 #1/#2），保留 baseline 的 SR 0.65，用日度监控兜住极端。

2. **换 alpha source 而不是调 sizing**：
   - Queue-reactive cancellation（看到前队列大单撤，立刻 join 前一档）
   - Price impact model（估计对手下一笔 trade 的 imbalance 收敛）
   - Trade burst signal（500ms 内 trade rate spike → 提前撤单避 adverse）

3. **换 sizing 范式**：inventory-proportional fractional（`base_size × (1 - |inv|/inv_max)^α`）而不是 hard cap，让衰减平滑而不是 binary。但从 B 变体的教训看，这仍然受"信号与风控匹配"问题困扰。

**推荐实盘方案（初版，已被 §20.10 更新）**：
- ~~MidPriceStrategy s=1 @ 10k + 外挂 kill switch，SR 0.65 / lvg 21×~~
- → 见 **§20.10** 的新结论：**baseline s=5 @ 100k**，SR 0.80 / lvg 8×，**是目前为止最佳方案**

---

## 20.10 Phase 5.2 Scale Sweep（2026-04-20）：发现真正的 SR 王者

§20.9 的结论是"Phase 5 吃不回 cap tax，baseline 是最优"。但那是**10k 资金锁死**的结论。这一节把资金抬到 **100k**，重做 scale × cap × size 的 sweep（`notebooks/test_phase52_scale_sweep.py`, 72 configs, 11 min），得到**颠覆性发现**。

### 20.10.1 Sweep 设计

固定 OFI coef=0.6（§20.5 最优），`capital_usdt=100,000`：

| Variant | Strategy | Size | Soft/Hard Cap | 目的 |
|---|---|---:|---|---|
| R1 | MidPriceStrategy | 1 | — | baseline 参照（原 SR 王）|
| R5 | MidPriceStrategy | 5 | — | 纯 size scale 测试 |
| D1 | P5.1 | 1 | 30/50 | 原 D（紧 cap）|
| D2 | P5.1 | 1 | 90/150 | 3× 松 |
| D3 | P5.1 | 1 | 300/500 | 10× 松 ★ 主候选 |
| D4 | P5.1 | 1 | 900/1500 | 30× 松 |
| D5 | P5.1 | 1 | 3k/5k | ~裸奔（MVP 等价）|
| D3s5 | P5.1 | 5 | 300/500 | size × cap 联动 |
| D5s5 | P5.1 | 5 | 3k/5k | size 放大 + 松 cap |

### 20.10.2 结果：SR 排名

| 排名 | 策略 | Sum | Mean | Std | Wins | Max Lvg | Max DD | **SR** | **ROI%** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 🥇 | **R5 base s=5** | **+$1,149** | $144 | 508 | 4/8 | 8.14× | $2,445 | **0.80** | **1.15%** |
| 🥈 | R1 base s=1 | +$223 | $28 | 121 | 6/8 | 2.10× | $497 | 0.65 | 0.22% |
| 🥉 | D5 s=1 c=3k/5k | +$935 | $117 | 536 | 4/8 | 7.62× | $2,811 | 0.62 | 0.94% |
| 4 | D4 s=1 c=900/1500 | +$935 | $117 | 536 | 4/8 | 7.61× | $2,811 | 0.62 | 0.93% |
| 5 | D3 s=1 c=300/500 | +$610 | $76 | 468 | 4/8 | 4.78× | $2,020 | 0.46 | 0.61% |
| 6 | D2 s=1 c=90/150 | +$124 | $16 | 280 | 4/8 | 1.46× | $776 | 0.16 | 0.12% |
| 7 | D1 s=1 c=30/50 (§20.5 最优) | +$46 | $6 | 113 | 4/8 | 0.49× | $257 | 0.14 | 0.05% |
| 8 | D5 s=5 c=3k/5k | +$283 | $35 | 1,628 | 3/8 | **21.85×** | $8,033 | 0.06 | 0.28% |
| ⛔ | D3 s=5 c=300/500 | **-$937** | -$117 | 948 | 3/8 | 4.88× | $2,415 | **-0.35** | -0.94% |

### 20.10.3 三大发现

**1. ⭐ R5（baseline size=5）终于打破了 baseline 天花板**

自 §17 multi-hour reality check 颠覆结论以来，没有任何"聪明"策略超过过 baseline SR 0.65。**R5 是第一个**：

- SR 0.80 > baseline 0.65（**+23% 相对改善**）
- ROI 1.15%/8h → 粗估月化 ~103%（1.15 × 30 × 24/8 = 103.5%）。当然不会真线性，但量级说话
- Max Lvg 8.14× 是**生产临界**——加 daily loss stop 和 max inv 守护应可控
- Max DD $2,445 是 R1 的 5×，但与 PnL 同比放大，SR 仍更好

**为什么 size=5 能提升 SR？**（不应只是 5× PnL + 5× std）
实际 PnL 放大倍数 R1→R5 各窗口：3.6× (D7) / 4.0× (D14) / 4.1× (D1 spike) / 5.0× (D21) / 9.6× (D30)。std 放大仅 4.2×。**SR 提升来自 PnL 放大 ≈ std 放大 但稍好**——可能是 queue priority 不变 + 更大 size 每次 fill 赚更多（rebate + 平均 spread 捕获）。8-window sample 不足以 nail down 精确原因。

**2. Cap saturation 在 900 左右 —— 不是 5000**

看 D4 vs D5：

| 变体 | cap (soft/hard) | Sum | Max Lvg |
|---|---|---:|---:|
| D4 | 900/1500 | **+$934.95** | **7.61×** |
| D5 | 3000/5000 | **+$935.04** | **7.62×** |

**一模一样**。说明 D5 的实际峰值 inventory 从来没摸到 cap=900 上限（即 max_pos_hard=1500 也没触发）。**继续放松 cap 是浪费**。真正瓶颈是**策略内在的 fill rate 和信号强度**，不是 cap。

D3 (cap 300/500) 拿到 D5 的 **65% PnL**（$610/$935），但 lvg 只有 **63%**（4.78×/7.62×）。SR 比反而是：D3 **0.46** vs D5 **0.62** → D5 仍胜。但 D3 lvg < 5× 在 production 更舒服。

**3. ⚠️ Size 放大对 Phase 5 家族是毒药**

| 对照 | PnL | SR | Lvg |
|---|---|---|---|
| R1 → R5 | $223 → **+$1,149** | 0.65 → **0.80** ✅ | 2.10× → 8.14× |
| D3 s=1 → D3 s=5 | $610 → **-$937** ❌ | 0.46 → **-0.35** ❌ | 4.78× → 4.88× |
| D5 s=1 → D5 s=5 | $935 → $283 | 0.62 → **0.06** ❌ | 7.62× → **21.85×** ❌ |

**机理**：
- baseline 无信号依赖，size×5 基本是 linear scale
- Phase 5 靠 OFI 信号"微调"报价——信号强度 ~0.6 tick 在 size=1 时覆盖了 0.05 BTC 的 adverse selection；size=5 时每次 fill 吃 0.25 BTC，adverse 放大 5× 但信号 bias 没变 → **信号被 adverse selection 淹没**
- 更糟：D5 s=5 在 D30 EOM 爆出 +$3,067 单小时，D14 亏 -$2,491——变成 binary 赌博行为

**结论**：**Phase 5 的 OFI/skew 信号在 size=1 下精细有用，放大 size 会破坏信号/噪音比**。

### 20.10.4 PnL matrix（关键窗口对比）

| Window | R1 s=1 | **R5 s=5** | D3 s=1 | D5 s=1 | D5 s=5 |
|---|---:|---:|---:|---:|---:|
| D14 US eve（趋势 up） | 262 | **1053** | 667 | 1006 | **-2491** |
| D30 EOM（趋势 up） | 57 | 544 | 927 | 914 | **+3067** |
| D21 Asia | 38 | 191 | -369 | -369 | +883 |
| D11 Sun | -101 | -364 | +14 | +14 | -561 |
| D1 spike | -128 | -528 | -235 | -235 | -452 |
| D7 handover | 93 | 338 | -177 | -177 | -826 |
| D25 Sun | 3 | -78 | -221 | -221 | +943 |
| D1 calm | 1 | -8 | 3 | 3 | -280 |

**R5 稳定性**：相对 R1 全面放大，没有单窗口 blow up。**D5 s=5 完全 binary**：D30 赢 $3k 但 D14 亏 $2.5k。

### 20.10.5 最终实盘方案（覆盖 §20.9）

**新推荐排序**：

| 方案 | SR | Max Lvg | 月化 ROI 估 | 推荐度 | 备注 |
|---|---:|---:|---:|---|---|
| ⭐⭐⭐ **R5 base s=5 @ 100k** | **0.80** | 8.14× | ~103% | ✅✅ 首选 | lvg 临界，必须 kill switch |
| D4 s=1 c=900 @ 100k | 0.62 | 7.61× | ~84% | ✅ 备选 | Phase 5 最佳 lvg-PnL balance |
| D3 s=1 c=300 @ 100k | 0.46 | 4.78× | ~55% | ✅ 低 lvg | 若 lvg 8× 不可接受 |
| R1 base s=1 @ 100k | 0.65 | 2.10× | ~20% | ⚠️ 保守 | 资金闲置，ROI 低 |

**给任务方的答卷**：
- **策略**：`MidPriceStrategy(size=5, requote_ms=100)`
- **资金**：$100,000 USDT
- **风控**：外挂 7 kill switch（§19），特别关注 max_inv=1500 contracts（= 9× lvg 硬线）、daily loss=$3000（DD 1.2 倍余量）
- **预期**：SR 0.80，月化 ROI ~100%（粗估），Max DD $2,445
- **风险披露**：8.14× lvg 需 exchange 侧 margin 支持；D14/D30 单小时可能 $1k+ drawdown

### 20.10.6 回头看：为什么 size=5 这件事我们没早发现？

**时间线**：
- §11 Phase 2 baseline 测 {1, 3, 5} 在**单 1h** D1 window → size=1 最好（§21 表中"size=1 是 baseline 全局最优"至今仍挂）
- §17 multi-hour reality check 用 size=1 跑 8-window → +$223 / SR 0.65，定为 baseline
- 之后所有 Phase 3/4/5 实验默认 size=1
- **从未在 8-window × 多 size 两个维度同时扫过**

**教训**：single-dimension 扫描容易陷入 local optimum。size 和 capital 都是暗藏维度，早该一起 sweep。**结论：做 reality check 要 2D 以上 sweep，不要一次调一个参数**。

### 20.10.7 更新 CLAUDE.md 下次会话提醒

- ~~"MidPriceStrategy size=1 是 baseline 全局最优"~~ → **改**：size=5 @ 100k 是新最优（SR 0.80）
- ~~"P5 家族 risk-adjusted 全部不如 baseline"~~ → **改**：10k 下正确，100k + size=5 下 baseline 仍领先但 Phase 5 缩小差距（D5 SR 0.62 vs R5 SR 0.80）
- **新教训**：scale × size × cap 三维必须一起调。single-axis sweep 容易被 local optimum 骗

---

## 20.11 Baseline size stress test + polars rewrite 失败复盘（2026-04-20）

### 20.11.1 Baseline size stress（`test_baseline_size_sweep.py`）

承接 §20.10，单独扫 `MidPriceStrategy size∈{1,3,5,8,10,15}` @ 100k capital × 8 windows。5.9 min 跑完 48 configs。

| Size | Sum | SR | Max Lvg | Max DD | ROI%/8h | Fills | Fills/size |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | $223 | 0.65 | 2.10× | $497 | 0.22% | 10,143 | 10,143 |
| 3 | $676 | 0.73 | 5.51× | $1,405 | 0.68% | 16,659 | 5,553 |
| 5 | $1,149 | 0.80 | 8.14× | $2,445 | 1.15% | 20,339 | 4,068 |
| 8 | $1,864 | 0.86 | 12.64× | $3,893 | 1.86% | 23,852 | 2,982 |
| 10 | $2,285 | 0.87 | 15.12× | $4,666 | 2.28% | 25,394 | 2,539 |
| **15** | **$3,293** | **0.91** | 19.82× | $6,212 | **3.29%** | 27,917 | **1,861** |

**SR 单调爬升到 size=15 没饱和**——原先假设的"SR 在 s=5-10 后下降"完全错。

### 20.11.2 PnL scaling vs 线性预期

| Size | 实际倍数 | 线性预期 | efficiency |
|---:|---:|---:|---:|
| 3 | 3.03× | 3.00× | 1.01 |
| 5 | 5.15× | 5.00× | 1.03 |
| 8 | 8.36× | 8.00× | **1.04** 最高 |
| 10 | 10.24× | 10.00× | 1.02 |
| 15 | 14.76× | 15.00× | 0.98 |

**size ≤ 10 超线性**（每张合约赚更多 rebate+spread），**size=15 开始亚线性**（market depth 限制 fill rate）。

### 20.11.3 Fill rate saturation（真正的天花板）

`fills / size` 给出每张合约的 fill frequency：

| Size | Fills/size | 相对 s=1 |
|---:|---:|---:|
| 1 | 10,143 | 100% |
| 5 | 4,068 | **40%** |
| 10 | 2,539 | **25%** |
| 15 | 1,861 | **18%** |

**size=15 时每张合约成交频率只有 s=1 的 18%**。这不是 adverse selection 问题，是**市场深度本身的限制**——book 顶端吃不下 15 张的大单。

**推论**：继续放大 size 到 20-50 可能让 SR 饱和甚至下降，因为 fill rate 会继续衰减而 std 不衰减。**需要 size×capital 2D sweep 验证**（§20.12）。

### 20.11.4 Polars 向量化 sim 重写：Stage 6 门槛失败 ❌

基于 §20.10 "要跑更多 sweep 加快速度" 的需求，尝试了完整 polars vectorized sim 重写（scope A：只支持 MidPriceStrategy baseline）：

```
src/btc_mm/vectorized/
├── book_trajectory.py  : SortedDict-based BBO 轨迹（5/5 tests ✅）
├── simulator_vec.py    : numpy+polars 的 decision+fill 管线（4/4 tests ✅）
tests/test_book_trajectory.py  : BBO 与 legacy OrderBook 完全一致
tests/test_vectorized_sim.py   : PnL 差距 < 容差（$0.86 diff on 15min window）
```

**Correctness ✅**：PnL 差距 1-6%（queue_ahead 近似造成），fills 差 1-3%。

**Speed ❌ Stage 6 gate FAILED**：

| Window | Legacy | Vec | Speedup |
|---|---:|---:|---:|
| D14 US eve（1h 重窗口，size=1）| **31.00s** | 33.46s | **0.93×** |
| D14 US eve（size=5）| 31.54s | 32.76s | 0.96× |
| D1 calm（1h 轻窗口）| 12.60s | 12.14s | 1.04× |

**门槛是 ≥2×，实际 0.93-1.04×，即打平甚至略慢**。

### 20.11.5 为什么 polars 向量化没加速？

**核心误判**：以为 `max(dict)` 是瓶颈（O(N_levels)）。实际 profile 不到——500-level dict 的 max 是**微秒级**，完全不重要。

**真正的瓶颈在 Python iteration overhead**：
- Event 对象创建（`Event(ts, seq, action, bids, asks)`）
- for-loop 本身（~30k-50k evt/s Python limit）
- 调度 callback (`strategy.on_event`, `sim.on_book_event`)
- dict update 也已经很快（~200ns each）

**换 SortedDict 的副作用**：
- BBO 查询从 O(N) 到 O(log N) —— 但 N=500 下 500 vs 9 微秒差距可忽略
- Insert 从 O(1) 到 O(log N) —— 变慢
- 净效应：基本抵消，可能略慢

**Polars DataFrame 构建本身昂贵**：
- `pl.DataFrame({...})` on 500k rows × 9 columns 要分配 ~200 MB
- 这是纯额外开销，在 legacy 路径里不存在

### 20.11.6 正确的加速路径（没做，留给后来者）

| 方案 | 预期加速 | 代价 |
|---|---:|---:|
| **Cython/C extension for `iter_events` + `OrderBook.apply`** | 3-5× | 1-2 天工程 |
| Numba（如果 llvmlite wheel 编译得过）| 2-3× | 大量重写，M 系列 Apple Silicon 有已知坑 |
| ~~Polars 向量化（本次尝试）~~ | ❌ 0.93-1.04× | 已做，失败 |
| 接受现状 + 并行（当前 8-worker）| 1× | 0，已经是这样 |

**教训**：profile-driven optimization 比 "intuition-driven rewrite" 重要得多。下次要优化之前必须先 **py-spy profile** 确认热点，不要再凭感觉判断瓶颈在哪。

### 20.11.7 Vectorized sim 保留作交叉验证

虽然没加速，**vectorized sim 代码全部保留**（`src/btc_mm/vectorized/`, 9 tests 全过）。价值：
- 作为 legacy sim 的 **alternative implementation**，将来 legacy 改动时可交叉对比
- `build_book_trajectory()` 输出可用于 EDA / 画图 / 分析（polars DF 比遍历 OrderBook 方便）
- **不 integrate 进 sweep** — legacy path 继续使用

---

## 20.12 Size Extension Sweep：发现 SR 峰值 + 真正的 production sweet spot（2026-04-20）

### 20.12.1 动机

§20.11.1 的 size stress test 只扫到 s=15，**SR 单调涨到 0.91 看不到拐点**。fills/contract 已经衰减到 18%（§20.11.3），但 SR 还在涨——这个反直觉现象需要解释。关键假设：
- **假设 A**：SR 会在 size=20-30 饱和或下降（market depth 限制）
- **假设 B**：SR 继续涨到 size=50+（rebate 压倒一切）
- **假设 C**：已经过了峰值，s=15 其实就是最优

### 20.12.2 Sweep 设计的巧思

**关键洞察**：capital 只影响 post-hoc lvg/ROI 报表，**不影响 sim 行为**。所以：

```
原始想法：size × capital 2D grid = 6 × 5 × 8 windows = 240 configs ≈ 30 min
巧思版：  size 1D × capital 后处理 = 6 × 8 windows = 48 configs ≈ 5 min
          + 后处理对 5 个 capital level 计算等价 lvg
节省 5× 计算
```

**跑完 5.3 min**（`notebooks/test_size_extension_sweep.py`）。

### 20.12.3 SR 单峰曲线（假设 A 胜出）

| Size | Sum PnL | Std | SR | Fills/contract | Max Notional |
|---:|---:|---:|---:|---:|---:|
| 3 | +$676 | 325 | 0.73 | 5,553 | $0.55M |
| 5 | +$1,149 | 508 | 0.80 | 4,068 | $0.81M |
| 10 | +$2,285 | 924 | 0.87 | 2,539 | $1.51M |
| **20** | **+$4,205** | 1,591 | **0.93** ⭐ 峰值 | 1,481 | $2.40M |
| 30 | +$5,580 | 2,159 | 0.91 | 1,075 | $3.15M |
| 50 | +$8,467 | 3,337 | 0.90 | 704 | $4.49M |

**SR 在 s=20 达峰 0.93，之后轻微回落 0.90-0.91**。拐点在 20 和 30 之间。

**为什么 s=20 最优**：
- Fill rate 每张合约的衰减（5553→704）是 market depth 限制，**不可逆**
- 但 size 放大带来的**单位 fill 赚更多 rebate/spread**（§20.11.2 super-linear efficiency 现象）在 s ≤ 10 有效
- 两个力在 s=20 左右交叉——size 再大，rebate 增益追不上 fill rate 衰减

### 20.12.4 Cross-capital Leverage 矩阵

对每个 size，`max_notional` 是 sim 内生的（inventory 在该窗口的峰值名义金额），capital 是 divisor：

| Size | max_notional | lvg @ 50k | @ 100k | @ 200k | @ **500k** | @ 1M |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | $0.55M | 11.0× | 5.5× | 2.8× | 1.1× | 0.6× |
| 5 | $0.81M | 16.3× | 8.1× | 4.1× | 1.6× | 0.8× |
| 10 | $1.51M | 30.2× | 15.1× | 7.6× | 3.0× | 1.5× |
| 20 | $2.40M | 48.1× | 24.0× | 12.0× | **4.8×** ✅ | 2.4× ✅ |
| 30 | $3.15M | 63.1× | 31.5× | 15.8× | 6.3× ✅ | 3.2× ✅ |
| 50 | $4.49M | 89.7× | 44.9× | 22.4× | 9.0× ⚠️ | 4.5× ✅ |

✅ = lvg ≤ 10× 生产可接受线，⚠️ = 临界值。

### 20.12.5 ROI%/8h 矩阵

| Size | sum_pnl | ROI @ 50k | @ 100k | @ 200k | @ **500k** | @ 1M |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | $676 | 1.35% | 0.68% | 0.34% | 0.14% | 0.07% |
| 5 | $1,149 | 2.30% | 1.15% | 0.57% | 0.23% | 0.11% |
| 10 | $2,285 | 4.57% | 2.28% | 1.14% | 0.46% | 0.23% |
| 20 | $4,205 | 8.41% | 4.20% | 2.10% | **0.84%** | 0.42% |
| 30 | $5,580 | 11.16% | 5.58% | 2.79% | 1.12% | 0.56% |
| 50 | $8,467 | 16.93% | 8.47% | 4.23% | **1.69%** | 0.85% |

### 20.12.6 生产可接受方案 ranking（lvg ≤ 10×）

| 排名 | Size | Capital | SR | Lvg | ROI/8h | 月化粗估 | Max DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| 🥇 | **20** | **500k** | **0.93** | 4.80× | 0.84% | ~76% | $7,592 |
| 🥈 | 20 | 1M | 0.93 | 2.40× | 0.42% | ~38% | $7,592 |
| 🥉 | 30 | 500k | 0.91 | 6.31× | 1.12% | ~101% | $10,051 |
| 4 | 30 | 1M | 0.91 | 3.15× | 0.56% | ~50% | $10,051 |
| 5 | **50** | 500k | 0.90 | **8.97×** | **1.69%** | ~**152%** | $14,643 |

\*月化按 1.1% × (8h × 30 × 24/8) 粗估，非线性，实盘会差异。

### 20.12.7 最终 production 推荐（盖棺定论）

**三档方案**：

**🎯 首选（均衡）**：`MidPriceStrategy(size=20, requote_ms=100)` @ $500,000 USDT
- **SR 0.93**（全 Phase 0-5.2 实验最高）
- Lvg 4.80×（非常健康，远低于 10× 生产红线）
- 月化 ROI ~76%（粗估）
- Max DD $7,592 = 1.5% of capital
- **风控配置**：daily loss stop -$10,000 + max_inv 3,000 contracts 硬线

**🛡 保守版**：`size=20 @ 1M`
- SR 0.93 同
- Lvg 2.40× 近乎无风险
- ROI ~38% 月化，资金使用率低
- 适合**已有 1M+ 闲置资金**的用户

**🔥 激进版**：`size=50 @ 500k`
- SR 0.90（轻微降）
- Lvg 8.97× 临界
- 月化 ROI ~152%（翻倍）
- 需要 exchange 侧 margin 充足 + 更激进 kill switch

### 20.12.8 完整 Phase 0-5.2 SR 王位更迭史

| 阶段 | 节 | 王者 | SR | 备注 |
|---|---|---|---:|---|
| §11 | Phase 2 | MidPrice s=1 @ 10k, 1h D1 window | - | single-window, biased |
| §17 | Multi-hour | MidPrice s=1 @ 10k, 8-win | **0.65** | 原 "baseline" 定义 |
| §18 | P4v2 attempt | 仍然 MidPrice s=1 @ 10k | 0.65 | P4v2 SR 0.18 失败 |
| §20.5 | Phase 5.1 sweep | 仍然 MidPrice s=1 @ 10k | 0.65 | D ofi=.6 SR 0.14 失败 |
| §20.10 | Phase 5.2 @ 100k | **R5 MidPrice s=5 @ 100k** | **0.80** | 首次打破 baseline |
| §20.11 | Size stress | MidPrice s=15 @ 100k | 0.91 | SR 单调未饱和 |
| **§20.12** | **Size extension** | **MidPrice s=20 @ 500k** | **0.93** ⭐ | **SR 峰值定位** |

**关键教训**：
1. **single-axis sweep 容易骗人**：size=1 @ 10k 曾被认为是"全局最优"，实际 3 个维度（size/capital/regime）都错位
2. **SR 的饱和点反而来自 market depth**：rebate+spread 效应在 s=10-20 饱和，不是 adverse selection
3. **Capital 不改变 SR 但改变生产可行性**：SR 是 capital-invariant 的 mean/std 比，但 lvg 是 capital-dependent 的
4. **post-hoc 多 capital 分析比 2D sweep 省 5×**：sim 行为 capital-invariant，一次运行多视角分析

### 20.12.9 剩余未探索维度（留给后来者）

- **Latency sensitivity**: 3 段延迟 {0.5, 1.5, 3, 5, 10}ms × s=20 @ 500k × 8 windows → 评估 colo 优势敏感度
- **Train/test 分割**：前 15 天训练 s/capital，后 16 天测试稳健性
- **跨 regime 自适应**：s=20 在 D11 Sun 亏 -$931，D14 US eve 赚 +$2,754——regime detector 能否动态调 size？
- **实盘 vs 仿真校准**：本项目所有结论建立在 queue-conservative sim 上，实盘 queue priority 可能更好或更差

---

## 21. Open Items

### 已完成（Phase 0-5.1 全流程）
- [x] ~~全天 baseline + Phase 3 对比~~ → §16
- [x] ~~Phase 4 多 regime 平均下是否依然损 PnL~~ → §17（0/8 wins 确认亏）
- [x] ~~Phase 4 v2 (dd=50/25) 完整 8-window 测试~~ → §18（SR 0.18 < baseline 0.65）
- [x] ~~Phase 5 MVP（AS skew + inside-spread + multi-level）~~ → §20.1（506× lvg bug）
- [x] ~~Phase 5.0b risk fix（hard cap + size taper）~~ → §20.2（PnL 塌方到 -$62）
- [x] ~~Phase 5.1 OFI 信号集成 + 8 tests~~ → §20.3
- [x] ~~Phase 5.1 参数 sweep（5 变体 × 8 windows）~~ → §20.5（best SR 0.14，仍负）
- [x] ~~**iter_events predicate pushdown**~~ → §20.4（7.4× 速度）
- [x] ~~后台任务启动脚本加 `-u` 改用 `> log 2>&1 &`~~ → §18 教训

### 可选（给任务方的最终报告素材）
- [ ] Latency sweep `{0.5, 1, 1.5, 3, 5, 10}` ms × {baseline, D ofi=.6 c=50}：sub-ms 差异在 1ms 粒度 ts 下不可分辨，但 3/5/10 ms 应能看出 baseline 优势是否随延迟消失
- [ ] 时段稳健性：前 15 天训练调 OFI 系数，后 16 天测试——但 sweep 结果已表明 OFI 不稳，优先级低
- [ ] PnL 曲线图 + drawdown 图（matplotlib from `pnl_samples`）
- [ ] 回去问对方的几个问题：turnover 硬门槛？SR vs Calmar 权重？baseline 21× lvg 是否可接受？

### 不再做（结论明确）
- ~~参数 sweep：P4v2 dd 阈值精调（40/20, 50/25, 60/30, 70/35）~~ → §18 已证明 binary dd-stop 框架错，调参无用
- ~~Phase 5 cap 参数再细调（20/35, 25/40, 35/60）~~ → §20.9 架构上限结论

### 技术欠债（非关键）
- [ ] `iter_events` Python 层慢（~31k evt/s），profile 后可考虑 numba 或 numpy 化。但 pushdown 后 5.9 min 跑完 40 configs，边际价值低。
- [ ] 多策略共享 iter_events 输出（同一 window 内可共用一次扫描），可再省 60%。优先级：pushdown 做完已够用。
- [ ] 实盘前：size 必须 round 到整数合约（OKX 最小 1 张）——目前仿真里允许小数，上线前必须 guard。

### 21.1 2026-04-20 轻量 perf pass（已做）

目标：先拿低风险优化，缩短研究迭代时间；不改撮合语义，不引入 Cython/Numba。

已落地：
- `backtest.py`：`trades` 改成先 `select/filter` 再 `sort/collect`，避免 window backtest 先处理整段无关数据
- `backtest.py`：内部 `_Event` wrapper 改成 tuple，少一层热路径对象分配
- `backtest.py` / `simulator.py` / `orderbook.py`：热 dataclass 加 `slots=True`
- `backtest.py`：同一进程内对相同 `trades_paths + [start_ts, end_ts)` 做 `lru_cache`
- `metrics.py`：BBO `mid` parquet 读取做 `lru_cache`

验证：
- `micromamba run -n btc-mm-py311 pytest -q` → `118 passed`
- `notebooks/compare_phase2_vs_phase3.py` 数值结果不变

实测（2026-04-20，本机）：
- 同一 1h window + same config 重复运行：`~4.63s -> ~4.45s`，后续稳定在 `~4.40s`
- `compare_phase2_vs_phase3.py`：单 config 用时约从 `5/8/8s` 压到 `4/7/7s`

结论：
- 这些优化有效，但只是 **几乎免费的小提速**，不是数量级变化
- 当前主瓶颈仍然是 `iter_events()` 的 Python event 构造 + `run_backtest()` 的逐条 dispatch
- 如果后面要追 `2x~5x`，正确方向仍是：
  1. raw tuple / batched replay，继续减少 Python 对象层
  2. `iter_events + OrderBook.apply` 做 Cython/Numba
  3. 多策略共享同一 window 的 book replay 输出

### 21.2 2026-04-20 Cython POC（OrderBook.apply）

目标：验证这个项目是否适合走 Cython 路线，而不是继续停留在概念层。

实现：
- 新增 `setup.py` + `pyproject [build-system]`，允许 editable install 时编译 C extension
- 新增 `src/btc_mm/_cy_orderbook.pyx`
- `orderbook.py` 中 `OrderBook.apply()` 优先调用 compiled `apply_event()`，失败时自动 fallback 到纯 Python
- 加入环境变量开关：`BTC_MM_DISABLE_CYTHON=1` 可强制关闭 compiled path，便于 A/B benchmark

验证：
- `micromamba run -n btc-mm-py311 python -m pip install -e '.[dev]'`
- 扩展已成功加载：`btc_mm._cy_orderbook.cpython-311-x86_64-linux-gnu.so`
- `micromamba run -n btc-mm-py311 pytest -q` → `118 passed`

A/B 实测（同一 1h window, MidPrice size=1）：
- `Cython on`: `4.288s`, `4.311s`, `4.356s`
- `Cython off`: `4.570s`, `4.600s`, `4.641s`
- 量级：约 **6%** 提速，结果数值完全一致

结论：
- `Cython` 在这个 repo **不是无效方向**
- 但只编译 `OrderBook.apply()` 还不够，收益偏“小而真实”
- 真正值得继续 Cython 化的下一层应是：
  1. `iter_events()` 的 batch decode / seq grouping
  2. `run_backtest()` 的 event dispatch 热循环
  3. 若仍不够，再看 `simulator.on_trade()` 的 matching path

快速 A/B 命令：
```bash
micromamba run -n btc-mm-py311 python - <<'PY'
import btc_mm.orderbook as ob
print(ob._apply_event_fast is not None)
PY

micromamba run -n btc-mm-py311 env BTC_MM_DISABLE_CYTHON=1 python notebooks/compare_phase2_vs_phase3.py
micromamba run -n btc-mm-py311 python notebooks/compare_phase2_vs_phase3.py
```

### 21.3 2026-04-20 profile-driven 3× 加速（Stage A + B1 + A2）

动机：用户问"要不要用 C 重写所有主流程"。先按 §20.11.5 教训 **profile 再决定**，
而不是凭感觉动刀。结论：**不需要 C，Cython + 缓存三步拿到 3×**。

#### Profile baseline（`compare_phase2_vs_phase3.py`，3 configs × 1h window）

`cProfile` tottime top-3：
- `iter_events` — **11.41s（48%）**，Python batch→pylist→for→tuple→Event 构造
- `max(dict)` = `best_bid` — **3.28s（14%）**，1.2M 次扫 ~400 档
- `min(dict)` = `best_ask` — **3.27s（14%）**，1.29M 次扫 ~400 档
- `sim` + `strategy` 自身加起来 **< 5%**

**关键洞察**：全量 C 改写的对象（sim/strategy）只占 < 5%，
改完天花板就 5%；真正瓶颈 76% 集中在两处，都天生适合 Cython。

#### 三步落地

**Stage A — BBO eager cache（`orderbook.py`）**
- `OrderBook` 加 `_best_bid` / `_best_ask` slot 字段
- `apply()` 末尾一次性计算 `max(bids)` / `min(asks)` 存入缓存
- `best_bid` / `best_ask` property 改为返回缓存
- 安全性：grep 确认仓内仅 `apply()` 会动 `bids`/`asks` dict
- 结果：**18s → 15s（1.17×）**，`microprice()` cumtime 3.68 → 0.37s

**Stage B1 — Cython 化 `iter_events` seq grouping**
- `_cy_orderbook.pyx` 新增 `build_events_batch()`：typed memoryviews
  (`const long[:]`, `const double[:]`, `const unsigned char[:]`) 扫一个 batch
- Python 层用 `batch.column(...).to_numpy(zero_copy_only=False)` 拿数值列
- `side` 字符串用 `pyarrow.compute.equal(..., "bid").to_numpy().astype(uint8)` 一次性转 bool mask
- `action` 保持 pylist（仅 seq 边界读一次）
- Cython 返回完成的 Event 列表 + 跨 batch 延续状态
- Python fallback 保留：env `BTC_MM_DISABLE_CYTHON=1` 可切换
- 坑：pyarrow `to_numpy()` 返回只读 buffer → memoryview 必须 `const`（第一次编译忘了，6 tests 报 `buffer source array is read-only`，加 const 后全绿）
- 结果：`iter_events` tottime **11.51 → 5.12s（2.2×）**，总 **15s → 12s**

**Stage A2 — 增量 BBO in Cython `apply_event`**
- 签名从 `apply_event(...)` 改为 `apply_event(..., prev_bb, prev_ba) -> (new_bb, new_ba)`
- snapshot 路径：清空后仍 `max(bids)` / `min(asks)` 重算（正确性优先）
- update 路径：逐条 update 时增量追踪
  - 加单：若 `p > cur_bb` 则 `cur_bb = p`
  - 减档（`size==0`）：若 `p == cur_bb` 则 `rescan_bids = True`
  - 扫完后 `rescan_bids=True` 才 `max(bids)`，否则直接用 tracked 值
- `OrderBook.apply()` 接住返回值直接赋 `_best_bid` / `_best_ask`
- 结果：`max/min` tottime **4.28s → 0**（从 top-15 消失），总 **12s → 6s**

#### 最终对比

| 版本 | Wallclock | cProfile total | `iter_events` tot | `max/min` tot |
|---|---:|---:|---:|---:|
| Baseline | 18s | 23.6s | 11.41s | 6.55s |
| + Stage A | 15s | 21.4s | 11.51s | 4.30s |
| + B1 | 12s | 14.8s | 5.12s | 4.28s |
| **+ A2** | **6s** | **10.2s** | 5.07s | **~0** |

**端到端 3× wallclock**，**数值全部相同**（fills/PnL/Sharpe/adverse_bps），**118 tests 全过**。

#### 剩余时间分布（post-A2 的 10.2s cProfile）
- `iter_events` 5.07s（50%）——per-batch pyarrow/numpy 转换 + generator yield overhead
- `apply` 1.33s（13%）
- `heapq.merge` + `run_backtest` dispatch 1.05s
- `strategy` + `sim` 自身 ~0.9s
- `microprice` 0.30s

#### 教训 / 纪律

1. **"要不要用 C 重写"问题：先 profile**。§20.11.5 已有相同教训，这次同样适用。
   没 profile 就动全量 C 改写 = 1–2 周工作量换 < 5% 边际（被改对象不是热点）。
2. **Cython ≈ 80–95% of C 的性能、10% 的工作量**。这个项目的瓶颈（循环+dict+numpy
   interop）全都是 Cython 的舒适区，没有"非 C 不可"的场景。
3. **Stage A 看起来只 1.17× 不够亮眼，但为后续解锁 A2**：先把 BBO 从 property
   改成字段，A2 的"增量追踪 + 返回新 BBO"才能干净落地。先后顺序有意义。
4. **过度优化警戒线**：3× 之后继续挤 `iter_events` 剩余 50% 的边际收益骤降，
   要做的是 Stage C（shared replay）去 sweep workflow 拿 N×，不是继续砍 iter。

#### 快速回归验证命令
```bash
# 编译（改过 .pyx 之后）
micromamba run -n btc-mm-py311 python -m pip install -e '.[dev]'

# 回归
micromamba run -n btc-mm-py311 pytest -q tests/             # 118 passed
micromamba run -n btc-mm-py311 python notebooks/compare_phase2_vs_phase3.py
# 期待 fills=1756/2073/2268, PnL=+0.55/+3.05/+4.77, Sharpe=+1.75/+13.85/+36.08

# A/B: 强制关 Cython 对照
micromamba run -n btc-mm-py311 env BTC_MM_DISABLE_CYTHON=1 \
    python notebooks/compare_phase2_vs_phase3.py

# 继续 profile
micromamba run -n btc-mm-py311 python -m cProfile -o profiling/prof.out \
    notebooks/compare_phase2_vs_phase3.py
micromamba run -n btc-mm-py311 python -c \
    "import pstats; pstats.Stats('profiling/prof.out').strip_dirs().sort_stats('tottime').print_stats(15)"
```

---

## 22. 命令速查

```bash
# 当前机器建议使用 micromamba
micromamba activate btc-mm-py311

# 或单次执行
micromamba run -n btc-mm-py311 python -V

# Ingest
micromamba run -n btc-mm-py311 python -m btc_mm.ingest trades --day 2026-01-01
micromamba run -n btc-mm-py311 python -m btc_mm.ingest trades              # 全月
micromamba run -n btc-mm-py311 python -m btc_mm.ingest ob --day 2026-01-01
micromamba run -n btc-mm-py311 python -m btc_mm.ingest ob --overwrite      # 重跑

# 快速 peek parquet
micromamba run -n btc-mm-py311 python -c "import polars as pl; print(pl.scan_parquet('data/processed/ob/2026-01-01.parquet').head(5).collect())"

# 抽查原始 tar.gz 完整性
tar -tzf "data/raw/ob/BTC-USDT-SWAP-L2orderbook-400lv-2026-01-01.tar.gz" > /dev/null && echo OK

# 跑策略对比（1 小时窗口）
micromamba run -n btc-mm-py311 python notebooks/compare_phase2_vs_phase3.py
micromamba run -n btc-mm-py311 python notebooks/compare_phase3_vs_phase4.py

# 后台跑长任务（记得 -u 避免 buffer 吞日志）
micromamba run -n btc-mm-py311 python -u notebooks/fullday_phase2_vs_phase3.py > logs/run.log 2>&1 &

# 所有测试
micromamba run -n btc-mm-py311 pytest -q

# 磁盘空间
df -h /
du -sh data/processed/*
```

---

## 23. 2026-04-21 暂停与交接结论

这次先暂停项目，原因不是“还差一点点调参就能成”，而是到目前为止，
**最重要的反证已经基本出现了**：

1. 旧的 `MidPrice s=20 @ $500k`“SR 王”结论只成立于早期 1h sweep，不足以支撑连续运行
2. 连续天 / full-month 方向真正暴露出来的是 inventory blow-up，而不是 skew 不够精细
3. 7 天 rescue sweep 里，linear skew 和 sigma-adaptive skew 都没有救回来
4. toxicity filter 有帮助，但最好配置仍没超过 cap-only baseline
5. 目前唯一值得继续认真验证的是 `capped baseline + real daily stop`，但它还没有 full-month 证据

给后续接手者的正式入口：

- 先读 [`docs/pause-summary-2026-04-21.md`](pause-summary-2026-04-21.md)
- 再看本日志 §20.10 之后的 full-month / rescue path 相关记录
- 性能方面直接从 §21.1–§21.3 继续，不需要再回到“全量 C 重写”的讨论

这次交接会保留 sweep notebook、小体积结果 parquet、性能优化代码和文档；
`profiling/` 与 `results/intraday_baseline/` 这类本地中间产物不进仓库历史。
