"""Run the cells of 01_book_eda.ipynb as a script with explanatory comments.

Plots saved to results/eda/*.png so they can be viewed outside Jupyter.
"""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import time

import numpy as np
import polars as pl
import matplotlib

matplotlib.use("Agg")  # headless, render to file instead of screen
import matplotlib.pyplot as plt

from btc_mm.orderbook import replay

# ──────────────────────────────────────────────────────────────
# Cell 1: paths + constants
# ──────────────────────────────────────────────────────────────
# 目的：把后面要用的路径和常量集中一处，方便复用。
# TICK 和 CONTRACT 是 OKX BTC-USDT-SWAP 的硬参数，所有"换算"都要乘这两个。
PROJ = Path.cwd().resolve()
if PROJ.name == "notebooks":
    PROJ = PROJ.parent

DAY = "2026-01-01"
OB_PATH = PROJ / "data" / "processed" / "ob" / f"{DAY}.parquet"
TR_PATH = PROJ / "data" / "processed" / "trades" / f"{DAY}.parquet"
BBO_CACHE = PROJ / "data" / "processed" / "eda" / f"bbo_1s_{DAY}.parquet"
PLOT_DIR = PROJ / "results" / "eda"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

TICK = 0.1          # USDT，最小价格变动单位
CONTRACT = 0.01     # BTC / 合约张数；bid_sz=500 意味着 5 BTC

plt.rcParams["figure.dpi"] = 100
plt.rcParams["figure.figsize"] = (11, 3.5)

print("=" * 70)
print(f"PROJ     = {PROJ}")
print(f"DAY      = {DAY}")
print(f"OB_PATH  = {OB_PATH}  exists={OB_PATH.exists()}")
print(f"TR_PATH  = {TR_PATH}  exists={TR_PATH.exists()}")
print(f"TICK     = {TICK} USDT")
print(f"CONTRACT = {CONTRACT} BTC/张  (size=500 ↔ 5 BTC)")
print("=" * 70)


# ──────────────────────────────────────────────────────────────
# Cell 2: 建 1 秒粒度 BBO 缓存
# ──────────────────────────────────────────────────────────────
# 目的：OB parquet 5000 万行太重，没办法每次 EDA 都重 replay。
#      做一次全天 replay，每秒保留一个 BBO 快照（bid/ask + 量 + 订单数），
#      结果只有 86,400 行，小而全，后续所有分析都基于这张缓存表。
#
# 为什么"每秒一次"而不是"每 100ms"？
#   - 做市策略的参数调在秒级尺度（half_spread / skew 不会每 ms 变）
#   - 样本多 10 倍不带来新信息
#   - 但如果想看"微观"动态（adverse selection），需要更细粒度，那时再做
def build_bbo_1s(ob_path: Path, out_path: Path) -> pl.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    last_second = -1
    t0 = time.time()
    # replay() 是我们写的生成器，yield (ts_ms, book_ref)；book 是同一个对象反复 mutate
    for ts, book in replay(ob_path):
        sec = ts // 1000                           # 按秒取整
        if sec == last_second:
            continue                                # 同一秒内已记过，跳过后续更新
        bb, ba = book.best_bid, book.best_ask
        if bb is None or ba is None:
            continue                                # book 尚未初始化完成（理论不该发生）
        last_second = sec
        bid_sz, bid_ord = book.bids[bb]
        ask_sz, ask_ord = book.asks[ba]
        rows.append((ts, bb, ba, bid_sz, ask_sz, bid_ord, ask_ord))
    # 一次性构 DataFrame + 派生列；派生在 write 前做，parquet 就带着这些列
    df = pl.DataFrame(
        rows,
        schema=["ts", "bid", "ask", "bid_sz", "ask_sz", "bid_orders", "ask_orders"],
        orient="row",
    ).with_columns(
        mid=(pl.col("bid") + pl.col("ask")) / 2,
        spread=pl.col("ask") - pl.col("bid"),
        # microprice 的标准公式：小的一边决定价格偏向
        # 若 ask 很重、bid 很轻 → 权重 ask_sz 大 → 分子里 bb·ask_sz 占比大 → micro 靠 bb
        # 直觉：ask 方向承接能力弱 → 真实公允价更偏 bid
        micro=(pl.col("bid") * pl.col("ask_sz") + pl.col("ask") * pl.col("bid_sz"))
              / (pl.col("bid_sz") + pl.col("ask_sz")),
    )
    df.write_parquet(out_path, compression="zstd")
    print(f"  built {df.height:,} rows in {time.time()-t0:.1f}s")
    return df


print("\n## Cell 2: BBO 1s cache\n")
if BBO_CACHE.exists():
    bbo = pl.read_parquet(BBO_CACHE)
    print(f"loaded cache: {bbo.height:,} rows  ({BBO_CACHE})")
else:
    print("building cache (首次 ~3 min) ...")
    bbo = build_bbo_1s(OB_PATH, BBO_CACHE)
print("\n前 5 行：")
print(bbo.head())


# ──────────────────────────────────────────────────────────────
# Cell 3: spread 分布
# ──────────────────────────────────────────────────────────────
# 目的：看 spread 在 1 tick、2 tick、... 各占多少。
#      做市策略的 half_spread 下限 = 这个分布 + 逆选成本 + 手续费考虑。
#
# 关键判断：如果 >95% 时间都在 1 tick（BBO 紧贴），报价必须挂在 BBO 上才有成交希望；
#          如果经常 2+ tick，有"挤进去"的套利空间。
print("\n## Cell 3: spread 分布\n")
# 注意：spread/TICK 是浮点，0.1/0.1 不一定等于 1.0（IEEE 754 误差），
# 所以 `== 1` 会漏掉一大堆实际 1 tick 的样本。必须 round + 转 int。
spread_ticks = np.round(bbo["spread"].to_numpy() / TICK).astype(int)
print(f"spread (ticks): mean={spread_ticks.mean():.2f}, "
      f"median={np.median(spread_ticks):.0f}, "
      f"p90={np.percentile(spread_ticks, 90):.0f}, "
      f"p99={np.percentile(spread_ticks, 99):.0f}, "
      f"max={spread_ticks.max()}")
print(f"fraction at 1 tick:  {(spread_ticks == 1).mean() * 100:.1f}%")
print(f"fraction at 2 ticks: {(spread_ticks == 2).mean() * 100:.1f}%")
print(f"fraction ≥ 3 ticks:  {(spread_ticks >= 3).mean() * 100:.2f}%")

fig, ax = plt.subplots()
ax.hist(spread_ticks, bins=np.arange(0, 20) - 0.5, edgecolor="black")
ax.set(xlabel="Spread (ticks of 0.1 USDT)", ylabel="1-sec samples (log scale)",
       title=f"Spread distribution — {DAY}")
ax.set_yscale("log")
plt.tight_layout()
plt.savefig(PLOT_DIR / "03_spread_hist.png")
plt.close()


# ──────────────────────────────────────────────────────────────
# Cell 4: spread 时序
# ──────────────────────────────────────────────────────────────
# 目的：spread 全天稳定还是有波峰？
#      做市在 spread 突然宽的时刻（比如新闻、大单扫）最易被 adverse fill，
#      要识别这些时段，策略里做降频或暂停。
print("\n## Cell 4: spread 时序\n")
ts_sec = bbo["ts"].to_numpy() / 1000
# 把 ms epoch 转 UTC 小时（0–24）；vectorize 一下，避免 86k 次 list comp
hour_utc = np.array([
    datetime.fromtimestamp(t, tz=timezone.utc).hour
    + datetime.fromtimestamp(t, tz=timezone.utc).minute / 60
    for t in ts_sec
])

fig, ax = plt.subplots()
ax.plot(hour_utc, spread_ticks, linewidth=0.4, alpha=0.7)
ax.set(xlabel="Hour (UTC)", ylabel="Spread (ticks)",
       title=f"Spread time series — {DAY}")
ax.set_xlim(0, 24)
plt.tight_layout()
plt.savefig(PLOT_DIR / "04_spread_time.png")
plt.close()

# 顺便输出几个极端时刻的数字，看有没有可疑跳
print(f"max spread = {spread_ticks.max():.0f} ticks")
top_wide = (
    bbo.with_columns(spread_tick=(pl.col("spread") / TICK).cast(pl.Int64))
    .sort("spread_tick", descending=True)
    .head(5)
    .select("ts", "bid", "ask", "spread_tick")
)
print("spread 最宽的 5 个时刻：")
print(top_wide)


# ──────────────────────────────────────────────────────────────
# Cell 5: 成交到达率
# ──────────────────────────────────────────────────────────────
# 目的：每分钟多少笔 / 多少 BTC 成交？
#      这是"挂在 BBO 最多能成交多少次"的上限。实际 fill 数 = 成交 × 你的队列位置比例。
#
# ⚠️ 时区过滤：trades 文件命名是 SGT 日（详见 docs/setup-log.md §8），
#             硬过滤 ts 到 UTC 日边界。
print("\n## Cell 5: 成交到达率\n")
# UTC 2026-01-01 00:00:00 = 1767225600000 ms；00:00:00 次日 = 1767312000000 ms
UTC_START = 1_767_225_600_000
UTC_END = 1_767_312_000_000
# ⚠️ trades 文件是 SGT 日（UTC+8），所以 UTC 的 2026-01-01 跨两个 SGT 文件：
#    - trades/2026-01-01.zip 覆盖 UTC [Dec 31 16:00, Jan 1 16:00)
#    - trades/2026-01-02.zip 覆盖 UTC [Jan 1 16:00, Jan 2 16:00)
# 要得到完整 UTC 2026-01-01，必须读两个再过滤到 [UTC_START, UTC_END)。
trades = (
    pl.scan_parquet([
        str(PROJ / "data" / "processed" / "trades" / "2026-01-01.parquet"),
        str(PROJ / "data" / "processed" / "trades" / "2026-01-02.parquet"),
    ])
    .filter((pl.col("ts") >= UTC_START) & (pl.col("ts") < UTC_END))
    .collect()
)
print(f"trades (UTC {DAY}): {trades.height:,}")
print(f"  buy:  {trades.filter(pl.col('side')=='buy').height:,}")
print(f"  sell: {trades.filter(pl.col('side')=='sell').height:,}")

# 按"分钟"聚合：ts // 60_000 就是"第几分钟（自 epoch 起）"，group by 后得到每分钟统计
per_min = (
    trades
    .with_columns(minute=(pl.col("ts") // 60_000))
    .group_by("minute").agg([pl.len().alias("n"), pl.sum("size").alias("vol")])
    .sort("minute")
)
# 把 minute 索引转回 UTC 小时
min_hour = ((per_min["minute"].to_numpy() * 60_000) / 1000 / 3600) % 24

print(f"trades/min: mean={per_min['n'].mean():.1f}, "
      f"median={per_min['n'].median():.0f}, "
      f"max={per_min['n'].max():,}")
# CONTRACT=0.01 BTC/张，sum(size) 是张数
print(f"BTC/min:    mean={per_min['vol'].mean()*CONTRACT:.2f}, "
      f"max={per_min['vol'].max()*CONTRACT:.1f}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6))
ax1.plot(min_hour, per_min["n"].to_numpy(), linewidth=0.6)
ax1.set(ylabel="trades / min", title=f"Trade arrival — {DAY}")
ax2.plot(min_hour, per_min["vol"].to_numpy() * CONTRACT, linewidth=0.6, color="tab:orange")
ax2.set(xlabel="Hour (UTC)", ylabel="Volume (BTC / min)")
plt.tight_layout()
plt.savefig(PLOT_DIR / "05_trade_rate.png")
plt.close()


# ──────────────────────────────────────────────────────────────
# Cell 6: microprice vs mid
# ──────────────────────────────────────────────────────────────
# 目的：mid 是两端价格的平均，不考虑挂单量。microprice 加入量的不对称，
#      是一种"哪边更可能成交"的隐含信号。
#      如果 micro - mid 基本是 0（分布极窄），说明日内大部分时间 BBO 量均衡，
#      两者差别不大；反之如果有显著分散，Phase 3 用 microprice 值得做。
print("\n## Cell 6: microprice vs mid\n")
diff_ticks = ((bbo["micro"] - bbo["mid"]) / TICK).to_numpy()
print(f"micro - mid (ticks): mean={diff_ticks.mean():+.4f}, "
      f"std={diff_ticks.std():.3f}, "
      f"|diff| p50={np.percentile(np.abs(diff_ticks), 50):.3f}, "
      f"p95={np.percentile(np.abs(diff_ticks), 95):.3f}")
print(f"fraction |diff| > 0.1 tick: {(np.abs(diff_ticks) > 0.1).mean()*100:.1f}%")

# spread 异常大的几秒会让 micro - mid 变成十几到上百 ticks（micro 被重量端拉偏）。
# 这些 outlier 把主体分布挤到看不见，画图前裁到 ±1 tick（主体完全在此内）。
# 裁掉的极端样本很少（见下面打印），不影响形状判读。
clip = np.clip(diff_ticks, -1.0, 1.0)
n_clipped = int(np.sum(np.abs(diff_ticks) > 1.0))
print(f"clipped {n_clipped} outlier samples (|diff| > 1 tick) for the histogram")

fig, ax = plt.subplots()
ax.hist(clip, bins=60)
ax.axvline(0, color="red", linestyle="--", linewidth=1)
ax.set(xlabel="microprice − mid (ticks, clipped to ±1)", ylabel="Freq",
       title="Microprice vs mid")
plt.tight_layout()
plt.savefig(PLOT_DIR / "06_micro_minus_mid.png")
plt.close()


# ──────────────────────────────────────────────────────────────
# Cell 7: 短期 mid 波动率
# ──────────────────────────────────────────────────────────────
# 目的：估不同时间尺度的实现波动率。
#      做市要决定"quote 离 fair 多远"；一个常用框架：half_spread = k × sigma_{我能重新调价的时间尺度}。
#      如果撤单/重挂需要 100ms，用 100ms 的 sigma 就没意义；如果 1s 才能完整 cycle，那 1s sigma 是锚。
#
# 取对数收益率 diff(log(mid)) 是"几何布朗运动"的标准做法，单位 = 1（相对变化）。
# 乘 10000 → bps（basis points，万分之一）。
print("\n## Cell 7: 短期 mid 波动率\n")
mid = bbo["mid"].to_numpy()
print("horizon | realized vol/step | per √s  (便于和其他尺度比)")
print("-" * 55)
for horizon in (1, 10, 60):
    # mid[::horizon] 每 horizon 秒采一个，diff(log(.)) = 该 horizon 的对数收益
    ret = np.diff(np.log(mid[::horizon]))
    std_bps = ret.std() * 10_000
    print(f"{horizon:>4}s    | {std_bps:>6.2f} bps         | {std_bps/np.sqrt(horizon):>5.2f} bps/√s")


# ──────────────────────────────────────────────────────────────
# 汇总
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("plots saved:")
for p in sorted(PLOT_DIR.glob("*.png")):
    print(f"  {p.relative_to(PROJ)}   ({p.stat().st_size/1024:.0f} KB)")
print("=" * 70)
