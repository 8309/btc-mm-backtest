"""Metrics for maker backtests.

Consumes the output of `backtest.run_backtest` (fills + pnl_samples) and
produces Sharpe / Calmar / drawdown / turnover / adverse-fill analytics.

All functions are pure — no side effects on the simulator / strategy.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from btc_mm.simulator import Fill, TakerFill

MS_PER_YEAR = 365.0 * 24 * 60 * 60 * 1000.0


@lru_cache(maxsize=16)
def _load_bbo_mid(path: str) -> pl.DataFrame:
    return pl.read_parquet(path).select(["ts", "mid"]).sort("ts")


# ========= PnL curve =========

def pnl_to_frame(pnl_samples: list[dict], capital_usdt: float) -> pl.DataFrame:
    """Convert pnl_samples list to a DataFrame with a `ret` column
    (per-period return relative to capital)."""
    if not pnl_samples:
        return pl.DataFrame(schema={
            "ts": pl.Int64, "cash": pl.Float64, "inventory": pl.Float64,
            "mid": pl.Float64, "pnl": pl.Float64, "ret": pl.Float64,
        })
    df = pl.DataFrame(pnl_samples)
    df = df.with_columns(
        ret=(pl.col("pnl") - pl.col("pnl").shift(1)) / capital_usdt
    )
    return df


# ========= Sharpe / vol / drawdown / Calmar =========

def sharpe(df: pl.DataFrame, sample_interval_ms: int) -> float | None:
    """Annualized Sharpe from PnL samples.

    periods_per_year = MS_PER_YEAR / sample_interval_ms.
    """
    rets = df["ret"].drop_nulls().to_numpy()
    if len(rets) < 2 or rets.std(ddof=1) == 0:
        return None
    periods_per_year = MS_PER_YEAR / sample_interval_ms
    return float(rets.mean() / rets.std(ddof=1) * np.sqrt(periods_per_year))


def annualized_volatility(df: pl.DataFrame, sample_interval_ms: int) -> float | None:
    rets = df["ret"].drop_nulls().to_numpy()
    if len(rets) < 2:
        return None
    periods_per_year = MS_PER_YEAR / sample_interval_ms
    return float(rets.std(ddof=1) * np.sqrt(periods_per_year))


def max_drawdown(df: pl.DataFrame) -> dict:
    """Max drawdown in USDT and % of capital-normalized peak."""
    pnl = df["pnl"].to_numpy()
    if len(pnl) == 0 or np.all(np.isnan(pnl)):
        return {"max_dd_usdt": 0.0, "peak_idx": 0, "trough_idx": 0}
    # running max of pnl; drawdown = running_max - pnl (positive = drawdown depth)
    running_max = np.maximum.accumulate(pnl)
    dd = running_max - pnl
    trough_idx = int(np.argmax(dd))
    # peak is the running-max index just before trough
    peak_idx = int(np.argmax(pnl[: trough_idx + 1])) if trough_idx > 0 else 0
    return {
        "max_dd_usdt": float(dd[trough_idx]),
        "peak_idx": peak_idx,
        "trough_idx": trough_idx,
    }


def calmar(df: pl.DataFrame, sample_interval_ms: int, capital_usdt: float) -> float | None:
    """Annualized return / max drawdown ratio (both as fractions of capital)."""
    if df.height < 2:
        return None
    dd = max_drawdown(df)["max_dd_usdt"]
    if dd <= 0:
        return None
    total_pnl = float(df["pnl"][-1] - df["pnl"][0])
    duration_ms = int(df["ts"][-1] - df["ts"][0])
    if duration_ms <= 0:
        return None
    annual_pnl = total_pnl * MS_PER_YEAR / duration_ms
    return annual_pnl / dd


# ========= Fill / turnover / leverage summaries =========

def turnover_summary(
    fills: list[Fill],
    contract_size: float,
    capital_usdt: float,
) -> dict:
    notional = sum(f.price * f.size * contract_size for f in fills)
    return {
        "notional_usdt": notional,
        "turnover_x": notional / capital_usdt if capital_usdt > 0 else 0.0,
    }


def fill_summary(fills: list[Fill]) -> dict:
    bids = [f for f in fills if f.side == "bid"]
    asks = [f for f in fills if f.side == "ask"]
    total_rebate = sum(f.rebate for f in fills)
    return {
        "n_fills": len(fills),
        "n_bid_fills": len(bids),
        "n_ask_fills": len(asks),
        "bid_size_total": sum(f.size for f in bids),
        "ask_size_total": sum(f.size for f in asks),
        "rebate_usdt": total_rebate,
    }


def taker_summary(fills: list[TakerFill], contract_size: float) -> dict:
    buys = [f for f in fills if f.side == "buy"]
    sells = [f for f in fills if f.side == "sell"]
    notional = sum(f.price * f.size * contract_size for f in fills)
    total_size = sum(f.size for f in fills)
    return {
        "n_taker_fills": len(fills),
        "n_taker_buys": len(buys),
        "n_taker_sells": len(sells),
        "buy_size_total": sum(f.size for f in buys),
        "sell_size_total": sum(f.size for f in sells),
        "notional_usdt": notional,
        "fee_usdt": sum(f.fee for f in fills),
        "avg_price": notional / (total_size * contract_size) if total_size > 0 else None,
        "partial_fill_count": sum(1 for f in fills if not f.fully_filled),
    }


def inventory_summary(df: pl.DataFrame, mid_price: float, contract_size: float, capital_usdt: float) -> dict:
    if df.height == 0:
        return {"peak_abs_inv": 0.0, "peak_leverage_x": 0.0, "final_inv": 0.0}
    inv = df["inventory"].to_numpy()
    peak_abs = float(np.max(np.abs(inv)))
    peak_leverage = peak_abs * mid_price * contract_size / capital_usdt if capital_usdt > 0 else 0.0
    return {
        "peak_abs_inv": peak_abs,
        "peak_leverage_x": peak_leverage,
        "final_inv": float(inv[-1]),
    }


# ========= Adverse selection =========

def adverse_fill_analysis(
    fills: list[Fill],
    bbo_path: Path | str,
    horizons_ms: tuple[int, ...] = (1_000, 10_000, 60_000),
) -> pl.DataFrame:
    """For each fill, compute adverse bps at each horizon.

    Uses the BBO 1-sec cache (data/processed/eda/bbo_1s_<DAY>.parquet).
    adverse_bps > 0 = bad for us:
      - bid fill: price fell after we bought (we overpaid)
      - ask fill: price rose after we sold (we underpaid)
    """
    if not fills:
        return pl.DataFrame()

    bbo = _load_bbo_mid(str(Path(bbo_path).resolve()))
    fills_df = pl.DataFrame([
        {"fill_ts": f.ts, "side": f.side, "price": f.price, "size": f.size}
        for f in fills
    ]).sort("fill_ts")

    # For asof join we use `ts` as the common key column name; polars handles
    # the duplicate column elegantly when both sides share the key name.
    # Step 1: mid_at_fill (mid at or just before fill.ts)
    result = (
        fills_df.rename({"fill_ts": "ts"})
        .join_asof(
            bbo.rename({"mid": "mid_at_fill"}),
            on="ts",
            strategy="backward",
        )
        .rename({"ts": "fill_ts"})
    )

    # Step 2: for each horizon, look up mid at (fill_ts + h)
    for h in horizons_ms:
        probe = (
            result.select(
                pl.col("fill_ts") + h,
            ).rename({"fill_ts": "ts"}).sort("ts")
            .join_asof(
                bbo.rename({"mid": f"mid_after_{h}"}),
                on="ts",
                strategy="backward",
            )
            .drop("ts")
        )
        result = result.hstack(probe)

    # adverse_bps: positive = bad for us
    for h in horizons_ms:
        after = pl.col(f"mid_after_{h}")
        mid_at = pl.col("mid_at_fill")
        adverse = (
            pl.when(pl.col("side") == "bid")
            .then((mid_at - after) / mid_at * 10_000)
            .otherwise((after - mid_at) / mid_at * 10_000)
        )
        result = result.with_columns(adverse.alias(f"adverse_bps_{h}"))

    return result


def adverse_summary(adverse_df: pl.DataFrame, horizons_ms: tuple[int, ...]) -> dict:
    """Summarize mean / median adverse bps per side per horizon."""
    if adverse_df.is_empty():
        return {}
    out: dict[str, dict] = {}
    for h in horizons_ms:
        col = f"adverse_bps_{h}"
        if col not in adverse_df.columns:
            continue
        overall = adverse_df[col].drop_nulls()
        bid = adverse_df.filter(pl.col("side") == "bid")[col].drop_nulls()
        ask = adverse_df.filter(pl.col("side") == "ask")[col].drop_nulls()
        out[f"{h}ms"] = {
            "all_mean": float(overall.mean()) if overall.len() > 0 else None,
            "all_median": float(overall.median()) if overall.len() > 0 else None,
            "bid_mean": float(bid.mean()) if bid.len() > 0 else None,
            "ask_mean": float(ask.mean()) if ask.len() > 0 else None,
        }
    return out


# ========= Unified report =========

@dataclass
class Report:
    total_pnl_usdt: float
    return_pct: float
    sharpe: float | None
    calmar: float | None
    max_dd_usdt: float
    annualized_vol: float | None
    turnover: dict
    fills: dict
    inventory: dict
    taker: dict
    adverse: dict
    duration_h: float
    sample_interval_ms: int

    def pretty(self) -> str:
        lines = [
            "=" * 62,
            f"  Duration       : {self.duration_h:.2f} hours",
            f"  Total PnL      : {self.total_pnl_usdt:+.4f} USDT  ({self.return_pct:+.4f}% of capital)",
            f"  Sharpe (annl.) : {self.sharpe:+.2f}" if self.sharpe is not None else "  Sharpe         : n/a",
            f"  Calmar         : {self.calmar:+.2f}" if self.calmar is not None else "  Calmar         : n/a",
            f"  Max drawdown   : {self.max_dd_usdt:.4f} USDT",
            f"  Annl. vol      : {self.annualized_vol * 100:.2f}%" if self.annualized_vol is not None else "  Annl. vol      : n/a",
            "-" * 62,
            f"  Fills          : {self.fills['n_fills']:,} "
            f"(bid {self.fills['n_bid_fills']:,} / ask {self.fills['n_ask_fills']:,})",
            f"  Turnover       : {self.turnover['notional_usdt']:,.0f} USDT "
            f"({self.turnover['turnover_x']:.1f}× capital)",
            f"  Rebate total   : {self.fills['rebate_usdt']:+.4f} USDT",
            f"  Peak abs inv   : {self.inventory['peak_abs_inv']:.1f} contracts  "
            f"(leverage {self.inventory['peak_leverage_x']:.2f}×)",
            f"  Final inv      : {self.inventory['final_inv']:+.1f} contracts",
        ]
        if self.taker.get("n_taker_fills", 0):
            lines.extend([
                "-" * 62,
                f"  Taker fills    : {self.taker['n_taker_fills']:,} "
                f"(buy {self.taker['n_taker_buys']:,} / sell {self.taker['n_taker_sells']:,})",
                f"  Taker notional : {self.taker['notional_usdt']:,.0f} USDT",
                f"  Taker fee      : {self.taker['fee_usdt']:+.4f} USDT",
            ])
        if self.adverse:
            lines.append("-" * 62)
            lines.append("  Adverse fill (bps, positive = we got picked off):")
            for h, s in self.adverse.items():
                lines.append(
                    f"    @ {h:>6} : mean {s['all_mean']:+.3f}  "
                    f"(bid {s['bid_mean']:+.3f} / ask {s['ask_mean']:+.3f})"
                )
        lines.append("=" * 62)
        return "\n".join(lines)


def compute_report(
    backtest_summary: dict,
    capital_usdt: float = 10_000.0,
    contract_size: float = 0.01,
    bbo_path: Path | str | None = None,
    adverse_horizons_ms: tuple[int, ...] = (1_000, 10_000, 60_000),
) -> Report:
    """Compute a full Report from backtest output."""
    samples = backtest_summary["pnl_samples"]
    fills = backtest_summary["fills"]
    taker_fills = backtest_summary.get("taker_fills", [])
    interval_ms = backtest_summary["pnl_snapshot_ms"]

    df = pnl_to_frame(samples, capital_usdt)

    total_pnl = float(df["pnl"][-1]) if df.height > 0 and df["pnl"][-1] is not None else 0.0
    duration_h = (df["ts"][-1] - df["ts"][0]) / 3_600_000.0 if df.height >= 2 else 0.0
    final_mid = backtest_summary.get("final_mid") or 0.0

    adverse: dict = {}
    if bbo_path is not None and fills:
        adv_df = adverse_fill_analysis(fills, bbo_path, adverse_horizons_ms)
        adverse = adverse_summary(adv_df, adverse_horizons_ms)

    return Report(
        total_pnl_usdt=total_pnl,
        return_pct=total_pnl / capital_usdt * 100,
        sharpe=sharpe(df, interval_ms),
        calmar=calmar(df, interval_ms, capital_usdt),
        max_dd_usdt=max_drawdown(df)["max_dd_usdt"],
        annualized_vol=annualized_volatility(df, interval_ms),
        turnover=turnover_summary(fills, contract_size, capital_usdt),
        fills=fill_summary(fills),
        inventory=inventory_summary(df, final_mid, contract_size, capital_usdt),
        taker=taker_summary(taker_fills, contract_size),
        adverse=adverse,
        duration_h=duration_h,
        sample_interval_ms=interval_ms,
    )
