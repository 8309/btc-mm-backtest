"""Guard ingest against silent regressions.

Unit tests cover the filename/filter helpers.
Integration tests assert properties of the already-ingested day-01 parquet;
they skip if those files do not exist (fresh clone).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import pytest

from btc_mm import ingest

PROJ = Path(__file__).resolve().parents[1]
OB_DAY1 = PROJ / "data" / "processed" / "ob" / "2026-01-01.parquet"
TR_DAY1 = PROJ / "data" / "processed" / "trades" / "2026-01-01.parquet"

requires_ingested_day1 = pytest.mark.skipif(
    not OB_DAY1.exists() or not TR_DAY1.exists(),
    reason="requires ingested day-01 parquet (run `python -m btc_mm.ingest [ob|trades] --day 2026-01-01`)",
)


# ---------- unit ----------

def test_day_of_trades_zip():
    assert ingest._day_of(Path("BTC-USDT-SWAP-trades-2026-01-15.zip")) == "2026-01-15"


def test_day_of_ob_tar():
    assert ingest._day_of(Path("BTC-USDT-SWAP-L2orderbook-400lv-2026-01-01.tar.gz")) == "2026-01-01"


def test_day_of_no_match():
    assert ingest._day_of(Path("no-date-here.txt")) is None


def test_list_raw_filters_appledouble(tmp_path: Path):
    (tmp_path / "real.tar.gz").touch()
    (tmp_path / "._real.tar.gz").touch()
    (tmp_path / "._shadow.tar.gz").touch()
    result = ingest._list_raw(tmp_path, ".tar.gz")
    assert [p.name for p in result] == ["real.tar.gz"]


def test_list_raw_filters_by_suffix_and_sorts(tmp_path: Path):
    for name in ("z.zip", "a.zip", "m.zip", "other.tar.gz"):
        (tmp_path / name).touch()
    assert [p.name for p in ingest._list_raw(tmp_path, ".zip")] == ["a.zip", "m.zip", "z.zip"]


# ---------- integration: OB ----------

@requires_ingested_day1
def test_ob_schema_exact():
    types = {f.name: str(f.type) for f in pq.ParquetFile(OB_DAY1).schema_arrow}
    assert types == {
        "ts": "int64",
        "seq": "uint32",
        "action": "string",
        "side": "string",
        "price": "double",
        "size": "double",
        "num_orders": "uint32",
    }


@requires_ingested_day1
def test_ob_row_count_nonempty():
    assert pq.ParquetFile(OB_DAY1).metadata.num_rows > 1_000_000


@requires_ingested_day1
def test_ob_first_snapshot_is_400_plus_400():
    snap = pl.scan_parquet(OB_DAY1).filter(pl.col("seq") == 0).collect()
    assert snap.height == 800
    assert snap.filter(pl.col("side") == "bid").height == 400
    assert snap.filter(pl.col("side") == "ask").height == 400
    assert snap["action"].unique().to_list() == ["snapshot"]


@requires_ingested_day1
def test_ob_ts_within_utc_day():
    stats = pl.scan_parquet(OB_DAY1).select(
        pl.col("ts").min().alias("lo"),
        pl.col("ts").max().alias("hi"),
    ).collect()
    # 2026-01-01 00:00 UTC ... 2026-01-02 00:00 UTC
    assert stats["lo"][0] >= 1_767_225_600_000
    assert stats["hi"][0] < 1_767_312_000_000


@requires_ingested_day1
def test_ob_sides_exactly_bid_and_ask():
    sides = pl.scan_parquet(OB_DAY1).select(pl.col("side").unique()).collect()["side"].to_list()
    assert set(sides) == {"bid", "ask"}


@requires_ingested_day1
def test_ob_snapshot_is_not_crossed():
    snap = pl.scan_parquet(OB_DAY1).filter(pl.col("seq") == 0).collect()
    best_bid = snap.filter(pl.col("side") == "bid")["price"].max()
    best_ask = snap.filter(pl.col("side") == "ask")["price"].min()
    assert best_bid < best_ask


# ---------- integration: trades ----------

@requires_ingested_day1
def test_trades_schema_columns():
    names = {f.name for f in pq.ParquetFile(TR_DAY1).schema_arrow}
    assert names == {"ts", "trade_id", "side", "price", "size"}


@requires_ingested_day1
def test_trades_ids_unique():
    stats = pl.scan_parquet(TR_DAY1).select(
        pl.len().alias("n"),
        pl.col("trade_id").n_unique().alias("uniq"),
    ).collect()
    assert stats["n"][0] == stats["uniq"][0]


@requires_ingested_day1
def test_trades_sides_are_buy_or_sell():
    sides = pl.scan_parquet(TR_DAY1).select(pl.col("side").unique()).collect()["side"].to_list()
    assert set(sides) <= {"buy", "sell"}


@requires_ingested_day1
def test_trades_price_and_size_positive():
    mins = pl.scan_parquet(TR_DAY1).select(
        pl.col("price").min().alias("pmin"),
        pl.col("size").min().alias("smin"),
    ).collect()
    assert mins["pmin"][0] > 0
    assert mins["smin"][0] > 0
