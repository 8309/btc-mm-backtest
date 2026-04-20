"""Raw OKX data -> parquet (long-format book events, flat trades).

Usage:
    python -m btc_mm.ingest ob [--day 2026-01-01] [--overwrite]
    python -m btc_mm.ingest trades [--day 2026-01-01] [--overwrite]
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import typer

PROJ_ROOT = Path(__file__).resolve().parents[2]
RAW_OB = PROJ_ROOT / "data" / "raw" / "ob"
RAW_TRADES = PROJ_ROOT / "data" / "raw" / "trades"
OUT_OB = PROJ_ROOT / "data" / "processed" / "ob"
OUT_TRADES = PROJ_ROOT / "data" / "processed" / "trades"

OB_SCHEMA = pa.schema(
    [
        ("ts", pa.int64()),
        ("seq", pa.uint32()),
        ("action", pa.string()),
        ("side", pa.string()),
        ("price", pa.float64()),
        ("size", pa.float64()),
        ("num_orders", pa.uint32()),
    ]
)

DAY_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")

app = typer.Typer(add_completion=False, help="Raw -> parquet ingest.")


def _list_raw(dir_path: Path, suffix: str) -> list[Path]:
    return sorted(
        p for p in dir_path.iterdir()
        if p.name.endswith(suffix) and not p.name.startswith("._")
    )


def _day_of(path: Path) -> str | None:
    m = DAY_RE.search(path.name)
    return m.group(1) if m else None


def _iter_book_events(tar_path: Path) -> Iterator[dict]:
    proc = subprocess.Popen(
        ["tar", "-xzOf", str(tar_path)],
        stdout=subprocess.PIPE,
        bufsize=1 << 20,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            if line.strip():
                yield json.loads(line)
    finally:
        proc.stdout.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"tar exited with code {rc} on {tar_path}")


def _ingest_ob_day(tar_path: Path, out_path: Path, batch_rows: int = 500_000) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.parquet")

    ts_buf: list[int] = []
    seq_buf: list[int] = []
    action_buf: list[str] = []
    side_buf: list[str] = []
    price_buf: list[float] = []
    size_buf: list[float] = []
    orders_buf: list[int] = []

    writer = pq.ParquetWriter(tmp_path, OB_SCHEMA, compression="zstd", compression_level=3)
    n_events = 0

    def flush() -> None:
        if not ts_buf:
            return
        batch = pa.RecordBatch.from_pydict(
            {
                "ts": ts_buf,
                "seq": seq_buf,
                "action": action_buf,
                "side": side_buf,
                "price": price_buf,
                "size": size_buf,
                "num_orders": orders_buf,
            },
            schema=OB_SCHEMA,
        )
        writer.write_batch(batch)
        ts_buf.clear()
        seq_buf.clear()
        action_buf.clear()
        side_buf.clear()
        price_buf.clear()
        size_buf.clear()
        orders_buf.clear()

    try:
        for seq, evt in enumerate(_iter_book_events(tar_path)):
            n_events += 1
            ts = int(evt["ts"])
            action = evt["action"]
            for side_key, side_val in (("bids", "bid"), ("asks", "ask")):
                levels = evt.get(side_key)
                if not levels:
                    continue
                for level in levels:
                    ts_buf.append(ts)
                    seq_buf.append(seq)
                    action_buf.append(action)
                    side_buf.append(side_val)
                    price_buf.append(float(level[0]))
                    size_buf.append(float(level[1]))
                    orders_buf.append(int(level[2]) if len(level) > 2 else 0)
            if len(ts_buf) >= batch_rows:
                flush()
        flush()
    finally:
        writer.close()

    n_rows = pq.ParquetFile(tmp_path).metadata.num_rows
    tmp_path.rename(out_path)
    return n_events, n_rows


def _ingest_trades_day(zip_path: Path, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        csv_name = next(n for n in zf.namelist() if n.endswith(".csv"))
        data = zf.read(csv_name)
    df = pl.read_csv(
        io.BytesIO(data),
        schema={
            "instrument_name": pl.String,
            "trade_id": pl.Int64,
            "side": pl.String,
            "price": pl.Float64,
            "size": pl.Float64,
            "created_time": pl.Int64,
        },
    ).drop("instrument_name").rename({"created_time": "ts"}).select(
        ["ts", "trade_id", "side", "price", "size"]
    )
    df.write_parquet(out_path, compression="zstd", compression_level=3)
    return df.height


@app.command()
def ob(
    day: str = typer.Option(None, help="YYYY-MM-DD; omit for all days."),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Ingest OKX L2 orderbook tar.gz -> long-format parquet."""
    tars = _list_raw(RAW_OB, ".tar.gz")
    if day:
        tars = [p for p in tars if day in p.name]
    if not tars:
        typer.echo("no input files matched")
        raise typer.Exit(1)

    for tar_path in tars:
        d = _day_of(tar_path)
        if d is None:
            typer.echo(f"  skip (no date): {tar_path.name}")
            continue
        out_path = OUT_OB / f"{d}.parquet"
        if out_path.exists() and not overwrite:
            typer.echo(f"  skip {d} (exists)")
            continue
        t0 = time.time()
        n_evt, n_row = _ingest_ob_day(tar_path, out_path)
        dt = time.time() - t0
        mb = out_path.stat().st_size / 1e6
        typer.echo(f"  {d}: {n_evt:,} events -> {n_row:,} rows, {mb:.1f} MB, {dt:.1f}s")


@app.command()
def trades(
    day: str = typer.Option(None, help="YYYY-MM-DD; omit for all days."),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Ingest OKX trades zip -> parquet."""
    zips = _list_raw(RAW_TRADES, ".zip")
    if day:
        zips = [p for p in zips if day in p.name]
    if not zips:
        typer.echo("no input files matched")
        raise typer.Exit(1)

    for zip_path in zips:
        d = _day_of(zip_path)
        if d is None:
            continue
        out_path = OUT_TRADES / f"{d}.parquet"
        if out_path.exists() and not overwrite:
            typer.echo(f"  skip {d} (exists)")
            continue
        t0 = time.time()
        n_row = _ingest_trades_day(zip_path, out_path)
        dt = time.time() - t0
        mb = out_path.stat().st_size / 1e6
        typer.echo(f"  {d}: {n_row:,} trades, {mb:.1f} MB, {dt:.1f}s")


if __name__ == "__main__":
    app()
