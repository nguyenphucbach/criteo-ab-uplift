"""Download the Criteo Uplift v2.1 CSV and rebuild the Parquet from scratch.

    python -m abkit.ingest                 # DuckDB engine (default, no Java needed)
    python -m abkit.ingest --engine spark  # PySpark local mode (needs Java 17)

Writes data/criteo.parquet/treatment={0,1}/*.parquet and a fixed 10% sample.
"""
from __future__ import annotations

import argparse
import shutil
import time
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "criteo.csv.gz"
PARQUET = DATA / "criteo.parquet"
SAMPLE = DATA / "criteo_10pct.parquet"
# The same file sklift.datasets.fetch_criteo() downloads (Criteo Uplift v2.1).
URL = "https://github.com/maks-sh/scikit-uplift-data/releases/download/criteo-v1/criteo.csv.gz"

N_ROWS = 13_979_592
FEATURES = [f"f{i}" for i in range(12)]
OUTCOMES = ["visit", "conversion"]
COLUMNS = FEATURES + ["treatment", "exposure"] + OUTCOMES


def download(url: str = URL, dest: Path = RAW) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    return dest


def _select_sql(src: str) -> str:
    feats = ", ".join(f"CAST({f} AS FLOAT) AS {f}" for f in FEATURES)
    ints = ", ".join(f"CAST({c} AS TINYINT) AS {c}" for c in ["treatment", "exposure"] + OUTCOMES)
    return f"SELECT {feats}, {ints} FROM {src}"


def build_duckdb(raw: Path = RAW, out: Path = PARQUET, sample: Path = SAMPLE) -> None:
    for p in (out, sample):
        shutil.rmtree(p, ignore_errors=True)
    con = duckdb.connect()
    src = f"read_csv('{raw.as_posix()}', header=true)"
    con.execute(
        f"COPY ({_select_sql(src)}) TO '{out.as_posix()}' (FORMAT parquet, PARTITION_BY (treatment))"
    )
    con.execute(
        f"COPY (SELECT * FROM {parquet_sql(out)} USING SAMPLE 10 PERCENT (bernoulli, 42)) "
        f"TO '{sample.as_posix()}' (FORMAT parquet, PARTITION_BY (treatment))"
    )


def spark_session(app: str = "criteo"):  # pragma: no cover - needs Java 17
    """Local Spark. On Windows, JDK 16+ opens its selector over a Unix socket in the
    temp folder, which fails when that path has spaces; point it at a plain folder.
    Writing (and reading) local files on Windows also needs Hadoop's winutils.exe
    and hadoop.dll under %HADOOP_HOME%\\bin."""
    import os
    import sys

    from pyspark.sql import SparkSession

    if sys.platform == "win32":
        os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Djdk.net.unixdomain.tmpdir=C:/Users/Public")
    return (SparkSession.builder.master("local[*]").appName(app)
            .config("spark.driver.memory", "8g").getOrCreate())


def build_spark(raw: Path = RAW, out: Path = PARQUET, sample: Path = SAMPLE) -> None:  # pragma: no cover
    from pyspark.sql import functions as F

    spark = spark_session("criteo-ingest")
    df = spark.read.csv(str(raw), header=True, inferSchema=False)
    df = df.select(
        *[F.col(f).cast("float").alias(f) for f in FEATURES],
        *[F.col(c).cast("tinyint").alias(c) for c in ["treatment", "exposure"] + OUTCOMES],
    )
    df.write.mode("overwrite").partitionBy("treatment").parquet(str(out))
    spark.read.parquet(str(out)).sample(fraction=0.1, seed=42) \
        .write.mode("overwrite").partitionBy("treatment").parquet(str(sample))
    spark.stop()


def parquet_sql(path: Path = PARQUET) -> str:
    """DuckDB table expression for a partitioned Parquet directory."""
    return f"read_parquet('{path.as_posix()}/**/*.parquet', hive_partitioning=true)"


def load(sample: bool = False, columns: list[str] | None = None) -> pd.DataFrame:
    """Read the Parquet (never the CSV) through DuckDB into pandas."""
    path = SAMPLE if sample else PARQUET
    cols = ", ".join(columns or COLUMNS)
    df = duckdb.connect().sql(f"SELECT {cols} FROM {parquet_sql(path)}").df()
    for c in ("treatment", "exposure", "visit", "conversion"):
        if c in df:
            df[c] = df[c].astype("int8")
    return df


def row_count(path: Path = PARQUET) -> int:
    return duckdb.connect().execute(f"SELECT count(*) FROM {parquet_sql(path)}").fetchall()[0][0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["duckdb", "spark"], default="duckdb")
    args = ap.parse_args()
    download(URL, RAW)
    t0 = time.perf_counter()
    (build_spark if args.engine == "spark" else build_duckdb)(RAW, PARQUET, SAMPLE)
    n = row_count(PARQUET)
    print(f"{args.engine}: wrote {n:,} rows in {time.perf_counter() - t0:.1f}s")
    assert n == N_ROWS, f"expected {N_ROWS:,} rows, got {n:,}"


if __name__ == "__main__":
    main()
