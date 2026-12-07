"""Benchmark one aggregation (mean visit/conversion by treatment) across engines.

    python -m abkit.bench          # writes reports/results/benchmark.csv

Each engine runs in a fresh subprocess so peak memory is measured cleanly."""
from __future__ import annotations

import json
import subprocess
import sys
import time

import pandas as pd

from abkit.ingest import PARQUET, RAW, ROOT, parquet_sql

TASKS = {
    "pandas (CSV)": "pandas_csv",
    "pandas (Parquet)": "pandas_parquet",
    "DuckDB (Parquet)": "duckdb",
    "Spark local (Parquet)": "spark",
}


def _run(task: str) -> dict:
    import psutil

    t0 = time.perf_counter()
    if task == "pandas_csv":
        df = pd.read_csv(RAW, usecols=["treatment", "visit", "conversion"])
        res = df.groupby("treatment")[["visit", "conversion"]].mean()
    elif task == "pandas_parquet":
        df = pd.read_parquet(PARQUET, columns=["treatment", "visit", "conversion"])
        res = df.groupby("treatment")[["visit", "conversion"]].mean()
    elif task == "duckdb":
        import duckdb
        res = duckdb.connect().sql(
            f"SELECT treatment, avg(visit), avg(conversion) FROM {parquet_sql(PARQUET)} GROUP BY 1"
        ).df()
    elif task == "spark":  # pragma: no cover - needs Java 17
        from pyspark.sql import functions as F

        from abkit.ingest import spark_session
        spark = spark_session("criteo-bench")
        t0 = time.perf_counter()  # exclude JVM start-up
        res = spark.read.parquet(str(PARQUET)).groupBy("treatment") \
            .agg(F.avg("visit"), F.avg("conversion")).toPandas()
    secs = time.perf_counter() - t0
    if sys.platform == "win32":
        peak = psutil.Process().memory_info().peak_wset
    else:  # pragma: no cover - platform branch
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # KiB on Linux
    assert len(res) == 2
    return {"seconds": secs, "peak_mem_mb": peak / 2**20}


def main() -> None:
    if len(sys.argv) > 1:
        print(json.dumps(_run(sys.argv[1])))
        return
    rows = []
    for label, task in TASKS.items():
        p = subprocess.run([sys.executable, "-m", "abkit.bench", task], cwd=ROOT,
                           capture_output=True, text=True)
        if p.returncode != 0:
            print(f"{label}: skipped ({p.stderr.strip().splitlines()[-1][:120]})")
            continue
        r = json.loads(p.stdout.strip().splitlines()[-1])
        rows.append({"engine": label, **r})
        print(f"{label}: {r['seconds']:.2f}s, peak {r['peak_mem_mb']:.0f} MB")
    out = ROOT / "reports" / "results" / "benchmark.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
