"""Ingestion, loading and benchmark code, run on a tiny synthetic CSV."""
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from abkit import bench, checks, ingest


@pytest.fixture()
def tiny(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame(rng.normal(size=(n, 12)), columns=ingest.FEATURES)
    df["treatment"] = (rng.random(n) < 0.85).astype(int)
    df["conversion"] = (rng.random(n) < 0.01).astype(int)
    df["visit"] = (rng.random(n) < 0.05).astype(int)
    df["exposure"] = df.treatment * (rng.random(n) < 0.04)
    raw = tmp_path / "criteo.csv.gz"
    df.to_csv(raw, index=False, compression="gzip")
    paths = SimpleNamespace(raw=raw, parquet=tmp_path / "c.parquet", sample=tmp_path / "s.parquet", n=n, df=df)
    for mod in (ingest, bench):
        monkeypatch.setattr(mod, "RAW", raw)
        monkeypatch.setattr(mod, "PARQUET", paths.parquet)
    monkeypatch.setattr(ingest, "SAMPLE", paths.sample)
    return paths


def test_build_and_load_round_trip(tiny):
    ingest.build_duckdb(tiny.raw, tiny.parquet, tiny.sample)
    assert ingest.row_count(tiny.parquet) == tiny.n
    assert sorted(p.name for p in tiny.parquet.iterdir()) == ["treatment=0", "treatment=1"]
    df = ingest.load()
    assert len(df) == tiny.n and list(df.columns) == ingest.COLUMNS
    assert df.visit.dtype == "int8"
    assert df.visit.sum() == tiny.df.visit.sum()
    assert 0 < len(ingest.load(sample=True, columns=["visit"])) < tiny.n / 4


def test_main_checks_row_count(tiny, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ingest"])
    monkeypatch.setattr(ingest, "N_ROWS", tiny.n)
    ingest.main()
    monkeypatch.setattr(ingest, "N_ROWS", tiny.n + 1)
    with pytest.raises(AssertionError):
        ingest.main()


def test_download_skips_existing_and_fetches_missing(tiny, tmp_path):
    assert ingest.download("http://unused", tiny.raw) == tiny.raw
    dest = tmp_path / "copy" / "c.csv.gz"
    ingest.download(tiny.raw.as_uri(), dest)
    assert dest.read_bytes() == tiny.raw.read_bytes()


@pytest.mark.parametrize("task", ["pandas_csv", "pandas_parquet", "duckdb"])
def test_bench_tasks(tiny, task):
    ingest.build_duckdb(tiny.raw, tiny.parquet, tiny.sample)
    r = bench._run(task)
    assert r["seconds"] >= 0 and r["peak_mem_mb"] > 0


def test_bench_main_collects_results(tiny, tmp_path, monkeypatch):
    def fake_run(cmd, **_):
        if cmd[-1] == "spark":
            return SimpleNamespace(returncode=1, stdout="", stderr="ModuleNotFoundError: pyspark")
        return SimpleNamespace(returncode=0, stdout=json.dumps({"seconds": 1.0, "peak_mem_mb": 2.0}), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["bench"])
    bench.main()
    out = pd.read_csv(tmp_path / "reports" / "results" / "benchmark.csv")
    assert list(out.engine) == ["pandas (CSV)", "pandas (Parquet)", "DuckDB (Parquet)"]


def test_bench_child_mode_prints_json(tiny, monkeypatch, capsys):
    ingest.build_duckdb(tiny.raw, tiny.parquet, tiny.sample)
    monkeypatch.setattr(sys, "argv", ["bench", "duckdb"])
    bench.main()
    assert "seconds" in json.loads(capsys.readouterr().out)


def test_randomization_auc_detects_leak_only_when_present():
    rng = np.random.default_rng(0)
    n = 20000
    t = (rng.random(n) < 0.5).astype(int)
    clean = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    r = checks.randomization_auc(clean, t)
    assert r["ci_low"] < 0.53 and r["ci_low"] <= r["auc"] <= r["ci_high"]
    leaky = clean.assign(a=clean.a + t)
    assert checks.randomization_auc(leaky, t)["auc"] > 0.65
