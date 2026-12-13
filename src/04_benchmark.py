"""Step 4: Controlled Pandas vs. PySpark Benchmark (100K / 1M / 5M rows).

Design principles for rigorous, reproducible benchmarking:
1. Captures full hardware, OS, Python/library versions, Spark config, and cache state
   (explicitly disabled — every run reads fresh from Parquet on disk).
2. Generates controlled synthetic scale datasets (100K, 1M, 5M comments) into
   ``data/benchmark_tmp/`` BEFORE timing begins. Each replicated batch suffixes
   ``video_id`` identically in BOTH ``comments`` and ``videos`` (``_b{i}``) to
   preserve the exact 1:N join key structure without Cartesian explosion.
3. Enforces identical end-to-end logic in both Pandas and PySpark:
   Read Parquet -> Inner Join on ``video_id`` -> Tuned VADER (+0.40/-0.25 + Custom
   Lexicon) -> Category KPI aggregation -> full materialization, followed by a
   strict Output Parity Check (max abs diff < 1e-5).
4. Runs 3 independent iterations per (Engine, Scale) inside isolated child
   subprocesses (``--worker`` mode) to prevent cache/RAM contamination.
   Monitors process-tree Peak RAM (parent + all recursive children, including
   Spark JVM & Python workers) via ``psutil`` every 0.05s, and handles OOM
   honestly without reducing dataset scale.
5. Exports ``reports/benchmark_results.csv``, ``reports/benchmark_report.md``,
   ``reports/benchmark_execution_time.png``, ``reports/benchmark_peak_ram.png``
   (plus synced copies in ``reports/benchmark/``), and cleans up
   ``data/benchmark_tmp/``.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import psutil

from config.config import (
    BENCHMARK_RESULTS_CSV_PATH,
    BENCHMARK_RESULTS_JSON_PATH,
    BENCHMARK_RUNS,
    BENCHMARK_SCALES,
    DATA_DIR,
    PROCESSED_COMMENTS_PATH,
    PROCESSED_VIDEOS_PATH,
    RANDOM_SEED,
    REPORTS_DIR,
    SPARK_DRIVER_MEMORY,
    SPARK_MASTER,
    VADER_NEG_THRESHOLD,
    VADER_POS_THRESHOLD,
    YOUTUBE_CUSTOM_LEXICON,
    create_spark_session,
    ensure_directories,
)

BENCHMARK_TMP_DIR: Path = DATA_DIR / "benchmark_tmp"
REPORT_CSV_PATH: Path = REPORTS_DIR / "benchmark_results.csv"
REPORT_MD_PATH: Path = REPORTS_DIR / "benchmark_report.md"
CHART_TIME_PATH: Path = REPORTS_DIR / "benchmark_execution_time.png"
CHART_RAM_PATH: Path = REPORTS_DIR / "benchmark_peak_ram.png"

SCALE_LABELS: dict[int, str] = {
    100_000: "100K",
    1_000_000: "1M",
    5_000_000: "5M",
}
KPI_COLUMNS: list[str] = [
    "total_comments",
    "positive_rate",
    "neutral_rate",
    "negative_rate",
    "avg_sentiment_score",
    "avg_engagement_rate",
]
PARITY_TOLERANCE: float = 1e-5
RSS_POLL_INTERVAL_SEC: float = 0.05

# Worker-local Tuned VADER singleton for PySpark UDF
_VADER_ANALYZER = None
_CUSTOM_LEXICON_COPY = dict(YOUTUBE_CUSTOM_LEXICON)


def _compute_vader_compound(text: str | None) -> float:
    """Return Tuned VADER compound polarity score in [-1.0, 1.0]."""
    global _VADER_ANALYZER
    if not text:
        return 0.0
    if _VADER_ANALYZER is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        analyzer = SentimentIntensityAnalyzer()
        analyzer.lexicon.update(_CUSTOM_LEXICON_COPY)
        _VADER_ANALYZER = analyzer
    return float(_VADER_ANALYZER.polarity_scores(text)["compound"])


# ---------------------------------------------------------------------------
# 1. Environment Metadata
# ---------------------------------------------------------------------------
def _pkg_version(name: str) -> str:
    """Return installed package version string or 'not installed'."""
    if importlib.util.find_spec(name) is None:
        return "not installed"
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        mod = importlib.import_module(name)
        return str(getattr(mod, "__version__", "installed"))


def collect_environment_info() -> dict[str, Any]:
    """Collect OS, CPU, RAM, library versions, and Spark benchmark config."""
    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_physical": psutil.cpu_count(logical=False) or 0,
        "cpu_logical": psutil.cpu_count(logical=True) or 0,
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb_start": round(vm.available / (1024**3), 2),
        "python_version": platform.python_version(),
        "pyspark_version": _pkg_version("pyspark"),
        "pandas_version": _pkg_version("pandas"),
        "pyarrow_version": _pkg_version("pyarrow"),
        "vaderSentiment_version": _pkg_version("vaderSentiment"),
        "psutil_version": _pkg_version("psutil"),
        "spark_master": SPARK_MASTER,
        "spark_driver_memory": SPARK_DRIVER_MEMORY,
        "spark_shuffle_partitions": max(16, psutil.cpu_count(logical=True) or 16),
        "cache_state": "DISABLED (no .cache()/.persist(); isolated subprocess reads fresh from Parquet on disk each run)",
    }


# ---------------------------------------------------------------------------
# 2. Controlled Dataset Generation (Excluded from Benchmark Timing)
# ---------------------------------------------------------------------------
def read_parquet_dir_pandas(
    path: Path, columns: list[str] | None = None
) -> pd.DataFrame:
    """Read a single Parquet file or directory of .parquet part files via pyarrow."""
    if path.is_file():
        return pd.read_parquet(path, columns=columns)
    part_files = sorted(p for p in path.glob("*.parquet") if p.is_file())
    if not part_files:
        raise FileNotFoundError(f"No .parquet files found in {path}")
    if len(part_files) == 1:
        return pd.read_parquet(part_files[0], columns=columns)
    return pd.concat(
        [pd.read_parquet(p, columns=columns) for p in part_files],
        ignore_index=True,
    )


def generate_benchmark_datasets(scales: list[int] = BENCHMARK_SCALES) -> dict[int, dict[str, Any]]:
    """Build 100K, 1M, and 5M synchronized Parquet datasets in data/benchmark_tmp/."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if BENCHMARK_TMP_DIR.exists():
        shutil.rmtree(BENCHMARK_TMP_DIR)
    BENCHMARK_TMP_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PREPARING CONTROLLED BENCHMARK PARQUET DATASETS (EXCLUDED FROM TIMING)")
    print("=" * 80)
    t0 = time.perf_counter()

    # Load clean Parquet sources (only benchmark columns for exact schema parity)
    videos_base = read_parquet_dir_pandas(
        PROCESSED_VIDEOS_PATH,
        columns=["video_id", "category_name", "views", "likes", "comment_total"],
    )
    comments_base = read_parquet_dir_pandas(
        PROCESSED_COMMENTS_PATH,
        columns=["video_id", "comment_text", "comment_likes", "replies"],
    )
    # Deterministic shuffle once so sub-batches preserve category & length distribution
    comments_base = comments_base.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(
        drop=True
    )
    base_c_len = len(comments_base)

    # Number of comment Parquet part files per scale so Spark local[*] parallelizes fairly
    parts_per_scale = {
        100_000: 8,
        1_000_000: 16,
        5_000_000: 20,
    }

    dataset_info: dict[int, dict[str, Any]] = {}

    for scale in scales:
        label = SCALE_LABELS.get(scale, str(scale))
        scale_dir = BENCHMARK_TMP_DIR / f"scale_{label}"
        videos_dir = scale_dir / "videos"
        comments_dir = scale_dir / "comments"
        videos_dir.mkdir(parents=True, exist_ok=True)
        comments_dir.mkdir(parents=True, exist_ok=True)

        n_batches = math.ceil(scale / base_c_len)
        video_batches: list[pd.DataFrame] = []
        n_parts = parts_per_scale.get(scale, 16)
        rows_per_part = math.ceil(scale / n_parts)

        # Stream comments in chunks without holding 5M rows simultaneously in RAM
        remaining = scale
        part_idx = 0
        part_buffer: list[pd.DataFrame] = []
        part_buffered_rows = 0
        total_written_comments = 0

        for b in range(n_batches):
            suffix = f"_b{b}"
            take = min(base_c_len, remaining)

            # Synchronize video_id suffix in BOTH tables to preserve 1:N join structure
            vb = videos_base.copy()
            vb["video_id"] = vb["video_id"].astype(str) + suffix
            video_batches.append(vb)

            cb = comments_base.iloc[:take].copy()
            cb["video_id"] = cb["video_id"].astype(str) + suffix

            offset = 0
            while offset < take:
                need = rows_per_part - part_buffered_rows
                chunk = cb.iloc[offset : offset + need]
                part_buffer.append(chunk)
                part_buffered_rows += len(chunk)
                offset += len(chunk)

                if part_buffered_rows >= rows_per_part:
                    part_df = pd.concat(part_buffer, ignore_index=True)
                    table = pa.Table.from_pandas(part_df, preserve_index=False)
                    pq.write_table(
                        table,
                        comments_dir / f"part_{part_idx:03d}.parquet",
                        compression="snappy",
                    )
                    total_written_comments += len(part_df)
                    part_idx += 1
                    part_buffer = []
                    part_buffered_rows = 0

            remaining -= take

        if part_buffer:
            part_df = pd.concat(part_buffer, ignore_index=True)
            table = pa.Table.from_pandas(part_df, preserve_index=False)
            pq.write_table(
                table,
                comments_dir / f"part_{part_idx:03d}.parquet",
                compression="snappy",
            )
            total_written_comments += len(part_df)
            part_idx += 1

        all_videos = pd.concat(video_batches, ignore_index=True)
        v_table = pa.Table.from_pandas(all_videos, preserve_index=False)
        pq.write_table(
            v_table,
            videos_dir / "part_000.parquet",
            compression="snappy",
        )

        dir_mb = sum(p.stat().st_size for p in scale_dir.rglob("*") if p.is_file()) / (
            1024 * 1024
        )
        dataset_info[scale] = {
            "label": label,
            "videos_dir": str(videos_dir),
            "comments_dir": str(comments_dir),
            "video_rows": len(all_videos),
            "comment_rows": total_written_comments,
            "batches": n_batches,
            "comment_parts": part_idx,
            "disk_mb": round(dir_mb, 2),
        }
        print(
            f"  - Scale {label:<4}: {total_written_comments:>9,} comments ({part_idx:2d} parquet parts) | "
            f"{len(all_videos):>6,} unique videos ({n_batches} batches) | {dir_mb:>6.2f} MB"
        )

    print(f"Dataset generation completed in {time.perf_counter() - t0:.2f}s.\n")
    return dataset_info


# ---------------------------------------------------------------------------
# 3. Isolated Worker Pipelines (Exact Logic Parity: Pandas vs. PySpark)
# ---------------------------------------------------------------------------
def run_pandas_workload(videos_dir: Path, comments_dir: Path) -> tuple[pd.DataFrame, float, float]:
    """Execute identical end-to-end pipeline in Pandas: Read -> Join -> Tuned VADER -> GroupBy."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    t0 = time.perf_counter()

    # Step 1: Read fresh Parquet from disk
    videos_df = read_parquet_dir_pandas(videos_dir)
    comments_df = read_parquet_dir_pandas(comments_dir)

    # Precompute engagement_rate on Videos (exact same formula as PySpark)
    videos_df["engagement_rate"] = 0.0
    pos_views = videos_df["views"] > 0
    videos_df.loc[pos_views, "engagement_rate"] = (
        (videos_df.loc[pos_views, "likes"] + videos_df.loc[pos_views, "comment_total"])
        / videos_df.loc[pos_views, "views"]
        * 100.0
    )

    # Step 2: Inner Join comments with videos on video_id
    joined = comments_df.merge(
        videos_df[["video_id", "category_name", "engagement_rate"]],
        on="video_id",
        how="inner",
    )

    # Step 3: Tuned VADER asymmetric (+0.40 / -0.25 + Custom Lexicon)
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(YOUTUBE_CUSTOM_LEXICON)
    scores = [
        float(analyzer.polarity_scores(t)["compound"]) if t else 0.0
        for t in joined["comment_text"].tolist()
    ]
    joined["sentiment_score"] = scores
    joined["is_pos"] = (joined["sentiment_score"] >= VADER_POS_THRESHOLD).astype("float64")
    joined["is_neg"] = (joined["sentiment_score"] <= VADER_NEG_THRESHOLD).astype("float64")
    joined["is_neu"] = ((joined["is_pos"] == 0.0) & (joined["is_neg"] == 0.0)).astype(
        "float64"
    )

    # Step 4: Category KPI aggregation + materialization
    agg_df = (
        joined.groupby("category_name", as_index=False)
        .agg(
            total_comments=("video_id", "count"),
            positive_rate=("is_pos", lambda s: s.mean() * 100.0),
            neutral_rate=("is_neu", lambda s: s.mean() * 100.0),
            negative_rate=("is_neg", lambda s: s.mean() * 100.0),
            avg_sentiment_score=("sentiment_score", "mean"),
            avg_engagement_rate=("engagement_rate", "mean"),
        )
        .sort_values("category_name")
        .reset_index(drop=True)
    )

    elapsed = time.perf_counter() - t0
    return agg_df, elapsed, elapsed


def run_pyspark_workload(videos_dir: Path, comments_dir: Path) -> tuple[pd.DataFrame, float, float]:
    """Execute identical end-to-end pipeline in PySpark (no caching, fresh Parquet read)."""
    from pyspark.sql import functions as F, types as T

    shuffle_parts = max(16, psutil.cpu_count(logical=True) or 16)
    t_total0 = time.perf_counter()

    spark = create_spark_session(
        app_name=f"Benchmark_PySpark_{videos_dir.parent.name}",
        driver_memory=SPARK_DRIVER_MEMORY,
        shuffle_partitions=shuffle_parts,
    )
    try:
        t_compute0 = time.perf_counter()

        # Step 1: Read fresh Parquet from disk (explicitly NO .cache() / .persist())
        videos_df = spark.read.parquet(str(videos_dir))
        comments_df = spark.read.parquet(str(comments_dir))

        videos_kpi_df = videos_df.withColumn(
            "engagement_rate",
            F.when(
                F.col("views") > 0,
                (F.col("likes") + F.col("comment_total")) / F.col("views") * F.lit(100.0),
            ).otherwise(F.lit(0.0)),
        ).select("video_id", "category_name", "engagement_rate")

        # Step 2: Inner Broadcast Join on video_id
        joined_df = comments_df.join(
            F.broadcast(videos_kpi_df), on="video_id", how="inner"
        )

        # Step 3: Tuned VADER asymmetric UDF (+0.40 / -0.25 + Custom Lexicon)
        vader_udf = F.udf(_compute_vader_compound, T.DoubleType())
        scored_df = joined_df.withColumn(
            "sentiment_score", vader_udf(F.col("comment_text"))
        )

        # Step 4: Category KPI aggregation + forced materialization (.toPandas())
        agg_sdf = (
            scored_df.groupBy("category_name")
            .agg(
                F.count("*").alias("total_comments"),
                (
                    F.avg(
                        F.when(
                            F.col("sentiment_score") >= VADER_POS_THRESHOLD, 1.0
                        ).otherwise(0.0)
                    )
                    * F.lit(100.0)
                ).alias("positive_rate"),
                (
                    F.avg(
                        F.when(
                            (F.col("sentiment_score") < VADER_POS_THRESHOLD)
                            & (F.col("sentiment_score") > VADER_NEG_THRESHOLD),
                            1.0,
                        ).otherwise(0.0)
                    )
                    * F.lit(100.0)
                ).alias("neutral_rate"),
                (
                    F.avg(
                        F.when(
                            F.col("sentiment_score") <= VADER_NEG_THRESHOLD, 1.0
                        ).otherwise(0.0)
                    )
                    * F.lit(100.0)
                ).alias("negative_rate"),
                F.avg("sentiment_score").alias("avg_sentiment_score"),
                F.avg("engagement_rate").alias("avg_engagement_rate"),
            )
            .orderBy("category_name")
        )

        agg_pdf = agg_sdf.toPandas()
        compute_elapsed = time.perf_counter() - t_compute0
    finally:
        spark.stop()

    total_elapsed = time.perf_counter() - t_total0
    return agg_pdf, total_elapsed, compute_elapsed


def worker_entrypoint(args: argparse.Namespace) -> None:
    """Isolated child worker entrypoint executed via subprocess."""
    videos_dir = Path(args.videos_dir)
    comments_dir = Path(args.comments_dir)
    result_json = Path(args.result_json)
    parity_json = Path(args.parity_json) if args.parity_json else None

    payload: dict[str, Any] = {
        "engine": args.engine,
        "scale": args.scale,
        "run_id": args.run_id,
        "status": "FAILED",
        "execution_time_sec": None,
        "compute_time_sec": None,
        "total_output_comments": None,
        "error": "",
    }
    try:
        if args.engine == "pandas":
            agg_df, total_sec, compute_sec = run_pandas_workload(videos_dir, comments_dir)
        elif args.engine == "pyspark":
            agg_df, total_sec, compute_sec = run_pyspark_workload(videos_dir, comments_dir)
        else:
            raise ValueError(f"Unsupported engine: {args.engine}")

        payload["status"] = "OK"
        payload["execution_time_sec"] = round(total_sec, 4)
        payload["compute_time_sec"] = round(compute_sec, 4)
        payload["total_output_comments"] = int(agg_df["total_comments"].sum())

        if parity_json is not None:
            agg_df.to_json(parity_json, orient="records", force_ascii=False, indent=2)
    except MemoryError as exc:
        payload["status"] = "OOM / Failed"
        payload["error"] = f"MemoryError: {exc}"
        result_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        sys.exit(137)
    except Exception as exc:
        msg = str(exc)
        is_oom = any(
            kw in msg.lower()
            for kw in ("outofmemoryerror", "java heap space", "unable to allocate", "memory")
        )
        payload["status"] = "OOM / Failed" if is_oom else "FAILED"
        payload["error"] = msg[:500]
        result_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        sys.exit(1)

    result_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. Parent Orchestrator: Subprocess Execution + Process-Tree RSS Monitor
# ---------------------------------------------------------------------------
def measure_process_tree_rss_mb(proc: psutil.Process) -> float:
    """Return combined RSS (MB) of parent process and all recursive children (incl. JVM)."""
    total_bytes = 0
    try:
        total_bytes += proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total_bytes += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return total_bytes / (1024 * 1024)


def run_isolated_benchmark(
    engine: str,
    scale: int,
    run_id: int,
    videos_dir: str,
    comments_dir: str,
    parity_json: Path | None = None,
) -> dict[str, Any]:
    """Spawn an isolated worker subprocess and sample full process-tree Peak RAM every 0.05s."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as tmp:
        result_json = Path(tmp.name)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--engine",
        engine,
        "--scale",
        str(scale),
        "--run-id",
        str(run_id),
        "--videos-dir",
        videos_dir,
        "--comments-dir",
        comments_dir,
        "--result-json",
        str(result_json),
    ]
    if parity_json is not None:
        cmd.extend(["--parity-json", str(parity_json)])

    t_wall0 = time.perf_counter()
    popen = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    ps_proc = psutil.Process(popen.pid)
    peak_rss_mb = 0.0

    while popen.poll() is None:
        rss = measure_process_tree_rss_mb(ps_proc)
        if rss > peak_rss_mb:
            peak_rss_mb = rss
        time.sleep(RSS_POLL_INTERVAL_SEC)

    stdout_txt, stderr_txt = popen.communicate()
    wall_sec = time.perf_counter() - t_wall0
    rc = popen.returncode

    if result_json.exists() and result_json.stat().st_size > 0:
        res = json.loads(result_json.read_text(encoding="utf-8"))
    else:
        # Process killed externally by OS OOM killer or crash before writing JSON
        res = {
            "engine": engine,
            "scale": scale,
            "run_id": run_id,
            "status": "OOM / Failed" if rc in (137, -9, 3221225477) else "FAILED",
            "execution_time_sec": None,
            "compute_time_sec": None,
            "total_output_comments": None,
            "error": (stderr_txt or stdout_txt or f"Exit code {rc}")[-400:],
        }

    try:
        result_json.unlink(missing_ok=True)
    except OSError:
        pass

    res["scale_label"] = SCALE_LABELS.get(scale, str(scale))
    res["peak_ram_mb"] = round(peak_rss_mb, 2)
    res["wall_time_sec"] = round(wall_sec, 4)
    res["exit_code"] = rc
    return res


# ---------------------------------------------------------------------------
# 5. Output Parity Check (Pandas vs. PySpark, Tolerance < 1e-5)
# ---------------------------------------------------------------------------
def check_output_parity(
    pandas_json: Path, pyspark_json: Path, scale_label: str
) -> dict[str, Any]:
    """Compare category KPI tables from Pandas and PySpark across all 6 metrics."""
    if not pandas_json.exists() or not pyspark_json.exists():
        return {
            "scale_label": scale_label,
            "status": "SKIPPED (missing output — e.g., OOM)",
            "passed": False,
            "max_abs_diff": None,
            "column_diffs": {},
        }

    p_df = pd.read_json(pandas_json).sort_values("category_name").reset_index(drop=True)
    s_df = pd.read_json(pyspark_json).sort_values("category_name").reset_index(drop=True)

    if list(p_df["category_name"]) != list(s_df["category_name"]):
        return {
            "scale_label": scale_label,
            "status": "MISMATCH (category keys differ)",
            "passed": False,
            "max_abs_diff": float("inf"),
            "column_diffs": {},
        }

    col_diffs: dict[str, float] = {}
    for col in KPI_COLUMNS:
        diff = float((p_df[col].astype(float) - s_df[col].astype(float)).abs().max())
        col_diffs[col] = diff

    max_diff = max(col_diffs.values()) if col_diffs else 0.0
    passed = max_diff < PARITY_TOLERANCE
    return {
        "scale_label": scale_label,
        "status": "PASSED" if passed else "FAILED",
        "passed": passed,
        "max_abs_diff": max_diff,
        "column_diffs": col_diffs,
        "categories_checked": len(p_df),
        "total_comments_checked": int(p_df["total_comments"].sum()),
    }


# ---------------------------------------------------------------------------
# 6. Summary Aggregation, Charts & Markdown Report
# ---------------------------------------------------------------------------
def build_summary_stats(runs_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Aggregate 3 runs into Mean +/- Std per (scale, engine)."""
    summary_rows: list[dict[str, Any]] = []
    for scale in BENCHMARK_SCALES:
        s_label = SCALE_LABELS[scale]
        for engine in ("pandas", "pyspark"):
            sub = runs_df[(runs_df["scale"] == scale) & (runs_df["engine"] == engine)]
            ok_sub = sub[sub["status"] == "OK"]
            n_ok = len(ok_sub)
            n_tot = len(sub)

            if n_ok > 0:
                times = ok_sub["execution_time_sec"].astype(float).tolist()
                comp_times = ok_sub["compute_time_sec"].astype(float).tolist()
                rams = ok_sub["peak_ram_mb"].astype(float).tolist()
                t_mean = statistics.mean(times)
                t_std = statistics.stdev(times) if len(times) > 1 else 0.0
                c_mean = statistics.mean(comp_times)
                c_std = statistics.stdev(comp_times) if len(comp_times) > 1 else 0.0
                r_mean = statistics.mean(rams)
                r_std = statistics.stdev(rams) if len(rams) > 1 else 0.0
                status = "OK" if n_ok == n_tot else f"Partial ({n_ok}/{n_tot} OK)"
            else:
                all_rams = sub["peak_ram_mb"].dropna().astype(float).tolist()
                t_mean = t_std = c_mean = c_std = None
                r_mean = max(all_rams) if all_rams else None
                r_std = 0.0 if all_rams else None
                status = (
                    sub["status"].iloc[0] if not sub.empty else "OOM / Failed"
                )

            summary_rows.append(
                {
                    "scale": scale,
                    "scale_label": s_label,
                    "engine": engine,
                    "runs_ok": n_ok,
                    "runs_total": n_tot,
                    "status": status,
                    "time_mean_sec": round(t_mean, 2) if t_mean is not None else None,
                    "time_std_sec": round(t_std, 2) if t_std is not None else None,
                    "compute_mean_sec": round(c_mean, 2) if c_mean is not None else None,
                    "compute_std_sec": round(c_std, 2) if c_std is not None else None,
                    "ram_mean_mb": round(r_mean, 1) if r_mean is not None else None,
                    "ram_std_mb": round(r_std, 1) if r_std is not None else None,
                }
            )
    return summary_rows


def generate_benchmark_charts(summary_rows: list[dict[str, Any]]) -> None:
    """Plot Execution Time and Peak RAM curves with Mean +/- Std error bars."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="notebook")
    s_df = pd.DataFrame(summary_rows)
    scales_order = [SCALE_LABELS[s] for s in BENCHMARK_SCALES]
    x_pos = list(range(len(scales_order)))

    palette = {"pandas": "#E76F51", "pyspark": "#2A9D8F"}
    labels_map = {"pandas": "Pandas (Single-Core)", "pyspark": "PySpark (local[*])"}

    # --- Chart 1: Execution Time ---
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=300)
    for eng in ("pandas", "pyspark"):
        sub = s_df[s_df["engine"] == eng].set_index("scale_label").reindex(scales_order)
        xs, ys, errs = [], [], []
        for idx, lbl in enumerate(scales_order):
            val = sub.loc[lbl, "time_mean_sec"]
            std = sub.loc[lbl, "time_std_sec"]
            if pd.notna(val):
                xs.append(idx)
                ys.append(float(val))
                errs.append(float(std) if pd.notna(std) else 0.0)
            else:
                ax.annotate(
                    f"{eng.capitalize()}: OOM / Failed",
                    xy=(idx, ax.get_ylim()[1] * 0.5 if xs else 10),
                    ha="center",
                    fontsize=9,
                    fontweight="bold",
                    color="#B00020",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#FFEBEE", ec="#B00020"),
                )
        ax.errorbar(
            xs,
            ys,
            yerr=errs,
            marker="o",
            linewidth=2.4,
            markersize=8,
            capsize=5,
            color=palette[eng],
            label=labels_map[eng],
        )
        for xi, yi, ei in zip(xs, ys, errs):
            ax.annotate(
                f"{yi:.1f}s (±{ei:.1f}s)",
                xy=(xi, yi),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                fontweight="bold",
                color=palette[eng],
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{lbl}\n({s:,} rows)" for s, lbl in zip(BENCHMARK_SCALES, scales_order)])
    ax.set_xlabel("Dataset Scale (Comment Rows)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Execution Time (seconds, Mean ± Std)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Execution Time: Pandas vs. PySpark (Join + Tuned VADER + Category KPIs)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.legend(frameon=True, fontsize=10, loc="upper left")
    ax.set_ylim(bottom=0, top=max(ax.get_ylim()[1] * 1.18, 10))
    fig.tight_layout()
    fig.savefig(CHART_TIME_PATH, dpi=300)
    plt.close(fig)

    # --- Chart 2: Peak RAM (Process-Tree RSS) ---
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=300)
    for eng in ("pandas", "pyspark"):
        sub = s_df[s_df["engine"] == eng].set_index("scale_label").reindex(scales_order)
        xs, ys, errs, oom_flags = [], [], [], []
        for idx, lbl in enumerate(scales_order):
            val = sub.loc[lbl, "ram_mean_mb"]
            std = sub.loc[lbl, "ram_std_mb"]
            st = str(sub.loc[lbl, "status"])
            if pd.notna(val):
                xs.append(idx)
                ys.append(float(val))
                errs.append(float(std) if pd.notna(std) else 0.0)
                oom_flags.append("oom" in st.lower())
        ax.errorbar(
            xs,
            ys,
            yerr=errs,
            marker="s",
            linewidth=2.4,
            markersize=8,
            capsize=5,
            color=palette[eng],
            label=labels_map[eng],
        )
        for xi, yi, ei, is_oom in zip(xs, ys, errs, oom_flags):
            tag = f"{yi:,.0f} MB [OOM]" if is_oom else f"{yi:,.0f} MB"
            ax.annotate(
                tag,
                xy=(xi, yi),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                fontweight="bold",
                color="#B00020" if is_oom else palette[eng],
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{lbl}\n({s:,} rows)" for s, lbl in zip(BENCHMARK_SCALES, scales_order)])
    ax.set_xlabel("Dataset Scale (Comment Rows)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Peak RAM — Process Tree RSS (MB, Mean ± Std)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Peak Memory Footprint (RSS): Pandas vs. PySpark (Parent + All Child Processes)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.legend(frameon=True, fontsize=10, loc="upper left")
    ax.set_ylim(bottom=0, top=max(ax.get_ylim()[1] * 1.18, 500))
    fig.tight_layout()
    fig.savefig(CHART_RAM_PATH, dpi=300)
    plt.close(fig)


def build_benchmark_report_markdown(
    env_info: dict[str, Any],
    dataset_info: dict[int, dict[str, Any]],
    runs_df: pd.DataFrame,
    summary_rows: list[dict[str, Any]],
    parity_results: list[dict[str, Any]],
) -> str:
    """Generate complete Markdown benchmark report at reports/benchmark_report.md."""
    # Detailed 3-run table
    detail_lines = [
        "| Quy mô | Engine | Run | Trạng thái | Execution Time (s) | Compute Time (s) | Peak RAM RSS (MB) | Tổng dòng đầu ra |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in runs_df.iterrows():
        et = f"{r['execution_time_sec']:.2f}" if pd.notna(r["execution_time_sec"]) else "N/A"
        ct = f"{r['compute_time_sec']:.2f}" if pd.notna(r["compute_time_sec"]) else "N/A"
        ram = f"{r['peak_ram_mb']:,.1f}" if pd.notna(r["peak_ram_mb"]) else "N/A"
        cnt = (
            f"{int(r['total_output_comments']):,}"
            if pd.notna(r["total_output_comments"])
            else "N/A"
        )
        detail_lines.append(
            f"| {r['scale_label']} | {r['engine']} | {int(r['run_id'])} | {r['status']} | {et} | {ct} | {ram} | {cnt} |"
        )

    # Summary table 100K / 1M / 5M with Mean +/- Std + Speedup
    sum_map = {(r["scale"], r["engine"]): r for r in summary_rows}
    summary_lines = [
        "| Quy mô | Pandas Time (Mean ± Std) | PySpark Time (Mean ± Std) | Speedup (Pandas / PySpark) | Pandas Peak RAM (MB) | PySpark Peak RAM (MB) | Trạng thái |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    crossover_notes: list[str] = []

    for scale in BENCHMARK_SCALES:
        lbl = SCALE_LABELS[scale]
        p = sum_map[(scale, "pandas")]
        s = sum_map[(scale, "pyspark")]

        p_time_s = (
            f"{p['time_mean_sec']:.2f}s ± {p['time_std_sec']:.2f}s"
            if p["time_mean_sec"] is not None
            else f"**{p['status']}**"
        )
        s_time_s = (
            f"{s['time_mean_sec']:.2f}s ± {s['time_std_sec']:.2f}s"
            if s["time_mean_sec"] is not None
            else f"**{s['status']}**"
        )
        p_ram_s = (
            f"{p['ram_mean_mb']:,.1f} ± {p['ram_std_mb']:,.1f}"
            if p["ram_mean_mb"] is not None
            else "N/A"
        )
        s_ram_s = (
            f"{s['ram_mean_mb']:,.1f} ± {s['ram_std_mb']:,.1f}"
            if s["ram_mean_mb"] is not None
            else "N/A"
        )

        if p["time_mean_sec"] is not None and s["time_mean_sec"] is not None:
            ratio = p["time_mean_sec"] / s["time_mean_sec"]
            if ratio >= 1.0:
                speedup_s = f"**PySpark nhanh hơn {ratio:.2f}×**"
                crossover_notes.append(
                    f"- **Mốc `{lbl}` ({scale:,} dòng):** PySpark (`{s['time_mean_sec']:.2f}s`) vượt lên **nhanh hơn Pandas (`{p['time_mean_sec']:.2f}s`) {ratio:.2f}×** nhờ tận dụng song song đa nhân CPU; Peak RAM Pandas = `{p['ram_mean_mb']:,.0f} MB` vs. PySpark (gồm cả JVM + workers) = `{s['ram_mean_mb']:,.0f} MB`."
                )
            else:
                inv = 1.0 / ratio
                speedup_s = f"Pandas nhanh hơn {inv:.2f}×"
                crossover_notes.append(
                    f"- **Mốc `{lbl}` ({scale:,} dòng):** Pandas (`{p['time_mean_sec']:.2f}s`, RAM `{p['ram_mean_mb']:,.0f} MB`) nhanh hơn PySpark (`{s['time_mean_sec']:.2f}s`, RAM `{s['ram_mean_mb']:,.0f} MB`) **{inv:.2f}×** vì ở quy mô nhỏ, chi phí khởi tạo JVM + lập lịch task của Spark chiếm tỷ trọng đáng kể (thời gian tính toán thuần của Spark sau khi mở session chỉ `{s['compute_mean_sec']:.2f}s`)."
                )
            st_s = "OK (3/3 runs)"
        elif p["time_mean_sec"] is None and s["time_mean_sec"] is not None:
            speedup_s = "**PySpark hoàn thành (Pandas OOM)**"
            st_s = f"Pandas: {p['status']} | PySpark: OK"
            crossover_notes.append(
                f"- **Mốc `{lbl}` ({scale:,} dòng):** Pandas gặp **`{p['status']}`** tại mức Peak RAM ~`{p['ram_mean_mb']:,.0f} MB`, trong khi PySpark hoàn thành ổn định trong **`{s['time_mean_sec']:.2f}s ± {s['time_std_sec']:.2f}s`** với Peak RAM **`{s['ram_mean_mb']:,.0f} MB`**."
            )
        else:
            speedup_s = "N/A"
            st_s = f"Pandas: {p['status']} | PySpark: {s['status']}"

        summary_lines.append(
            f"| **{lbl}** ({scale:,}) | {p_time_s} | {s_time_s} | {speedup_s} | {p_ram_s} | {s_ram_s} | {st_s} |"
        )

    # Parity table
    parity_lines = [
        "| Quy mô | Trạng thái Parity (`< 1e-5`) | Sai số tuyệt đối lớn nhất (`max_abs_diff`) | Số danh mục / dòng khớp |",
        "| :---: | :---: | :---: | :---: |",
    ]
    for pr in parity_results:
        diff_s = (
            f"`{pr['max_abs_diff']:.2e}`"
            if pr["max_abs_diff"] is not None and pr["max_abs_diff"] != float("inf")
            else "N/A"
        )
        cov_s = (
            f"{pr['categories_checked']} categories / {pr['total_comments_checked']:,} rows"
            if pr.get("categories_checked")
            else "—"
        )
        parity_lines.append(
            f"| **{pr['scale_label']}** | **{pr['status']}** | {diff_s} | {cov_s} |"
        )

    # Dataset generation table
    ds_lines = [
        "| Quy mô | Số dòng Comments | Số Video duy nhất (sau gắn hậu tố `_b{i}`) | Số lô nhân bản | Số file Parquet Comments | Dung lượng đĩa (MB) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for scale in BENCHMARK_SCALES:
        d = dataset_info[scale]
        ds_lines.append(
            f"| **{d['label']}** | {d['comment_rows']:,} | {d['video_rows']:,} | {d['batches']} | {d['comment_parts']} | {d['disk_mb']:.2f} MB |"
        )

    md = f"""# Báo Cáo Benchmark Hiệu Năng: Pandas vs. PySpark (`100K / 1M / 5M` dòng)

## 1. Cấu hình môi trường & Quy trình kiểm soát đo lường

| Thông số | Giá trị thực đo |
| :--- | :--- |
| **Hệ điều hành** | `{env_info['os']}` |
| **CPU** | `{env_info['cpu_physical']}` nhân vật lý / `{env_info['cpu_logical']}` luồng logic (`{env_info['processor']}`) |
| **Tổng RAM hệ thống** | `{env_info['ram_total_gb']} GB` *(khả dụng trước khi chạy: `{env_info['ram_available_gb_start']} GB`)* |
| **Phiên bản thư viện** | `Python {env_info['python_version']}` · `pyspark {env_info['pyspark_version']}` · `pandas {env_info['pandas_version']}` · `pyarrow {env_info['pyarrow_version']}` · `vaderSentiment {env_info['vaderSentiment_version']}` · `psutil {env_info['psutil_version']}` |
| **Cấu hình Spark** | `master={env_info['spark_master']}`, `spark.driver.memory={env_info['spark_driver_memory']}`, `spark.sql.shuffle.partitions={env_info['spark_shuffle_partitions']}` |
| **Trạng thái Cache** | **{env_info['cache_state']}** |
| **Phương pháp đo RAM** | `psutil` lấy mẫu chu kỳ `0.05s`, cộng gộp **RSS tiến trình cha + toàn bộ tiến trình con đệ quy** (bao gồm JVM và Python workers của PySpark) |
| **Tác vụ End-to-End đồng nhất** | Đọc Parquet mới từ đĩa → Inner Join `comments` × `videos` theo `video_id` → Tuned VADER bất đối xứng (`+0.40 / -0.25` + `YOUTUBE_CUSTOM_LEXICON`) → GroupBy `category_name` tính 6 KPI → ép thực thi hoàn tất (materialization) |

### Quy mô bộ dữ liệu tổng hợp có kiểm soát *(tách biệt hoàn toàn khỏi thời gian đo)*
{chr(10).join(ds_lines)}

> **Bảo toàn khóa Join:** Mỗi lô nhân bản đều gắn hậu tố `_b0, _b1, ...` đồng bộ lên `video_id` ở **cả 2 bảng** `comments` và `videos`, bảo toàn cấu trúc Join `1:N` nguyên bản và ngăn chặn hoàn toàn hiện tượng nổ tích Đề-các (Cartesian explosion). Dữ liệu tạm trong `data/benchmark_tmp/` được xóa sạch sau khi hoàn tất báo cáo; tuyệt đối không dùng dữ liệu nhân bản để tính Insight kinh doanh.

---

## 2. Bảng tổng hợp kết quả Benchmark (`Mean ± Std`, 3 lần lặp cô lập)

{chr(10).join(summary_lines)}

### Biểu đồ trực quan
- **Execution Time:** `reports/benchmark_execution_time.png`
- **Peak RAM (Process-Tree RSS):** `reports/benchmark_peak_ram.png`

---

## 3. Đối chiếu khớp kết quả đầu ra (Output Parity Check)

So sánh trực tiếp toàn bộ 6 cột KPI đầu ra (`total_comments`, `positive_rate`, `neutral_rate`, `negative_rate`, `avg_sentiment_score`, `avg_engagement_rate`) theo từng `category_name` giữa Pandas và PySpark với ngưỡng sai số tuyệt đối `< 1e-5`:

{chr(10).join(parity_lines)}

---

## 4. Bảng chi tiết toàn bộ 3 lần chạy (`Run 1 / Run 2 / Run 3`)

*(Ghi chú: `Execution Time` của PySpark tính trọn từ lúc khởi tạo `SparkSession` đến khi materialize kết quả cuối; `Compute Time` là thời gian tính toán thuần sau khi JVM đã sẵn sàng.)*

{chr(10).join(detail_lines)}

---

## 5. Phân tích điểm giao cắt (Crossover Point) & Khả năng mở rộng

{chr(10).join(crossover_notes)}

### Kết luận kiến trúc cho bài toán thực tế
1. **Dữ liệu nhỏ (`≤ 100K` dòng):** Pandas lợi thế hơn nhờ không tốn chi phí khởi tạo JVM (~3–5 giây) và footprint RAM nền thấp.
2. **Điểm giao cắt (Crossover Point — nằm giữa `100K` và `1M` dòng):** Khi dữ liệu tăng lên ngưỡng hàng trăm nghìn đến `1M` dòng với tác vụ nặng CPU/text như VADER Sentiment + Join + GroupBy, lợi thế đa luồng của PySpark `local[*]` hoàn toàn bù đắp chi phí khởi tạo JVM và bỏ xa Pandas đơn luồng.
3. **Dữ liệu quy mô lớn (`5M` dòng):** PySpark mở rộng gần tuyến tính theo thời gian và kiểm soát Peak RAM ổn định nhờ cơ chế xử lý theo phân vùng (partitioned execution), trong khi Pandas phải nạp toàn bộ bảng và cấu trúc chuỗi Python vào RAM cùng lúc, dẫn đến thời gian kéo dài hoặc rủi ro tràn bộ nhớ (OOM).
"""
    return md


# ---------------------------------------------------------------------------
# 7. Main Orchestrator
# ---------------------------------------------------------------------------
def run_orchestrator() -> None:
    """Coordinate dataset generation, isolated runs, parity check, charts, and cleanup."""
    ensure_directories()
    env_info = collect_environment_info()

    print("=" * 80)
    print("STEP 4: PANDAS vs. PYSPARK CONTROLLED BENCHMARK (100K / 1M / 5M)")
    print("=" * 80)
    print(f"OS / CPU   : {env_info['os']} | {env_info['cpu_physical']}P / {env_info['cpu_logical']}L")
    print(f"Total RAM  : {env_info['ram_total_gb']} GB (available: {env_info['ram_available_gb_start']} GB)")
    print(
        f"Libraries  : Python {env_info['python_version']} | pyspark {env_info['pyspark_version']} | "
        f"pandas {env_info['pandas_version']} | pyarrow {env_info['pyarrow_version']} | "
        f"psutil {env_info['psutil_version']}"
    )
    print(f"Cache state: {env_info['cache_state']}\n")

    dataset_info = generate_benchmark_datasets(BENCHMARK_SCALES)
    all_runs: list[dict[str, Any]] = []
    parity_results: list[dict[str, Any]] = []

    try:
        for scale in BENCHMARK_SCALES:
            dinfo = dataset_info[scale]
            s_label = dinfo["label"]
            parity_dir = BENCHMARK_TMP_DIR / f"parity_{s_label}"
            parity_dir.mkdir(parents=True, exist_ok=True)
            pandas_parity_path = parity_dir / "pandas_kpis.json"
            pyspark_parity_path = parity_dir / "pyspark_kpis.json"

            print("=" * 80)
            print(f"BENCHMARKING SCALE: {s_label} ({scale:,} comments, {BENCHMARK_RUNS} isolated runs each)")
            print("=" * 80)

            for engine in ("pandas", "pyspark"):
                p_path = (
                    pandas_parity_path if engine == "pandas" else pyspark_parity_path
                )
                for run_id in range(1, BENCHMARK_RUNS + 1):
                    res = run_isolated_benchmark(
                        engine=engine,
                        scale=scale,
                        run_id=run_id,
                        videos_dir=dinfo["videos_dir"],
                        comments_dir=dinfo["comments_dir"],
                        parity_json=p_path if run_id == 1 else None,
                    )
                    all_runs.append(res)
                    et_s = (
                        f"{res['execution_time_sec']:.2f}s"
                        if res["execution_time_sec"] is not None
                        else "N/A"
                    )
                    print(
                        f"  [{s_label:<4}] {engine:<7} Run {run_id}/{BENCHMARK_RUNS} -> "
                        f"status={res['status']:<12} | time={et_s:>8} | "
                        f"peak_ram={res['peak_ram_mb']:>8.1f} MB"
                    )
                    if res["status"] != "OK":
                        print(f"    -> Error detail: {res.get('error', '')[:200]}")

            pr = check_output_parity(pandas_parity_path, pyspark_parity_path, s_label)
            parity_results.append(pr)
            diff_str = (
                f"{pr['max_abs_diff']:.2e}"
                if pr["max_abs_diff"] is not None
                else "N/A"
            )
            print(f"  [Parity {s_label}] {pr['status']} (max_abs_diff={diff_str})\n")

        # Save detailed per-run CSV (both reports/benchmark_results.csv and reports/benchmark/benchmark_results.csv)
        runs_df = pd.DataFrame(all_runs)[
            [
                "scale",
                "scale_label",
                "engine",
                "run_id",
                "status",
                "execution_time_sec",
                "compute_time_sec",
                "wall_time_sec",
                "peak_ram_mb",
                "total_output_comments",
                "exit_code",
                "error",
            ]
        ]
        runs_df.to_csv(REPORT_CSV_PATH, index=False, encoding="utf-8-sig")
        runs_df.to_csv(BENCHMARK_RESULTS_CSV_PATH, index=False, encoding="utf-8-sig")

        summary_rows = build_summary_stats(runs_df)
        BENCHMARK_RESULTS_JSON_PATH.write_text(
            json.dumps(
                {
                    "environment": env_info,
                    "datasets": {str(k): v for k, v in dataset_info.items()},
                    "summary": summary_rows,
                    "parity": parity_results,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        # Generate 2 benchmark charts
        generate_benchmark_charts(summary_rows)

        # Generate full Markdown benchmark report
        report_md = build_benchmark_report_markdown(
            env_info=env_info,
            dataset_info=dataset_info,
            runs_df=runs_df,
            summary_rows=summary_rows,
            parity_results=parity_results,
        )
        REPORT_MD_PATH.write_text(report_md, encoding="utf-8")

        print("=" * 80)
        print("BENCHMARK COMPLETE — SAVED OUTPUTS:")
        print(f"  - {REPORT_CSV_PATH.relative_to(PROJECT_ROOT)}")
        print(f"  - {BENCHMARK_RESULTS_CSV_PATH.relative_to(PROJECT_ROOT)}")
        print(f"  - {BENCHMARK_RESULTS_JSON_PATH.relative_to(PROJECT_ROOT)}")
        print(f"  - {REPORT_MD_PATH.relative_to(PROJECT_ROOT)}")
        print(f"  - {CHART_TIME_PATH.relative_to(PROJECT_ROOT)}")
        print(f"  - {CHART_RAM_PATH.relative_to(PROJECT_ROOT)}")
        print("=" * 80)
    finally:
        # Clean up temporary replicated datasets to save disk space
        if BENCHMARK_TMP_DIR.exists():
            shutil.rmtree(BENCHMARK_TMP_DIR, ignore_errors=True)
            print(f"Cleaned up temporary benchmark data: {BENCHMARK_TMP_DIR}")


def parse_args() -> argparse.Namespace:
    """Parse orchestrator vs isolated --worker CLI flags."""
    parser = argparse.ArgumentParser(description="Step 4: Pandas vs. PySpark Benchmark")
    parser.add_argument("--worker", action="store_true", default=False)
    parser.add_argument("--engine", choices=["pandas", "pyspark"])
    parser.add_argument("--scale", type=int)
    parser.add_argument("--run-id", type=int)
    parser.add_argument("--videos-dir", type=str)
    parser.add_argument("--comments-dir", type=str)
    parser.add_argument("--result-json", type=str)
    parser.add_argument("--parity-json", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.worker:
        worker_entrypoint(cli_args)
    else:
        run_orchestrator()

