"""Central configuration for YouTube Social Media Analytics (PySpark local[*])."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:
    from pyspark.sql import SparkSession

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = BASE_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
AGGREGATED_DIR: Path = DATA_DIR / "aggregated"
STAGING_DIR: Path = DATA_DIR / "staging"
BACKUP_DIR: Path = DATA_DIR / "backup"

REPORTS_DIR: Path = BASE_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
BENCHMARK_DIR: Path = REPORTS_DIR / "benchmark"

# Runtime state files (atomic lock & processed bundle manifest)
PIPELINE_LOCK_PATH: Path = BASE_DIR / ".pipeline.lock"
MANIFEST_PATH: Path = BASE_DIR / ".last_processed_manifest.json"
MARKETING_QUERY_OUTPUT_PATH: Path = REPORTS_DIR / "marketing_query_results.json"

# Required atomic input bundle filenames (fixed canonical order for fingerprinting)
REQUIRED_RAW_FILES: tuple[str, str, str] = (
    "USvideos.csv",
    "UScomments.csv",
    "US_category_id.json",
)

# Raw input files (Kaggle - datasnaek)
RAW_VIDEOS_PATH: Path = RAW_DIR / "USvideos.csv"
RAW_COMMENTS_PATH: Path = RAW_DIR / "UScomments.csv"
RAW_CATEGORY_PATH: Path = RAW_DIR / "US_category_id.json"

# Processed Parquet directories
PROCESSED_VIDEOS_PATH: Path = PROCESSED_DIR / "videos_clean.parquet"
PROCESSED_COMMENTS_PATH: Path = PROCESSED_DIR / "comments_clean.parquet"

# Aggregated output files (for Visualization & MongoDB)
AGG_CATEGORY_KPIS_PATH: Path = AGGREGATED_DIR / "category_kpis.json"
AGG_TOP_VIDEOS_PATH: Path = AGGREGATED_DIR / "top_videos_kpis.json"
AGG_SENTIMENT_BY_CATEGORY_PATH: Path = AGGREGATED_DIR / "sentiment_by_category.json"
AGG_SENTIMENT_VS_ENGAGEMENT_PATH: Path = AGGREGATED_DIR / "sentiment_vs_engagement.json"
AGG_HARD_COMMENTS_AUDIT_PATH: Path = AGGREGATED_DIR / "hard_comments_roberta_audit.json"

# Manual VADER validation sample & Benchmark outputs
VADER_VALIDATION_SAMPLE_PATH: Path = REPORTS_DIR / "vader_validation_sample_50.csv"
BENCHMARK_RESULTS_CSV_PATH: Path = BENCHMARK_DIR / "benchmark_results.csv"
BENCHMARK_RESULTS_JSON_PATH: Path = BENCHMARK_DIR / "benchmark_results.json"

# ---------------------------------------------------------------------------
# Spark Configuration (local[*] mode)
# ---------------------------------------------------------------------------
SPARK_APP_NAME: str = "YouTubeSocialMediaAnalytics"
SPARK_MASTER: str = "local[*]"
SPARK_DRIVER_MEMORY: str = "4g"
SPARK_SHUFFLE_PARTITIONS: int = 8

# ---------------------------------------------------------------------------
# Analytics, NLP & Benchmark Constants
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42

# Tuned VADER asymmetric thresholds & YouTube custom slang lexicon
# Validated on Dev-50 (74.0% Acc, 0.7090 Macro F1) & Holdout-100 (66.0% Acc, 0.6532 Macro F1)
VADER_POS_THRESHOLD: float = 0.40
VADER_NEG_THRESHOLD: float = -0.25
VADER_SAMPLE_SIZE: int = 50
YOUTUBE_CUSTOM_LEXICON: dict[str, float] = {
    "meh": -1.5,
    "spoiler": -1.5,
    "spoilers": -1.5,
    "bleeding": -2.0,
    "sleazy": -2.5,
    ":c": -2.0,
}

# Optional RoBERTa quality audit configuration (--audit flag in 03_analytics_nlp.py)
ROBERTA_AUDIT_MODEL: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
ROBERTA_AUDIT_SAMPLE_SIZE: int = 5000
ROBERTA_BOUNDARY_LOW: float = -0.35
ROBERTA_BOUNDARY_HIGH: float = 0.45

# Controlled benchmark settings
BENCHMARK_SCALES: list[int] = [100_000, 1_000_000, 5_000_000]
BENCHMARK_RUNS: int = 3

# ---------------------------------------------------------------------------
# Input Bundle Validation & Automation Settings
# ---------------------------------------------------------------------------
MIN_NUMERIC_VALIDITY_RATE: float = 0.99
MIN_VIDEO_ID_OVERLAP_RATE: float = 80.0
MAX_MTIME_DIFF_SECONDS: float = 600.0
STRICT_MTIME_CHECK: bool = False
STRICT_CATEGORY_MATCH: bool = False
FILE_STABILITY_POLLS: int = 2
FILE_STABILITY_INTERVAL_SEC: float = 1.0
WATCHDOG_DEBOUNCE_SEC: float = 5.0

# ---------------------------------------------------------------------------
# MongoDB Configuration (loaded from .env)
# ---------------------------------------------------------------------------
load_dotenv(BASE_DIR / ".env")
MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB_NAME: str = os.getenv("MONGO_DB_NAME", "youtube_analytics")
MONGO_ACTIVE_RELEASE_COLLECTION: str = "active_release"


def ensure_directories() -> None:
    """Create all project output directories if they do not exist."""
    for directory in (
        RAW_DIR,
        PROCESSED_DIR,
        AGGREGATED_DIR,
        STAGING_DIR,
        BACKUP_DIR,
        FIGURES_DIR,
        BENCHMARK_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def create_spark_session(
    app_name: str = SPARK_APP_NAME,
    driver_memory: str = SPARK_DRIVER_MEMORY,
    shuffle_partitions: int = SPARK_SHUFFLE_PARTITIONS,
) -> "SparkSession":
    """Initialize and return a configured SparkSession running in local[*] mode."""
    from pyspark.sql import SparkSession

    # Ensure PySpark workers on Windows use the active Python interpreter
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    # On Windows, configure local winutils shim if HADOOP_HOME is unset
    if os.name == "nt":
        hadoop_home = os.environ.get("HADOOP_HOME")
        if not hadoop_home:
            local_hadoop = BASE_DIR / ".hadoop"
            if (local_hadoop / "bin" / "winutils.exe").exists():
                hadoop_home = str(local_hadoop)
                os.environ["HADOOP_HOME"] = hadoop_home
        if hadoop_home:
            hadoop_bin = str(Path(hadoop_home) / "bin")
            current_path = os.environ.get("PATH", "")
            if hadoop_bin.lower() not in current_path.lower():
                os.environ["PATH"] = f"{hadoop_bin};{current_path}"

    spark = (
        SparkSession.builder.appName(app_name)
        .master(SPARK_MASTER)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark

