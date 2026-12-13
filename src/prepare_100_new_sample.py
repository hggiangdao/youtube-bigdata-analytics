"""Create an independent 100-comment Holdout set for unbiased VADER evaluation.

Reads cleaned Parquet tables via PySpark, excludes all comments already present
in ``reports/vader_validation_sample_50.csv``, samples 100 brand-new distinct
comments with video metadata, saves ``reports/vader_validation_sample_100_new.csv``,
and prints the full CSV content to stdout for easy manual labeling.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from pyspark.sql import functions as F

from config.config import (
    PROCESSED_COMMENTS_PATH,
    PROCESSED_VIDEOS_PATH,
    REPORTS_DIR,
    VADER_VALIDATION_SAMPLE_PATH,
    create_spark_session,
)

HOLDOUT_OUTPUT_PATH = REPORTS_DIR / "vader_validation_sample_100_new.csv"
HOLDOUT_SIZE = 100
HOLDOUT_SEED = 2026


def main() -> None:
    """Sample 100 disjoint comments and export to CSV."""
    if not VADER_VALIDATION_SAMPLE_PATH.exists():
        raise FileNotFoundError(
            f"Existing 50-row sample not found: {VADER_VALIDATION_SAMPLE_PATH}"
        )

    old_df = pd.read_csv(VADER_VALIDATION_SAMPLE_PATH, encoding="utf-8-sig")
    old_texts = set(old_df["comment_text"].fillna("").astype(str).tolist())

    spark = create_spark_session(app_name="PrepareHoldoutSample100")
    try:
        videos_df = spark.read.parquet(str(PROCESSED_VIDEOS_PATH)).select(
            "video_id", "title", "category_name"
        )
        comments_df = spark.read.parquet(str(PROCESSED_COMMENTS_PATH)).select(
            "video_id", "comment_text"
        )

        # Build Spark DataFrame of already-labeled comment texts for strict anti-join
        old_texts_sdf = spark.createDataFrame(
            [(t,) for t in old_texts], schema=["comment_text"]
        )

        # Exclude all previously sampled texts and deduplicate candidate text
        candidates_df = (
            comments_df.join(
                F.broadcast(old_texts_sdf), on="comment_text", how="left_anti"
            )
            .dropDuplicates(["comment_text"])
            .join(F.broadcast(videos_df), on="video_id", how="inner")
            .select("video_id", "title", "category_name", "comment_text")
        )

        holdout_sdf = candidates_df.orderBy(F.rand(seed=HOLDOUT_SEED)).limit(
            HOLDOUT_SIZE
        )
        holdout_pdf = holdout_sdf.toPandas()
    finally:
        spark.stop()

    holdout_pdf["manual_label"] = ""

    # Strict validation: exactly 100 rows and 0 overlap with old 50-row sample
    overlap = set(holdout_pdf["comment_text"].astype(str)) & old_texts
    if len(holdout_pdf) != HOLDOUT_SIZE:
        raise RuntimeError(
            f"Expected {HOLDOUT_SIZE} holdout rows, got {len(holdout_pdf)}"
        )
    if overlap:
        raise RuntimeError(f"Found {len(overlap)} overlapping comments with 50-row set!")

    HOLDOUT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    holdout_pdf.to_csv(HOLDOUT_OUTPUT_PATH, index=False, encoding="utf-8-sig")

    # Ensure UTF-8 stdout on Windows before printing full CSV
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print(f"# Saved {len(holdout_pdf)} disjoint holdout rows to: {HOLDOUT_OUTPUT_PATH}")
    print(f"# Overlap with {VADER_VALIDATION_SAMPLE_PATH.name}: 0")
    print(holdout_pdf.to_csv(index=False), end="")


if __name__ == "__main__":
    main()

