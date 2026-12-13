"""Step 2: Data cleaning, category mapping, video deduplication, and Parquet export.

Imports reusable raw data loaders from ``src/01_data_ingestion.py``, cleans both
tables using PySpark built-in functions, deduplicates ``video_id`` on Videos
(keeping the latest snapshot by ``date``/``views``), writes Snappy Parquet files
to ``data/processed/``, and prints a CSV vs. Parquet disk-usage comparison.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import DataFrame, Window, functions as F

from config.config import (
    PROCESSED_DIR,
    RAW_DIR,
    create_spark_session,
    ensure_directories,
)

ingestion_mod = importlib.import_module("src.01_data_ingestion")


def clean_videos(videos_df: DataFrame, categories_df: DataFrame) -> DataFrame:
    """Map category names, normalize types, and deduplicate by video_id.

    Supports both ``date`` (dd.MM from datasnaek US dataset) and ``trending_date``
    (yy.dd.MM or yyyy-MM-dd). Deduplication keeps the latest record per ``video_id``
    ordered by parsed ``trending_date`` (desc), ``views`` (desc), ``likes`` (desc).
    """
    df = videos_df
    if "tags" not in df.columns:
        df = df.withColumn("tags", F.lit(""))
    if "thumbnail_link" not in df.columns:
        df = df.withColumn("thumbnail_link", F.lit(""))

    if "date" in df.columns:
        df = df.withColumn("date", F.trim(F.col("date").cast("string")))
        parsed_date_expr = F.coalesce(
            F.to_date(F.concat(F.col("date"), F.lit(".2017")), "dd.MM.yyyy"),
            F.to_date(F.col("date"), "yyyy-MM-dd"),
            F.to_date(F.col("date"), "yy.dd.MM"),
        )
    elif "trending_date" in df.columns:
        df = df.withColumn("date", F.trim(F.col("trending_date").cast("string")))
        parsed_date_expr = F.coalesce(
            F.to_date(F.col("date"), "yyyy-MM-dd"),
            F.to_date(F.col("date"), "yy.dd.MM"),
            F.to_date(F.concat(F.col("date"), F.lit(".2017")), "dd.MM.yyyy"),
        )
    else:
        df = df.withColumn("date", F.lit(""))
        parsed_date_expr = F.lit(None).cast("date")

    parsed_df = (
        df.filter(F.col("video_id").isNotNull())
        .withColumn("video_id", F.trim(F.col("video_id").cast("string")))
        .withColumn("title", F.trim(F.col("title").cast("string")))
        .withColumn("channel_title", F.trim(F.col("channel_title").cast("string")))
        .withColumn("tags", F.trim(F.col("tags").cast("string")))
        .withColumn("trending_date", parsed_date_expr)
        .withColumn("category_id", F.col("category_id").cast("int"))
        .withColumn("views", F.col("views").cast("long"))
        .withColumn("likes", F.col("likes").cast("long"))
        .withColumn("dislikes", F.col("dislikes").cast("long"))
        .withColumn("comment_total", F.col("comment_total").cast("long"))
        .filter(
            (F.col("video_id") != "")
            & F.col("views").isNotNull()
            & (F.col("views") >= 0)
        )
    )

    # Deduplicate video_id before joining with comments
    dedup_window = Window.partitionBy("video_id").orderBy(
        F.col("trending_date").desc_nulls_last(),
        F.col("views").desc_nulls_last(),
        F.col("likes").desc_nulls_last(),
    )

    dedup_df = (
        parsed_df.withColumn("_rn", F.row_number().over(dedup_window))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )

    # Map category_id -> category_name from US_category_id.json
    enriched_df = (
        dedup_df.join(F.broadcast(categories_df), on="category_id", how="left")
        .withColumn(
            "category_name",
            F.coalesce(F.col("category_name"), F.lit("Unknown")),
        )
        .select(
            "video_id",
            "title",
            "channel_title",
            "category_id",
            "category_name",
            "tags",
            "views",
            "likes",
            "dislikes",
            "comment_total",
            "thumbnail_link",
            "date",
            "trending_date",
        )
    )
    return enriched_df


def clean_comments(comments_df: DataFrame) -> DataFrame:
    """Clean comment text and numeric fields using Spark built-in functions only."""
    cleaned_df = (
        comments_df.withColumn("video_id", F.trim(F.col("video_id")))
        .withColumn("comment_likes", F.col("likes").cast("long"))
        .withColumn("replies", F.col("replies").cast("long"))
        .filter(
            F.col("video_id").isNotNull()
            & (F.col("video_id") != "")
            & F.col("comment_text").isNotNull()
            & F.col("comment_likes").isNotNull()
            & F.col("replies").isNotNull()
        )
        # Clean comment_text in-place with Spark built-in functions (avoid duplicating free-text)
        .withColumn(
            "comment_text",
            F.regexp_replace(F.col("comment_text"), r"https?://\S+|www\.\S+", " "),
        )
        .withColumn(
            "comment_text",
            F.regexp_replace(F.col("comment_text"), r"<[^>]+>", " "),
        )
        .withColumn(
            "comment_text",
            F.regexp_replace(F.col("comment_text"), r"[\r\n\t]+", " "),
        )
        .withColumn(
            "comment_text",
            F.regexp_replace(F.col("comment_text"), r"\s+", " "),
        )
        .withColumn("comment_text", F.lower(F.trim(F.col("comment_text"))))
        .filter(F.col("comment_text") != "")
        .select(
            "video_id",
            "comment_text",
            "comment_likes",
            "replies",
        )
    )
    return cleaned_df


def get_path_size_bytes(path: Path) -> int:
    """Return total byte size of a file or all files inside a directory."""
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return 0


def print_storage_comparison(
    raw_videos_bytes: int,
    parquet_videos_bytes: int,
    raw_comments_bytes: int,
    parquet_comments_bytes: int,
) -> dict[str, float]:
    """Print formatted CSV vs. Parquet disk usage comparison table."""
    to_mb = lambda b: b / (1024 * 1024)

    rv_mb, pv_mb = to_mb(raw_videos_bytes), to_mb(parquet_videos_bytes)
    rc_mb, pc_mb = to_mb(raw_comments_bytes), to_mb(parquet_comments_bytes)
    tot_raw_mb = rv_mb + rc_mb
    tot_parq_mb = pv_mb + pc_mb

    v_save = (1 - pv_mb / rv_mb) * 100 if rv_mb else 0.0
    c_save = (1 - pc_mb / rc_mb) * 100 if rc_mb else 0.0
    t_save = (1 - tot_parq_mb / tot_raw_mb) * 100 if tot_raw_mb else 0.0

    print("\n" + "=" * 72)
    print("STORAGE COMPARISON: RAW CSV vs. CLEAN PARQUET (SNAPPY)")
    print("=" * 72)
    print(f"{'Dataset':<18} | {'Raw CSV (MB)':>14} | {'Parquet (MB)':>14} | {'Reduction (%)':>14}")
    print("-" * 72)
    print(f"{'USvideos':<18} | {rv_mb:>14.2f} | {pv_mb:>14.2f} | {v_save:>13.2f}%")
    print(f"{'UScomments':<18} | {rc_mb:>14.2f} | {pc_mb:>14.2f} | {c_save:>13.2f}%")
    print("-" * 72)
    print(f"{'TOTAL':<18} | {tot_raw_mb:>14.2f} | {tot_parq_mb:>14.2f} | {t_save:>13.2f}%")
    print("=" * 72)

    return {
        "raw_videos_mb": round(rv_mb, 2),
        "parquet_videos_mb": round(pv_mb, 2),
        "raw_comments_mb": round(rc_mb, 2),
        "parquet_comments_mb": round(pc_mb, 2),
        "total_raw_mb": round(tot_raw_mb, 2),
        "total_parquet_mb": round(tot_parq_mb, 2),
        "total_reduction_pct": round(t_save, 2),
    }


def run_step_02(
    spark: "SparkSession",
    input_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, object]:
    """Run Step 2 cleaning pipeline using an existing SparkSession and custom paths."""
    input_path = Path(input_dir)
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    processed_videos_path = out_dir / "videos_clean.parquet"
    processed_comments_path = out_dir / "comments_clean.parquet"

    raw_videos_df, raw_comments_df, categories_df = ingestion_mod.load_raw_data(
        spark, input_dir=input_path
    )

    raw_videos_count = raw_videos_df.count()
    raw_comments_count = raw_comments_df.count()

    videos_clean_df = clean_videos(raw_videos_df, categories_df).cache()
    comments_clean_df = clean_comments(raw_comments_df).cache()

    try:
        clean_videos_count = videos_clean_df.count()
        clean_comments_count = comments_clean_df.count()

        distinct_clean_videos = videos_clean_df.select("video_id").distinct().count()
        date_stats = videos_clean_df.agg(
            F.min("trending_date").alias("min_date"),
            F.max("trending_date").alias("max_date"),
            F.sum(F.when(F.col("trending_date").isNull(), 1).otherwise(0)).alias("null_dates"),
            F.sum(F.when(F.col("category_name") == "Unknown", 1).otherwise(0)).alias("unknown_cats"),
        ).collect()[0]

        print("=" * 72)
        print("CLEANING & DEDUPLICATION SUMMARY")
        print("=" * 72)
        print(
            f"Videos  : {raw_videos_count:,} raw -> {clean_videos_count:,} clean "
            f"(distinct video_id: {distinct_clean_videos:,}, removed {raw_videos_count - clean_videos_count:,} duplicates)"
        )
        print(
            f"Comments: {raw_comments_count:,} raw -> {clean_comments_count:,} clean "
            f"(removed {raw_comments_count - clean_comments_count:,} null/malformed/empty rows)"
        )
        print(
            f"Date range: {date_stats['min_date']} to {date_stats['max_date']} "
            f"| null dates: {date_stats['null_dates']} | Unknown categories: {date_stats['unknown_cats']}"
        )

        # Write Snappy-compressed Parquet files
        videos_clean_df.coalesce(1).write.mode("overwrite").option(
            "compression", "snappy"
        ).parquet(str(processed_videos_path))

        comments_clean_df.repartition(4).write.mode("overwrite").option(
            "compression", "snappy"
        ).parquet(str(processed_comments_path))

        storage_stats = print_storage_comparison(
            raw_videos_bytes=get_path_size_bytes(input_path / "USvideos.csv"),
            parquet_videos_bytes=get_path_size_bytes(processed_videos_path),
            raw_comments_bytes=get_path_size_bytes(input_path / "UScomments.csv"),
            parquet_comments_bytes=get_path_size_bytes(processed_comments_path),
        )
    finally:
        videos_clean_df.unpersist()
        comments_clean_df.unpersist()

    return {
        "raw_videos_count": raw_videos_count,
        "clean_videos_count": clean_videos_count,
        "raw_comments_count": raw_comments_count,
        "clean_comments_count": clean_comments_count,
        "min_date": str(date_stats["min_date"]),
        "max_date": str(date_stats["max_date"]),
        "storage": storage_stats,
    }


def main() -> None:
    """Run Step 2 cleaning pipeline and export processed Parquet datasets."""
    ensure_directories()
    spark = create_spark_session(app_name="Step02_DataCleaning")
    try:
        run_step_02(spark, input_dir=RAW_DIR, processed_dir=PROCESSED_DIR)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

