"""Step 3: KPI computation, Broadcast Join, Tuned VADER Sentiment UDF, and aggregation.

Runs on 100% of clean Parquet data from ``data/processed/``:
1. Computes Engagement Rate (ER) and Dislike Ratio on deduplicated Videos.
2. Broadcast-joins Videos with Comments on ``video_id``.
3. Scores English comment sentiment via a PySpark UDF backed by Tuned ``vaderSentiment``
   (asymmetric thresholds +0.40 / -0.25 + ``YOUTUBE_CUSTOM_LEXICON``, initialized once
   per Python worker process).
4. Saves compact JSON aggregated tables to ``data/aggregated/`` for Visualization
   and MongoDB serving (and exports the 50-row manual sample CSV only if missing,
   preserving existing manual labels).
5. Optional ``--audit`` mode (off by default): samples boundary comments in
   ``[-0.35, +0.45]`` and cross-checks them with RoBERTa, writing results to
   ``data/aggregated/hard_comments_roberta_audit.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import DataFrame, SparkSession, functions as F, types as T

from config.config import (
    AGGREGATED_DIR,
    AGG_HARD_COMMENTS_AUDIT_PATH,
    PROCESSED_DIR,
    RANDOM_SEED,
    ROBERTA_AUDIT_MODEL,
    ROBERTA_AUDIT_SAMPLE_SIZE,
    ROBERTA_BOUNDARY_HIGH,
    ROBERTA_BOUNDARY_LOW,
    VADER_NEG_THRESHOLD,
    VADER_POS_THRESHOLD,
    VADER_SAMPLE_SIZE,
    VADER_VALIDATION_SAMPLE_PATH,
    YOUTUBE_CUSTOM_LEXICON,
    create_spark_session,
    ensure_directories,
)

# Worker-local singleton to avoid reloading the VADER lexicon on every row
_VADER_ANALYZER = None
_CUSTOM_LEXICON_COPY = dict(YOUTUBE_CUSTOM_LEXICON)


def _compute_vader_compound(text: str | None) -> float:
    """Return Tuned VADER compound polarity score in [-1.0, 1.0] for a comment."""
    global _VADER_ANALYZER
    if not text:
        return 0.0
    if _VADER_ANALYZER is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        analyzer = SentimentIntensityAnalyzer()
        analyzer.lexicon.update(_CUSTOM_LEXICON_COPY)
        _VADER_ANALYZER = analyzer
    return float(_VADER_ANALYZER.polarity_scores(text)["compound"])


vader_compound_udf = F.udf(_compute_vader_compound, T.DoubleType())


def compute_video_kpis(videos_df: DataFrame) -> DataFrame:
    """Add engagement_rate (ER) and dislike_ratio columns per project rules.

    - ER = (likes + comment_total) / views * 100
    - Dislike Ratio = dislikes / (likes + dislikes) * 100
    """
    return videos_df.withColumn(
        "engagement_rate",
        F.when(
            F.col("views") > 0,
            (F.col("likes") + F.col("comment_total")) / F.col("views") * F.lit(100.0),
        ).otherwise(F.lit(0.0)),
    ).withColumn(
        "dislike_ratio",
        F.when(
            (F.col("likes") + F.col("dislikes")) > 0,
            F.col("dislikes") / (F.col("likes") + F.col("dislikes")) * F.lit(100.0),
        ).otherwise(F.lit(0.0)),
    )


def score_comments_sentiment(
    comments_df: DataFrame, videos_kpi_df: DataFrame
) -> DataFrame:
    """Join comments with video metadata and apply VADER sentiment UDF."""
    video_meta = videos_kpi_df.select(
        "video_id",
        "title",
        "category_id",
        "category_name",
    )

    joined_df = comments_df.join(
        F.broadcast(video_meta), on="video_id", how="inner"
    )

    scored_df = joined_df.withColumn(
        "sentiment_score", vader_compound_udf(F.col("comment_text"))
    ).withColumn(
        "sentiment_label",
        F.when(F.col("sentiment_score") >= VADER_POS_THRESHOLD, F.lit("Positive"))
        .when(F.col("sentiment_score") <= VADER_NEG_THRESHOLD, F.lit("Negative"))
        .otherwise(F.lit("Neutral")),
    )
    return scored_df


def build_category_kpis(videos_kpi_df: DataFrame) -> DataFrame:
    """Aggregate video-level KPIs by category (unweighted, median, and view-weighted)."""
    return (
        videos_kpi_df.groupBy("category_id", "category_name")
        .agg(
            F.count("video_id").alias("video_count"),
            F.sum("views").alias("total_views"),
            F.round(F.avg("views"), 2).alias("avg_views"),
            F.percentile_approx("views", 0.5).alias("median_views"),
            F.percentile_approx("views", 0.75).alias("p75_views"),
            F.percentile_approx("views", 0.90).alias("p90_views"),
            F.sum("likes").alias("total_likes"),
            F.sum("dislikes").alias("total_dislikes"),
            F.sum("comment_total").alias("total_comment_count"),
            F.round(F.avg("engagement_rate"), 4).alias("avg_engagement_rate"),
            F.round(F.percentile_approx("engagement_rate", 0.5), 4).alias(
                "median_engagement_rate"
            ),
            F.round(
                F.when(
                    F.sum("views") > 0,
                    (F.sum("likes") + F.sum("comment_total"))
                    / F.sum("views")
                    * F.lit(100.0),
                ).otherwise(F.lit(0.0)),
                4,
            ).alias("weighted_engagement_rate"),
            F.round(F.avg("dislike_ratio"), 4).alias("avg_dislike_ratio"),
            F.round(F.percentile_approx("dislike_ratio", 0.5), 4).alias(
                "median_dislike_ratio"
            ),
            F.round(
                F.when(
                    (F.sum("likes") + F.sum("dislikes")) > 0,
                    F.sum("dislikes")
                    / (F.sum("likes") + F.sum("dislikes"))
                    * F.lit(100.0),
                ).otherwise(F.lit(0.0)),
                4,
            ).alias("weighted_dislike_ratio"),
        )
        .orderBy(F.col("total_views").desc())
    )


def build_video_sentiment_vs_engagement(
    videos_kpi_df: DataFrame, scored_comments_df: DataFrame
) -> DataFrame:
    """Combine video KPIs with aggregated comment sentiment metrics per video."""
    per_video_sentiment = scored_comments_df.groupBy("video_id").agg(
        F.count("*").alias("analyzed_comments"),
        F.sum(F.when(F.col("sentiment_label") == "Positive", 1).otherwise(0)).alias(
            "positive_count"
        ),
        F.sum(F.when(F.col("sentiment_label") == "Neutral", 1).otherwise(0)).alias(
            "neutral_count"
        ),
        F.sum(F.when(F.col("sentiment_label") == "Negative", 1).otherwise(0)).alias(
            "negative_count"
        ),
        F.round(F.avg("sentiment_score"), 4).alias("avg_sentiment_score"),
        F.round(F.avg("comment_likes"), 2).alias("avg_comment_likes"),
    )

    combined = (
        videos_kpi_df.join(per_video_sentiment, on="video_id", how="inner")
        .withColumn(
            "positive_pct",
            F.round(F.col("positive_count") / F.col("analyzed_comments") * 100.0, 2),
        )
        .withColumn(
            "neutral_pct",
            F.round(F.col("neutral_count") / F.col("analyzed_comments") * 100.0, 2),
        )
        .withColumn(
            "negative_pct",
            F.round(F.col("negative_count") / F.col("analyzed_comments") * 100.0, 2),
        )
        .withColumn(
            "dominant_sentiment",
            F.when(
                (F.col("positive_count") >= F.col("neutral_count"))
                & (F.col("positive_count") >= F.col("negative_count")),
                F.lit("Positive"),
            )
            .when(
                (F.col("negative_count") >= F.col("neutral_count"))
                & (F.col("negative_count") > F.col("positive_count")),
                F.lit("Negative"),
            )
            .otherwise(F.lit("Neutral")),
        )
        .select(
            "video_id",
            "title",
            "channel_title",
            "category_id",
            "category_name",
            F.col("trending_date").cast("string").alias("trending_date"),
            "views",
            "likes",
            "dislikes",
            "comment_total",
            F.round("engagement_rate", 4).alias("engagement_rate"),
            F.round("dislike_ratio", 4).alias("dislike_ratio"),
            "analyzed_comments",
            "positive_count",
            "neutral_count",
            "negative_count",
            "positive_pct",
            "neutral_pct",
            "negative_pct",
            "avg_sentiment_score",
            "avg_comment_likes",
            "dominant_sentiment",
        )
        .orderBy(F.col("views").desc())
    )
    return combined


def build_sentiment_by_category(
    scored_comments_df: DataFrame, category_kpis_df: DataFrame
) -> DataFrame:
    """Aggregate comment sentiment distribution by category and attach KPI averages."""
    cat_sentiment = (
        scored_comments_df.groupBy("category_id", "category_name")
        .agg(
            F.count("*").alias("analyzed_comments"),
            F.sum(F.when(F.col("sentiment_label") == "Positive", 1).otherwise(0)).alias(
                "positive_count"
            ),
            F.sum(F.when(F.col("sentiment_label") == "Neutral", 1).otherwise(0)).alias(
                "neutral_count"
            ),
            F.sum(F.when(F.col("sentiment_label") == "Negative", 1).otherwise(0)).alias(
                "negative_count"
            ),
            F.round(F.avg("sentiment_score"), 4).alias("avg_sentiment_score"),
            F.round(F.avg("comment_likes"), 2).alias("avg_comment_likes"),
        )
        .withColumn(
            "positive_pct",
            F.round(F.col("positive_count") / F.col("analyzed_comments") * 100.0, 2),
        )
        .withColumn(
            "neutral_pct",
            F.round(F.col("neutral_count") / F.col("analyzed_comments") * 100.0, 2),
        )
        .withColumn(
            "negative_pct",
            F.round(F.col("negative_count") / F.col("analyzed_comments") * 100.0, 2),
        )
    )

    return (
        cat_sentiment.join(
            category_kpis_df.select(
                "category_id",
                "video_count",
                "avg_engagement_rate",
                "avg_dislike_ratio",
            ),
            on="category_id",
            how="left",
        )
        .orderBy(F.col("analyzed_comments").desc())
    )


def save_df_as_json(df: DataFrame, output_path: Path) -> int:
    """Collect a compact aggregated Spark DataFrame and save as a UTF-8 JSON array."""
    records: list[dict[str, Any]] = [row.asDict(recursive=True) for row in df.collect()]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=2)
    return len(records)


def export_vader_validation_sample(
    scored_comments_df: DataFrame,
    output_path: Path,
    sample_size: int = VADER_SAMPLE_SIZE,
    overwrite: bool = False,
) -> tuple[int, bool]:
    """Export random sample of scored comments to CSV unless already labeled/present."""
    if output_path.exists() and not overwrite:
        return sample_size, False
    sample_df = (
        scored_comments_df.select(
            "video_id",
            "title",
            "category_name",
            "comment_text",
            F.round("sentiment_score", 4).alias("sentiment_score"),
            "sentiment_label",
        )
        .orderBy(F.rand(seed=RANDOM_SEED))
        .limit(sample_size)
    )
    pdf = sample_df.toPandas()
    pdf["manual_label"] = ""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.to_csv(output_path, index=False, encoding="utf-8-sig")
    return len(pdf), True


def run_roberta_boundary_audit(
    scored_comments_df: DataFrame,
    output_path: Path = AGG_HARD_COMMENTS_AUDIT_PATH,
    sample_size: int = ROBERTA_AUDIT_SAMPLE_SIZE,
) -> dict[str, Any]:
    """Optional (--audit) RoBERTa cross-check on boundary-zone comments [-0.35, +0.45].

    Lazily imports ``torch`` and ``transformers`` only when ``--audit`` is requested,
    keeping the default Big Data pipeline strictly within the lean core tech stack.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t_audit0 = time.perf_counter()
    boundary_df = (
        scored_comments_df.filter(
            (F.col("sentiment_score") >= ROBERTA_BOUNDARY_LOW)
            & (F.col("sentiment_score") <= ROBERTA_BOUNDARY_HIGH)
        )
        .select(
            "video_id",
            "title",
            "category_name",
            "comment_text",
            "comment_likes",
            F.round("sentiment_score", 4).alias("vader_score"),
            F.col("sentiment_label").alias("vader_label"),
        )
        .orderBy(F.rand(seed=RANDOM_SEED))
        .limit(sample_size)
    )

    rows = [r.asDict(recursive=True) for r in boundary_df.collect()]
    texts = [str(r["comment_text"] or "") for r in rows]

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            ROBERTA_AUDIT_MODEL, local_files_only=True
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            ROBERTA_AUDIT_MODEL, local_files_only=True
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(ROBERTA_AUDIT_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(ROBERTA_AUDIT_MODEL)
    model.eval()

    id2label = {
        int(k): (
            "Positive"
            if "pos" in str(v).lower()
            else ("Negative" if "neg" in str(v).lower() else "Neutral")
        )
        for k, v in model.config.id2label.items()
    }

    batch_size = 32
    rob_labels: list[str] = []
    rob_confs: list[float] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1)
            max_probs, max_ids = torch.max(probs, dim=-1)
            for idx, prob in zip(max_ids.tolist(), max_probs.tolist()):
                rob_labels.append(id2label[idx])
                rob_confs.append(round(float(prob), 4))

    agreed = 0
    shift_counts: dict[str, int] = {}
    audited_records: list[dict[str, Any]] = []
    for rec, r_lbl, r_conf in zip(rows, rob_labels, rob_confs):
        is_agree = rec["vader_label"] == r_lbl
        if is_agree:
            agreed += 1
        shift_key = f"{rec['vader_label']}->{r_lbl}"
        shift_counts[shift_key] = shift_counts.get(shift_key, 0) + 1
        audited_records.append(
            {
                **rec,
                "roberta_label": r_lbl,
                "roberta_confidence": r_conf,
                "agreed": is_agree,
            }
        )

    audit_elapsed = time.perf_counter() - t_audit0
    n_audited = len(audited_records)
    agreement_pct = round((agreed / n_audited) * 100.0, 2) if n_audited else 0.0

    payload = {
        "metadata": {
            "model": ROBERTA_AUDIT_MODEL,
            "boundary_range": [ROBERTA_BOUNDARY_LOW, ROBERTA_BOUNDARY_HIGH],
            "sample_size": n_audited,
            "agreement_count": agreed,
            "agreement_pct": agreement_pct,
            "label_transitions": shift_counts,
            "audit_elapsed_sec": round(audit_elapsed, 2),
        },
        "records": audited_records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return payload["metadata"]


def parse_args() -> argparse.Namespace:
    """Parse optional CLI flags."""
    parser = argparse.ArgumentParser(
        description="Step 3: YouTube KPIs & Tuned VADER Sentiment pipeline on PySpark."
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        default=False,
        help=(
            "Optional quality audit: sample boundary comments in "
            f"[{ROBERTA_BOUNDARY_LOW:+.2f}, {ROBERTA_BOUNDARY_HIGH:+.2f}] "
            "and cross-check with RoBERTa."
        ),
    )
    return parser.parse_args()


def run_step_03(
    spark: SparkSession,
    processed_dir: Path = PROCESSED_DIR,
    aggregated_dir: Path = AGGREGATED_DIR,
    run_audit: bool = False,
    export_sample: bool = True,
) -> dict[str, Any]:
    """Run Step 3 analytics & Tuned VADER NLP inside an existing SparkSession."""
    proc_path = Path(processed_dir)
    agg_path = Path(aggregated_dir)
    agg_path.mkdir(parents=True, exist_ok=True)

    cat_kpis_path = agg_path / "category_kpis.json"
    top_videos_path = agg_path / "top_videos_kpis.json"
    sent_cat_path = agg_path / "sentiment_by_category.json"
    sent_eng_path = agg_path / "sentiment_vs_engagement.json"
    audit_path = agg_path / "hard_comments_roberta_audit.json"

    t0 = time.perf_counter()
    videos_df = spark.read.parquet(str(proc_path / "videos_clean.parquet"))
    comments_df = spark.read.parquet(str(proc_path / "comments_clean.parquet"))

    videos_kpi_df = compute_video_kpis(videos_df).cache()
    scored_comments_df = score_comments_sentiment(comments_df, videos_kpi_df).cache()

    try:
        total_scored = scored_comments_df.count()
        overall_sentiment = (
            scored_comments_df.groupBy("sentiment_label")
            .agg(
                F.count("*").alias("count"),
                F.round(F.avg("sentiment_score"), 4).alias("avg_score"),
            )
            .collect()
        )
        overall_kpis = videos_kpi_df.agg(
            F.count("*").alias("videos"),
            F.round(F.avg("engagement_rate"), 4).alias("avg_er"),
            F.round(F.percentile_approx("engagement_rate", 0.5), 4).alias("med_er"),
            F.round(F.avg("dislike_ratio"), 4).alias("avg_dr"),
            F.round(F.percentile_approx("dislike_ratio", 0.5), 4).alias("med_dr"),
        ).collect()[0]

        category_kpis_df = build_category_kpis(videos_kpi_df)
        sentiment_vs_engagement_df = build_video_sentiment_vs_engagement(
            videos_kpi_df, scored_comments_df
        )
        top_videos_df = sentiment_vs_engagement_df.limit(100)
        sentiment_by_category_df = build_sentiment_by_category(
            scored_comments_df, category_kpis_df
        )

        n_cat_kpis = save_df_as_json(category_kpis_df, cat_kpis_path)
        n_top_videos = save_df_as_json(top_videos_df, top_videos_path)
        n_sent_cat = save_df_as_json(sentiment_by_category_df, sent_cat_path)
        n_sent_eng = save_df_as_json(sentiment_vs_engagement_df, sent_eng_path)

        n_sample, sample_written = (0, False)
        if export_sample:
            n_sample, sample_written = export_vader_validation_sample(
                scored_comments_df,
                VADER_VALIDATION_SAMPLE_PATH,
                VADER_SAMPLE_SIZE,
                overwrite=False,
            )

        elapsed = time.perf_counter() - t0

        print("=" * 72)
        print("STEP 3: ANALYTICS & TUNED VADER SENTIMENT SUMMARY")
        print("=" * 72)
        print(
            f"VADER config         : pos >= {VADER_POS_THRESHOLD:+.2f}, "
            f"neg <= {VADER_NEG_THRESHOLD:+.2f}, custom lexicon = {len(YOUTUBE_CUSTOM_LEXICON)} terms"
        )
        print(f"Elapsed time         : {elapsed:.2f}s")
        print(f"Videos analyzed      : {overall_kpis['videos']:,}")
        print(f"Avg / Median ER (%)  : {overall_kpis['avg_er']:.4f}% / {overall_kpis['med_er']:.4f}%")
        print(f"Avg / Median DR (%)  : {overall_kpis['avg_dr']:.4f}% / {overall_kpis['med_dr']:.4f}%")
        print(f"Comments scored      : {total_scored:,}")
        print("\nOverall Tuned VADER Sentiment Distribution:")
        sentiment_dist: dict[str, dict[str, Any]] = {}
        for row in sorted(overall_sentiment, key=lambda r: r["count"], reverse=True):
            pct = (row["count"] / total_scored) * 100 if total_scored else 0.0
            sentiment_dist[row["sentiment_label"]] = {
                "count": int(row["count"]),
                "pct": round(pct, 2),
                "avg_score": float(row["avg_score"] or 0.0),
            }
            print(
                f"  - {row['sentiment_label']:<8}: {row['count']:>9,} ({pct:>5.2f}%) | avg_score={row['avg_score']:+.4f}"
            )

        print("\nSaved aggregated JSON outputs:")
        print(f"  - {cat_kpis_path} ({n_cat_kpis} records)")
        print(f"  - {top_videos_path} ({n_top_videos} records)")
        print(f"  - {sent_cat_path} ({n_sent_cat} records)")
        print(f"  - {sent_eng_path} ({n_sent_eng} records)")

        audit_meta: dict[str, Any] | None = None
        if run_audit:
            print("\nRunning optional --audit RoBERTa cross-check on boundary comments...")
            audit_meta = run_roberta_boundary_audit(scored_comments_df, output_path=audit_path)
            print(
                f"  - {audit_path} "
                f"({audit_meta['sample_size']:,} rows, agreement={audit_meta['agreement_pct']:.2f}%, "
                f"time={audit_meta['audit_elapsed_sec']:.2f}s)"
            )
    finally:
        videos_kpi_df.unpersist()
        scored_comments_df.unpersist()

    return {
        "elapsed_sec": round(elapsed, 2),
        "videos_analyzed": int(overall_kpis["videos"] or 0),
        "comments_scored": int(total_scored),
        "avg_er": float(overall_kpis["avg_er"] or 0.0),
        "med_er": float(overall_kpis["med_er"] or 0.0),
        "avg_dr": float(overall_kpis["avg_dr"] or 0.0),
        "med_dr": float(overall_kpis["med_dr"] or 0.0),
        "sentiment_distribution": sentiment_dist,
        "output_counts": {
            "category_kpis": n_cat_kpis,
            "top_videos_kpis": n_top_videos,
            "sentiment_by_category": n_sent_cat,
            "sentiment_vs_engagement": n_sent_eng,
        },
        "audit_meta": audit_meta,
    }


def main() -> None:
    """Run Step 3 analytics and Tuned VADER sentiment pipeline on 100% clean data."""
    args = parse_args()
    ensure_directories()
    spark = create_spark_session(app_name="Step03_AnalyticsNLP")
    try:
        run_step_03(
            spark,
            processed_dir=PROCESSED_DIR,
            aggregated_dir=AGGREGATED_DIR,
            run_audit=args.audit,
            export_sample=True,
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

