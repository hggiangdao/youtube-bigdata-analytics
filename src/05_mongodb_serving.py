"""Step 5: Zero-downtime MongoDB Atlas serving layer & Marketing Aggregation Pipelines.

Implements Staging-to-Production Atomic Publication:
1. Uploads ONLY the 4 compact aggregated JSON tables into staging collections
   ``<collection>_staging_<run_id>`` with full query indexes.
2. Verifies 100% document count parity on every staging collection.
3. Runs both Marketing Aggregation Pipelines (+ Weight & DR-Threshold Sensitivity)
   against staging BEFORE touching any active collection.
4. Atomically promotes staging collections via ``rename(..., dropTarget=True)``
   (with fallback to versioned release collections if rename is restricted) and
   updates the ``active_release`` pointer document.
5. On any failure before promotion, cleans up staging collections and preserves
   all active collections intact.
"""

from __future__ import annotations

import json
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import certifi
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import OperationFailure

from config.config import (
    AGGREGATED_DIR,
    MARKETING_QUERY_OUTPUT_PATH,
    MONGO_ACTIVE_RELEASE_COLLECTION,
    MONGO_DB_NAME,
    MONGO_URI,
    ensure_directories,
)

AGGREGATED_FILENAMES: list[tuple[str, str]] = [
    ("category_kpis", "category_kpis.json"),
    ("sentiment_by_category", "sentiment_by_category.json"),
    ("top_videos_kpis", "top_videos_kpis.json"),
    ("sentiment_vs_engagement", "sentiment_vs_engagement.json"),
]


def mask_mongo_uri(uri: str) -> str:
    """Mask password in MongoDB connection URI for safe logging."""
    return re.sub(r"(://[^:/@]+:)([^@]+)(@)", r"\1****\3", uri)


def get_mongo_client(uri: str = MONGO_URI, timeout_ms: int = 15_000) -> MongoClient:
    """Create and verify a PyMongo client (uses certifi CA bundle for Atlas SRV)."""
    kwargs: dict[str, Any] = {"serverSelectionTimeoutMS": timeout_ms}
    if uri.startswith("mongodb+srv://") or "tls=true" in uri.lower():
        kwargs["tlsCAFile"] = certifi.where()
    client = MongoClient(uri, **kwargs)
    client.admin.command("ping")
    return client


def _sanitize_run_id(run_id: str | None) -> str:
    if not run_id:
        return f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    return re.sub(r"[^a-zA-Z0-9_]", "_", run_id)


def _create_indexes_for_collection(db: Database, logical_name: str, physical_name: str) -> None:
    """Create targeted query indexes on the given physical MongoDB collection."""
    col = db[physical_name]
    if logical_name in ("category_kpis", "sentiment_by_category"):
        col.create_index([("category_id", ASCENDING)], unique=True)
    elif logical_name == "top_videos_kpis":
        col.create_index([("video_id", ASCENDING)], unique=True)
    elif logical_name == "sentiment_vs_engagement":
        col.create_index([("video_id", ASCENDING)], unique=True)
        col.create_index([("category_name", ASCENDING), ("engagement_rate", DESCENDING)])
        col.create_index([("dislike_ratio", DESCENDING)])
        col.create_index([("channel_title", ASCENDING)])


def stage_aggregated_to_mongodb(
    db: Database,
    aggregated_dir: Path,
    run_id: str,
) -> tuple[dict[str, str], dict[str, int]]:
    """Upload all 4 aggregated JSON files to staging collections, index, and verify counts."""
    staging_map: dict[str, str] = {}
    expected_counts: dict[str, int] = {}

    for logical_name, filename in AGGREGATED_FILENAMES:
        json_path = Path(aggregated_dir) / filename
        if not json_path.exists():
            raise FileNotFoundError(
                f"Aggregated JSON missing: {json_path}. Run src/03_analytics_nlp.py first."
            )
        with json_path.open("r", encoding="utf-8") as fh:
            records = json.load(fh)
        if not isinstance(records, list) or not records:
            raise ValueError(f"Expected non-empty JSON array in {json_path}")

        staging_col_name = f"{logical_name}_staging_{run_id}"
        staging_col = db[staging_col_name]
        staging_col.drop()
        result = staging_col.insert_many(records)
        _create_indexes_for_collection(db, logical_name, staging_col_name)

        actual_count = staging_col.count_documents({})
        if actual_count != len(records) or len(result.inserted_ids) != len(records):
            raise RuntimeError(
                f"Document count verification failed for {staging_col_name}: "
                f"expected={len(records)}, actual={actual_count}"
            )
        staging_map[logical_name] = staging_col_name
        expected_counts[logical_name] = actual_count

    return staging_map, expected_counts


def cleanup_staging_collections(db: Database, staging_map: dict[str, str]) -> None:
    """Drop staging collections cleanly (used on rollback or post-promotion cleanup)."""
    for col_name in staging_map.values():
        try:
            db.drop_collection(col_name)
        except Exception:
            pass


def promote_staging_to_active(
    db: Database,
    staging_map: dict[str, str],
    counts: dict[str, int],
    run_id: str,
    bundle_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Promote verified staging collections to active release with zero downtime.

    Tries atomic in-database ``rename(..., dropTarget=True)`` into canonical names
    and updates the ``active_release`` pointer. If ``rename`` is restricted by cluster
    privileges, switches the ``active_release`` pointer directly to the verified
    release collections and cleans up prior release collections afterwards.
    """
    prev_release = db[MONGO_ACTIVE_RELEASE_COLLECTION].find_one({"_id": "current"})
    published_collections: dict[str, str] = {}
    promotion_mode = "renameCollection"

    try:
        for logical_name, staging_name in staging_map.items():
            db[staging_name].rename(logical_name, dropTarget=True)
            published_collections[logical_name] = logical_name
    except OperationFailure:
        # Fallback: point active_release to the verified immutable staging collections
        promotion_mode = "active_release_pointer"
        published_collections = dict(staging_map)

    release_doc = {
        "_id": "current",
        "run_id": run_id,
        "bundle_fingerprint": bundle_fingerprint,
        "published_at": datetime.now(timezone.utc).isoformat(),
        "promotion_mode": promotion_mode,
        "collections": published_collections,
        "counts": counts,
        "total_documents": sum(counts.values()),
        "status": "ACTIVE",
    }
    db[MONGO_ACTIVE_RELEASE_COLLECTION].replace_one(
        {"_id": "current"}, release_doc, upsert=True
    )

    # Clean up old pointer-based staging collections from previous releases (if any)
    if prev_release and isinstance(prev_release.get("collections"), dict):
        active_phys = set(published_collections.values())
        for old_phys in prev_release["collections"].values():
            if old_phys not in active_phys and "_staging_" in old_phys:
                try:
                    db.drop_collection(old_phys)
                except Exception:
                    pass

    return release_doc


def get_active_release_metadata(db: Database) -> dict[str, Any] | None:
    """Return the active release pointer document if present."""
    return db[MONGO_ACTIVE_RELEASE_COLLECTION].find_one({"_id": "current"})


def resolve_active_collection_name(db: Database, logical_name: str) -> str:
    """Resolve the active physical collection name for a logical collection."""
    rel = get_active_release_metadata(db)
    if rel and isinstance(rel.get("collections"), dict):
        return str(rel["collections"].get(logical_name, logical_name))
    return logical_name


def _spearman_rank_corr(a: list[float], b: list[float]) -> float:
    """Compute exact Spearman rank correlation (handles ties via average ranks)."""
    n = len(a)
    if n < 2:
        return 1.0

    def _avg_ranks(vals: list[float]) -> list[float]:
        indexed = sorted(enumerate(vals), key=lambda kv: kv[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_r = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_r
            i = j + 1
        return ranks

    ra, rb = _avg_ranks(a), _avg_ranks(b)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den_a = sum((x - ma) ** 2 for x in ra) ** 0.5
    den_b = sum((y - mb) ** 2 for y in rb) ** 0.5
    return round(num / (den_a * den_b), 4) if den_a > 0 and den_b > 0 else 0.0


def run_pipeline_1_brand_safe_channels(
    db: Database,
    return_all_eligible: bool = False,
    max_dislike_ratio: float = 5.0,
    collection_name: str = "sentiment_vs_engagement",
) -> list[dict[str, Any]]:
    """Marketing Pipeline 1: Preliminary Channel Shortlist (Relative Equal-Weighted Z-Score)."""
    pipeline: list[dict[str, Any]] = [
        {
            "$match": {
                "views": {"$gte": 100_000},
                "analyzed_comments": {"$gte": 50},
                "dislike_ratio": {"$lte": max_dislike_ratio},
            }
        },
        {
            "$group": {
                "_id": {
                    "channel_title": "$channel_title",
                    "category_name": "$category_name",
                },
                "trending_videos": {"$sum": 1},
                "total_views": {"$sum": "$views"},
                "max_video_views": {"$max": "$views"},
                "total_analyzed_comments": {"$sum": "$analyzed_comments"},
                "avg_engagement_rate": {"$avg": "$engagement_rate"},
                "std_engagement_rate": {"$stdDevPop": "$engagement_rate"},
                "min_engagement_rate": {"$min": "$engagement_rate"},
                "max_engagement_rate": {"$max": "$engagement_rate"},
                "avg_dislike_ratio": {"$avg": "$dislike_ratio"},
                "avg_positive_pct": {"$avg": "$positive_pct"},
                "avg_negative_pct": {"$avg": "$negative_pct"},
                "avg_sentiment_score": {"$avg": "$avg_sentiment_score"},
            }
        },
        {
            "$match": {
                "trending_videos": {"$gte": 2},
                "avg_engagement_rate": {"$gte": 3.0},
                "avg_positive_pct": {"$gte": 45.0},
            }
        },
        {
            "$group": {
                "_id": None,
                "channels": {"$push": "$$ROOT"},
                "mean_er": {"$avg": "$avg_engagement_rate"},
                "std_er": {"$stdDevPop": "$avg_engagement_rate"},
                "mean_pos": {"$avg": "$avg_positive_pct"},
                "std_pos": {"$stdDevPop": "$avg_positive_pct"},
                "mean_dr": {"$avg": "$avg_dislike_ratio"},
                "std_dr": {"$stdDevPop": "$avg_dislike_ratio"},
            }
        },
        {"$unwind": "$channels"},
        {
            "$addFields": {
                "z_er": {
                    "$cond": [
                        {"$gt": ["$std_er", 0]},
                        {"$divide": [{"$subtract": ["$channels.avg_engagement_rate", "$mean_er"]}, "$std_er"]},
                        0.0,
                    ]
                },
                "z_pos": {
                    "$cond": [
                        {"$gt": ["$std_pos", 0]},
                        {"$divide": [{"$subtract": ["$channels.avg_positive_pct", "$mean_pos"]}, "$std_pos"]},
                        0.0,
                    ]
                },
                "z_dr": {
                    "$cond": [
                        {"$gt": ["$std_dr", 0]},
                        {"$divide": [{"$subtract": ["$channels.avg_dislike_ratio", "$mean_dr"]}, "$std_dr"]},
                        0.0,
                    ]
                },
            }
        },
        {
            "$project": {
                "_id": 0,
                "channel_title": "$channels._id.channel_title",
                "category_name": "$channels._id.category_name",
                "trending_videos": "$channels.trending_videos",
                "total_views": "$channels.total_views",
                "top_video_view_share_pct": {
                    "$round": [
                        {
                            "$cond": [
                                {"$gt": ["$channels.total_views", 0]},
                                {
                                    "$multiply": [
                                        {"$divide": ["$channels.max_video_views", "$channels.total_views"]},
                                        100.0,
                                    ]
                                },
                                0.0,
                            ]
                        },
                        1,
                    ]
                },
                "total_analyzed_comments": "$channels.total_analyzed_comments",
                "avg_engagement_rate": {"$round": ["$channels.avg_engagement_rate", 2]},
                "std_engagement_rate": {"$round": ["$channels.std_engagement_rate", 2]},
                "min_engagement_rate": {"$round": ["$channels.min_engagement_rate", 2]},
                "max_engagement_rate": {"$round": ["$channels.max_engagement_rate", 2]},
                "avg_dislike_ratio": {"$round": ["$channels.avg_dislike_ratio", 2]},
                "avg_positive_pct": {"$round": ["$channels.avg_positive_pct", 2]},
                "avg_negative_pct": {"$round": ["$channels.avg_negative_pct", 2]},
                "avg_sentiment_score": {"$round": ["$channels.avg_sentiment_score", 4]},
                "z_er": {"$round": ["$z_er", 3]},
                "z_pos": {"$round": ["$z_pos", 3]},
                "z_dr": {"$round": ["$z_dr", 3]},
                "screening_z_score": {
                    "$round": [
                        {"$divide": [{"$subtract": [{"$add": ["$z_er", "$z_pos"]}, "$z_dr"]}, 3.0]},
                        3,
                    ]
                },
            }
        },
        {"$sort": {"screening_z_score": -1, "avg_engagement_rate": -1}},
    ]
    if not return_all_eligible:
        pipeline.append({"$limit": 10})
    return list(db[collection_name].aggregate(pipeline))


def compute_pipeline_1_weight_sensitivity(all_channels: list[dict[str, Any]]) -> dict[str, Any]:
    """Check rank stability of Pipeline 1 under alternative weight presets."""
    if len(all_channels) < 3:
        return {
            "eligible_channels_pool": len(all_channels),
            "default_formula": "(z_er + z_pos - z_dr) / 3  [Equal-Weighted Standardized Z-Score]",
            "spearman_vs_er_heavy_50_25_25": None,
            "spearman_vs_pos_heavy_25_50_25": None,
            "spearman_vs_dr_heavy_25_25_50": None,
            "note": "Too few eligible channels for weight sensitivity check.",
        }

    base = [c["screening_z_score"] for c in all_channels]
    er_heavy = [0.5 * c["z_er"] + 0.25 * c["z_pos"] - 0.25 * c["z_dr"] for c in all_channels]
    pos_heavy = [0.25 * c["z_er"] + 0.5 * c["z_pos"] - 0.25 * c["z_dr"] for c in all_channels]
    dr_heavy = [0.25 * c["z_er"] + 0.25 * c["z_pos"] - 0.5 * c["z_dr"] for c in all_channels]

    def _top10_names(scores: list[float]) -> set[str]:
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:10]
        return {all_channels[i]["channel_title"] for i in ranked}

    base_top10 = _top10_names(base)
    return {
        "eligible_channels_pool": len(all_channels),
        "default_formula": "(z_er + z_pos - z_dr) / 3  [Equal-Weighted Standardized Z-Score]",
        "spearman_vs_er_heavy_50_25_25": _spearman_rank_corr(base, er_heavy),
        "spearman_vs_pos_heavy_25_50_25": _spearman_rank_corr(base, pos_heavy),
        "spearman_vs_dr_heavy_25_25_50": _spearman_rank_corr(base, dr_heavy),
        "top10_overlap_er_heavy": f"{len(base_top10 & _top10_names(er_heavy))}/10",
        "top10_overlap_pos_heavy": f"{len(base_top10 & _top10_names(pos_heavy))}/10",
        "top10_overlap_dr_heavy": f"{len(base_top10 & _top10_names(dr_heavy))}/10",
    }


def compute_pipeline_1_threshold_sensitivity(
    db: Database,
    collection_name: str = "sentiment_vs_engagement",
) -> dict[str, Any]:
    """Check how Pipeline 1 pool size & Top 10 change across DR cutoffs (3%, 5%, 7%, 10%)."""
    results_by_dr: dict[str, Any] = {}
    top10_by_dr: dict[float, set[str]] = {}
    for dr_cut in (3.0, 5.0, 7.0, 10.0):
        rows = run_pipeline_1_brand_safe_channels(
            db,
            return_all_eligible=True,
            max_dislike_ratio=dr_cut,
            collection_name=collection_name,
        )
        top10 = [r["channel_title"] for r in rows[:10]]
        top10_by_dr[dr_cut] = set(top10)
        results_by_dr[f"dr_lte_{int(dr_cut)}pct"] = {
            "eligible_channels": len(rows),
            "top10_channels": top10,
        }
    base = top10_by_dr[5.0]
    for dr_cut in (3.0, 7.0, 10.0):
        key = f"dr_lte_{int(dr_cut)}pct"
        denom = max(1, min(10, len(base))) if base else 10
        results_by_dr[key]["overlap_vs_5pct"] = f"{len(base & top10_by_dr[dr_cut])}/{denom}"
        results_by_dr[key]["added_vs_5pct"] = sorted(top10_by_dr[dr_cut] - base)
        results_by_dr[key]["dropped_vs_5pct"] = sorted(base - top10_by_dr[dr_cut])
    return results_by_dr


def run_pipeline_2_brand_safety_risks(
    db: Database,
    collection_name: str = "sentiment_vs_engagement",
) -> list[dict[str, Any]]:
    """Marketing Pipeline 2: Audience Backlash & Controversy Early-Warning Signals."""
    pipeline = [
        {
            "$match": {
                "views": {"$gte": 100_000},
                "analyzed_comments": {"$gte": 100},
                "$or": [
                    {"dislike_ratio": {"$gte": 15.0}},
                    {"negative_pct": {"$gte": 30.0}},
                ],
            }
        },
        {
            "$addFields": {
                "controversy_index": {
                    "$round": [
                        {
                            "$add": [
                                {"$multiply": ["$dislike_ratio", 0.5]},
                                {"$multiply": ["$negative_pct", 0.5]},
                            ]
                        },
                        2,
                    ]
                },
                "alert_tier": {
                    "$cond": {
                        "if": {
                            "$or": [
                                {"$gte": ["$dislike_ratio", 30.0]},
                                {"$gte": ["$negative_pct", 40.0]},
                            ]
                        },
                        "then": "REVIEW_PRIORITY_1",
                        "else": "REVIEW_PRIORITY_2",
                    }
                },
            }
        },
        {
            "$project": {
                "_id": 0,
                "video_id": 1,
                "title": 1,
                "channel_title": 1,
                "category_name": 1,
                "views": 1,
                "engagement_rate": {"$round": ["$engagement_rate", 2]},
                "dislike_ratio": {"$round": ["$dislike_ratio", 2]},
                "negative_pct": 1,
                "positive_pct": 1,
                "avg_sentiment_score": 1,
                "analyzed_comments": 1,
                "controversy_index": 1,
                "alert_tier": 1,
            }
        },
        {"$sort": {"controversy_index": -1, "views": -1}},
        {"$limit": 10},
    ]
    return list(db[collection_name].aggregate(pipeline))


def run_step_05(
    aggregated_dir: Path = AGGREGATED_DIR,
    run_id: str | None = None,
    bundle_fingerprint: str | None = None,
    query_output_path: Path = MARKETING_QUERY_OUTPUT_PATH,
    mongo_uri: str = MONGO_URI,
    mongo_db_name: str = MONGO_DB_NAME,
) -> dict[str, Any]:
    """Execute zero-downtime staging upload, query verification, and atomic promotion."""
    safe_run_id = _sanitize_run_id(run_id)
    t0 = time.perf_counter()

    print("=" * 78)
    print("STEP 5: ZERO-DOWNTIME MONGODB SERVING & MARKETING AGGREGATION PIPELINES")
    print("=" * 78)
    print(f"Target URI : {mask_mongo_uri(mongo_uri)}")
    print(f"Database   : {mongo_db_name}")
    print(f"Run ID     : {safe_run_id}")

    client = get_mongo_client(mongo_uri)
    staging_map: dict[str, str] = {}
    promoted = False
    try:
        db = client[mongo_db_name]
        # 1. Stage all 4 collections + indexes + 100% count parity check
        staging_map, inserted_counts = stage_aggregated_to_mongodb(
            db, aggregated_dir=Path(aggregated_dir), run_id=safe_run_id
        )
        staging_sve = staging_map["sentiment_vs_engagement"]

        # 2. Run & validate Marketing Pipelines on staging BEFORE touching active release
        all_eligible_channels = run_pipeline_1_brand_safe_channels(
            db, return_all_eligible=True, collection_name=staging_sve
        )
        top_channels = all_eligible_channels[:10]
        p1_sensitivity = compute_pipeline_1_weight_sensitivity(all_eligible_channels)
        p1_dr_sensitivity = compute_pipeline_1_threshold_sensitivity(
            db, collection_name=staging_sve
        )
        risk_videos = run_pipeline_2_brand_safety_risks(db, collection_name=staging_sve)

        # 3. Atomically promote staging -> active release & update active_release pointer
        release_doc = promote_staging_to_active(
            db=db,
            staging_map=staging_map,
            counts=inserted_counts,
            run_id=safe_run_id,
            bundle_fingerprint=bundle_fingerprint,
        )
        promoted = True

        total_docs = sum(inserted_counts.values())
        print(f"\n1. PROMOTED AGGREGATED COLLECTIONS (mode={release_doc['promotion_mode']}):")
        for col_name, count in inserted_counts.items():
            print(f"   - {col_name:<26}: {count:>5,} documents (verified 100%)")
        print(f"   Total documents served     : {total_docs:>5,}")

        print("\n2. PIPELINE 1 — PRELIMINARY CHANNEL SHORTLIST (RELATIVE EQUAL-WEIGHTED Z-SCORE):")
        print(
            f"   Eligible pool: {len(all_eligible_channels)} channels | "
            f"Weight sensitivity Spearman: "
            f"{p1_sensitivity.get('spearman_vs_er_heavy_50_25_25')} / "
            f"{p1_sensitivity.get('spearman_vs_pos_heavy_25_50_25')} / "
            f"{p1_sensitivity.get('spearman_vs_dr_heavy_25_25_50')}"
        )
        for c in top_channels[:5]:
            print(
                f"   - {c['channel_title'][:24]:<24} | {c['category_name'][:14]:<14} | "
                f"vids={c['trending_videos']:>2} | TopV={c['top_video_view_share_pct']:>5.1f}% | "
                f"ER={c['avg_engagement_rate']:>5.2f}% (±{c['std_engagement_rate']:>4.2f}) | "
                f"Z={c['screening_z_score']:>+6.3f}"
            )

        print(f"\n3. PIPELINE 2 — TOP {len(risk_videos)} AUDIENCE BACKLASH / CONTROVERSY SIGNALS:")
        for v in risk_videos[:5]:
            print(
                f"   - [{v['alert_tier']}] {v['category_name'][:16]:<16} | "
                f"DR={v['dislike_ratio']:>5.2f}% | Neg={v['negative_pct']:>5.2f}% | {v['title'][:38]}"
            )

        output_payload = {
            "database": mongo_db_name,
            "run_id": safe_run_id,
            "bundle_fingerprint": bundle_fingerprint,
            "published_at": release_doc["published_at"],
            "promotion_mode": release_doc["promotion_mode"],
            "scope_note": (
                "Preliminary screening queries on US Organic Trending data. "
                "Pipeline 1 uses an Equal-Weighted Standardized Z-Score ((z_er + z_pos - z_dr) / 3) "
                "— a relative screening metric within the candidate pool, NOT an absolute measure "
                "of influencer quality or expected marketing ROI. Includes ER spread (std/min/max), "
                "single-video view concentration (top_video_view_share_pct), weight sensitivity, "
                "and DR cutoff sensitivity (3%/5%/7%/10%). Pipeline 2 flags audience dissatisfaction "
                "(DR) and comment negativity (controversy) as supplementary early-warning signals — "
                "NOT direct Brand Safety verdicts; manual review is required to verify target of "
                "sentiment (creator vs. product vs. topic) and brand fit."
            ),
            "collections_uploaded": inserted_counts,
            "total_documents_served": total_docs,
            "pipeline_1_sensitivity_check": p1_sensitivity,
            "pipeline_1_dr_threshold_sensitivity": p1_dr_sensitivity,
            "pipeline_1_brand_safe_channels": top_channels,
            "pipeline_2_brand_safety_risks": risk_videos,
        }
        query_out = Path(query_output_path)
        query_out.parent.mkdir(parents=True, exist_ok=True)
        query_out.write_text(
            json.dumps(output_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        elapsed = time.perf_counter() - t0
        print(f"\nSaved Marketing query results to: {query_out}")
        print(f"Completed Step 5 in {elapsed:.2f}s.")
        return {
            "run_id": safe_run_id,
            "promotion_mode": release_doc["promotion_mode"],
            "published_at": release_doc["published_at"],
            "collections_uploaded": inserted_counts,
            "total_documents_served": total_docs,
            "elapsed_sec": round(elapsed, 2),
        }
    except Exception:
        if staging_map and not promoted:
            cleanup_staging_collections(client[mongo_db_name], staging_map)
        raise
    finally:
        client.close()


def main() -> None:
    """Standalone entry point for Step 5 MongoDB serving."""
    ensure_directories()
    run_step_05(aggregated_dir=AGGREGATED_DIR, query_output_path=MARKETING_QUERY_OUTPUT_PATH)


if __name__ == "__main__":
    main()
