"""Step 1: Strict Input Bundle Validation Gatekeeper & PySpark raw data ingestion.

Provides:
1. ``validate_input_bundle()`` — the SINGLE gatekeeper used across CLI, Watchdog,
   and Streamlit Web App to validate the 3-file atomic bundle (``USvideos.csv``,
   ``UScomments.csv``, ``US_category_id.json``) in pure Python without starting PySpark.
2. Reusable PySpark raw loaders (``load_raw_videos``, ``load_raw_comments``,
   ``load_raw_categories``, ``load_raw_data``) accepting an explicit ``input_dir``
   for both staging and default ``data/raw/`` execution.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    FILE_STABILITY_INTERVAL_SEC,
    FILE_STABILITY_POLLS,
    MAX_MTIME_DIFF_SECONDS,
    MIN_NUMERIC_VALIDITY_RATE,
    MIN_VIDEO_ID_OVERLAP_RATE,
    RAW_DIR,
    REQUIRED_RAW_FILES,
    STRICT_CATEGORY_MATCH,
    STRICT_MTIME_CHECK,
    create_spark_session,
)

# Increase csv field size limit safely for long comment / tag fields
try:
    csv.field_size_limit(min(sys.maxsize, 10_000_000))
except OverflowError:
    csv.field_size_limit(2_147_483_647)

# Required schema specifications
VIDEOS_BASE_REQUIRED_COLS: set[str] = {
    "video_id",
    "title",
    "channel_title",
    "category_id",
    "views",
    "likes",
    "dislikes",
    "comment_total",
}
VIDEOS_DATE_COL_OPTIONS: set[str] = {"date", "trending_date"}
VIDEOS_NUMERIC_COLS: tuple[str, ...] = (
    "category_id",
    "views",
    "likes",
    "dislikes",
    "comment_total",
)

COMMENTS_REQUIRED_COLS: set[str] = {
    "video_id",
    "comment_text",
    "likes",
    "replies",
}
COMMENTS_NUMERIC_COLS: tuple[str, ...] = ("likes", "replies")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_int_strict(value: Any) -> tuple[bool, bool, int | None]:
    """Parse an integer-like field.

    Returns ``(is_valid, is_empty, parsed_int)`` distinguishing empty/null vs non-numeric.
    """
    if value is None:
        return False, True, None
    text = str(value).strip()
    if text == "" or text.lower() in {"null", "none", "nan"}:
        return False, True, None
    try:
        return True, False, int(text)
    except ValueError:
        try:
            fval = float(text)
            if fval.is_integer():
                return True, False, int(fval)
        except ValueError:
            pass
        return False, False, None


def compute_bundle_fingerprint(input_dir: Path) -> str:
    """Compute a deterministic combined SHA-256 over the 3 canonical raw files."""
    hasher = hashlib.sha256()
    for fname in REQUIRED_RAW_FILES:
        fpath = input_dir / fname
        hasher.update(fname.encode("utf-8"))
        hasher.update(b"\x00")
        with fpath.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                hasher.update(chunk)
        hasher.update(b"\x00")
    return hasher.hexdigest()


def _init_numeric_stats(cols: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    return {
        c: {
            "total_rows": 0,
            "valid_count": 0,
            "empty_or_null_count": 0,
            "non_numeric_count": 0,
            "error_count": 0,
            "validity_rate": 1.0,
            "error_rate": 0.0,
        }
        for c in cols
    }


def _finalize_numeric_stats(
    stats: dict[str, dict[str, Any]],
    total_rows: int,
    file_label: str,
    min_validity_rate: float,
    errors: list[str],
    warnings: list[str],
) -> None:
    """Finalize per-column validity ratios and append threshold errors/warnings."""
    for col, st in stats.items():
        st["total_rows"] = total_rows
        st["error_count"] = st["empty_or_null_count"] + st["non_numeric_count"]
        if total_rows > 0:
            st["validity_rate"] = round(st["valid_count"] / total_rows, 6)
            st["error_rate"] = round(st["error_count"] / total_rows, 6)
        else:
            st["validity_rate"] = 0.0
            st["error_rate"] = 1.0

        if st["validity_rate"] < min_validity_rate:
            errors.append(
                f"[{file_label}] Column '{col}' numeric validity {st['validity_rate']*100:.2f}% "
                f"< required {min_validity_rate*100:.2f}% "
                f"(empty/null={st['empty_or_null_count']:,}, non-numeric={st['non_numeric_count']:,}, total={total_rows:,})."
            )
        elif st["error_count"] > 0:
            warnings.append(
                f"[{file_label}] Column '{col}' has {st['error_count']:,} invalid numeric row(s) "
                f"({st['error_rate']*100:.4f}% — empty/null={st['empty_or_null_count']:,}, "
                f"non-numeric={st['non_numeric_count']:,}); within threshold and will be filtered in Step 2."
            )


def _open_csv_stream(path: Path) -> tuple[Any, str]:
    """Open CSV file as UTF-8 (BOM-safe), checking encoding readability."""
    fh = path.open("r", encoding="utf-8-sig", newline="")
    return fh, "utf-8-sig"


def _iter_nul_safe_lines(fh: Any, nul_counter: list[int]) -> Any:
    """Stream lines without loading the file into RAM, stripping NUL bytes in-memory only."""
    for line in fh:
        if "\x00" in line:
            nul_counter[0] += 1
            yield line.replace("\x00", "")
        else:
            yield line


def validate_input_bundle(
    input_dir: Path | str = RAW_DIR,
    *,
    min_numeric_validity_rate: float = MIN_NUMERIC_VALIDITY_RATE,
    min_overlap_rate: float = MIN_VIDEO_ID_OVERLAP_RATE,
    max_mtime_diff_seconds: float = MAX_MTIME_DIFF_SECONDS,
    strict_mtime: bool = STRICT_MTIME_CHECK,
    strict_category_match: bool = STRICT_CATEGORY_MATCH,
    stability_polls: int = FILE_STABILITY_POLLS,
    stability_interval_sec: float = FILE_STABILITY_INTERVAL_SEC,
) -> dict[str, Any]:
    """Single Gatekeeper validating the 3-file atomic YouTube input bundle.

    Performs 3 sequential layers without launching PySpark:
      - Layer 1: Presence of exact 3 files, non-zero readable files, multi-poll stability.
      - Layer 2: Streaming CSV/JSON syntax, required schema, non-empty video_id, per-column numeric validity.
      - Layer 3: Cross-file distinct video_id overlap, mtime consistency, and category_id consistency.
    """
    input_path = Path(input_dir)
    validated_at = _utc_now_iso()
    errors: list[str] = []
    warnings: list[str] = []
    file_checks: dict[str, dict[str, Any]] = {}
    metrics: dict[str, Any] = {
        "distinct_video_ids": 0,
        "distinct_comment_video_ids": 0,
        "matched_video_ids": 0,
        "overlap_rate": 0.0,
        "min_overlap_rate": min_overlap_rate,
        "mtime_diff_seconds": None,
        "mtimes": {},
        "unmatched_category_ids": [],
        "unmatched_category_video_rows": 0,
    }

    def _build_report(status: str, fingerprint: str | None = None) -> dict[str, Any]:
        return {
            "is_valid": status == "VALID",
            "status": status,
            "bundle_fingerprint": fingerprint,
            "errors": errors,
            "warnings": warnings,
            "file_checks": file_checks,
            "metrics": metrics,
            "validated_at": validated_at,
        }

    # ------------------------------------------------------------------
    # LAYER 1: File Presence, Readability, Size > 0 & Stability Polling
    # ------------------------------------------------------------------
    missing_files: list[str] = []
    for fname in REQUIRED_RAW_FILES:
        fpath = input_path / fname
        exists = fpath.is_file()
        size_bytes = fpath.stat().st_size if exists else 0
        file_checks[fname] = {
            "exists": exists,
            "size_bytes": size_bytes,
            "readable": False,
            "encoding": None,
            "row_count": 0,
            "syntax_ok": False,
            "missing_columns": [],
            "column_stats": {},
        }
        if not exists:
            missing_files.append(fname)

    if missing_files:
        errors.append(
            f"Incomplete input bundle in '{input_path}': missing required file(s): {', '.join(missing_files)}."
        )
        return _build_report("INCOMPLETE", fingerprint=None)

    # Check non-zero size & basic readability
    for fname in REQUIRED_RAW_FILES:
        fpath = input_path / fname
        if file_checks[fname]["size_bytes"] <= 0:
            errors.append(f"[{fname}] File is empty (0 bytes).")
            continue
        try:
            with fpath.open("rb") as fh:
                fh.read(64)
            file_checks[fname]["readable"] = True
        except OSError as exc:
            errors.append(f"[{fname}] File is not readable: {exc}")

    if errors:
        return _build_report("INVALID", fingerprint=None)

    # Multi-poll file size stability check (detect in-progress copy/upload)
    polls = max(1, int(stability_polls))
    prev_sizes = {fname: (input_path / fname).stat().st_size for fname in REQUIRED_RAW_FILES}
    for _ in range(polls - 1):
        time.sleep(max(0.0, float(stability_interval_sec)))
        curr_sizes = {fname: (input_path / fname).stat().st_size for fname in REQUIRED_RAW_FILES}
        changed = [f for f in REQUIRED_RAW_FILES if curr_sizes[f] != prev_sizes[f]]
        if changed:
            warnings.append(
                f"File(s) still changing size (copy/write in progress): {', '.join(changed)}."
            )
            for f in REQUIRED_RAW_FILES:
                file_checks[f]["size_bytes"] = curr_sizes[f]
            return _build_report("WAITING", fingerprint=None)
        prev_sizes = curr_sizes

    for f in REQUIRED_RAW_FILES:
        file_checks[f]["size_bytes"] = prev_sizes[f]
        metrics["mtimes"][f] = (input_path / f).stat().st_mtime

    # All 3 files exist, are non-empty, readable, and stable -> compute SHA-256 fingerprint
    bundle_fingerprint = compute_bundle_fingerprint(input_path)

    # ------------------------------------------------------------------
    # LAYER 2A: Parse & Validate US_category_id.json
    # ------------------------------------------------------------------
    valid_category_ids: set[int] = set()
    cat_path = input_path / "US_category_id.json"
    try:
        raw_text = cat_path.read_text(encoding="utf-8-sig")
        file_checks["US_category_id.json"]["encoding"] = "utf-8-sig"
        cat_data = json.loads(raw_text)
        file_checks["US_category_id.json"]["syntax_ok"] = True
    except UnicodeDecodeError as exc:
        errors.append(f"[US_category_id.json] Encoding error (expected UTF-8): {exc}")
        cat_data = None
    except json.JSONDecodeError as exc:
        errors.append(f"[US_category_id.json] JSON syntax error: {exc}")
        cat_data = None

    if cat_data is not None:
        if not isinstance(cat_data, dict) or "items" not in cat_data or not isinstance(cat_data["items"], list):
            errors.append("[US_category_id.json] Root JSON must be an object containing list key 'items'.")
        elif len(cat_data["items"]) == 0:
            errors.append("[US_category_id.json] Key 'items' is empty; expected YouTube category entries.")
        else:
            invalid_items = 0
            for item in cat_data["items"]:
                if not isinstance(item, dict):
                    invalid_items += 1
                    continue
                ok_id, _, parsed_id = _parse_int_strict(item.get("id"))
                snippet = item.get("snippet")
                title = snippet.get("title") if isinstance(snippet, dict) else None
                if ok_id and parsed_id is not None and isinstance(title, str) and title.strip():
                    valid_category_ids.add(parsed_id)
                else:
                    invalid_items += 1
            file_checks["US_category_id.json"]["row_count"] = len(cat_data["items"])
            if not valid_category_ids:
                errors.append("[US_category_id.json] No valid items with integer 'id' and 'snippet.title' found.")
            elif invalid_items > 0:
                warnings.append(
                    f"[US_category_id.json] {invalid_items} malformed item(s) missing 'id' or 'snippet.title'."
                )

    # ------------------------------------------------------------------
    # LAYER 2B: Streaming Parse & Validate USvideos.csv
    # ------------------------------------------------------------------
    distinct_video_ids: set[str] = set()
    video_category_rows: dict[int, int] = {}
    vid_path = input_path / "USvideos.csv"
    vid_num_stats = _init_numeric_stats(VIDEOS_NUMERIC_COLS)
    vid_empty_id_count = 0
    vid_row_count = 0

    vid_nul_lines = [0]
    try:
        fh, enc = _open_csv_stream(vid_path)
        file_checks["USvideos.csv"]["encoding"] = enc
        with fh:
            reader = csv.DictReader(_iter_nul_safe_lines(fh, vid_nul_lines), doublequote=True, escapechar="\\")
            headers = [h.strip() for h in (reader.fieldnames or []) if h is not None]
            header_set = set(headers)
            missing_base = sorted(VIDEOS_BASE_REQUIRED_COLS - header_set)
            has_date_col = bool(VIDEOS_DATE_COL_OPTIONS & header_set)
            if missing_base:
                file_checks["USvideos.csv"]["missing_columns"].extend(missing_base)
                errors.append(f"[USvideos.csv] Missing required column(s): {', '.join(missing_base)}.")
            if not has_date_col:
                file_checks["USvideos.csv"]["missing_columns"].append("date|trending_date")
                errors.append("[USvideos.csv] Missing required date column ('date' or 'trending_date').")

            if not missing_base and has_date_col:
                for row in reader:
                    vid_row_count += 1
                    vid = (row.get("video_id") or "").strip()
                    if not vid:
                        vid_empty_id_count += 1
                    else:
                        distinct_video_ids.add(vid)

                    for col in VIDEOS_NUMERIC_COLS:
                        ok, is_empty, val = _parse_int_strict(row.get(col))
                        if ok:
                            vid_num_stats[col]["valid_count"] += 1
                            if col == "category_id" and val is not None:
                                video_category_rows[val] = video_category_rows.get(val, 0) + 1
                        elif is_empty:
                            vid_num_stats[col]["empty_or_null_count"] += 1
                        else:
                            vid_num_stats[col]["non_numeric_count"] += 1
                file_checks["USvideos.csv"]["syntax_ok"] = True
                file_checks["USvideos.csv"]["row_count"] = vid_row_count
                file_checks["USvideos.csv"]["column_stats"] = vid_num_stats
                file_checks["USvideos.csv"]["empty_video_id_count"] = vid_empty_id_count
                file_checks["USvideos.csv"]["nul_byte_lines"] = vid_nul_lines[0]
                if vid_nul_lines[0] > 0:
                    warnings.append(
                        f"[USvideos.csv] {vid_nul_lines[0]:,} line(s) contained NUL (\\x00) bytes; stripped in-memory during streaming check (raw file untouched)."
                    )

                if vid_row_count == 0 or len(distinct_video_ids) == 0:
                    errors.append("[USvideos.csv] Contains 0 valid video rows.")
                else:
                    vid_id_rate = (vid_row_count - vid_empty_id_count) / vid_row_count
                    if vid_id_rate < min_numeric_validity_rate:
                        errors.append(
                            f"[USvideos.csv] Non-empty video_id rate {vid_id_rate*100:.2f}% "
                            f"< required {min_numeric_validity_rate*100:.2f}% (empty={vid_empty_id_count:,})."
                        )
                    elif vid_empty_id_count > 0:
                        warnings.append(f"[USvideos.csv] {vid_empty_id_count:,} row(s) have empty video_id.")
                    _finalize_numeric_stats(
                        vid_num_stats,
                        vid_row_count,
                        "USvideos.csv",
                        min_numeric_validity_rate,
                        errors,
                        warnings,
                    )
    except UnicodeDecodeError as exc:
        errors.append(f"[USvideos.csv] Encoding error (expected UTF-8): {exc}")
    except csv.Error as exc:
        errors.append(f"[USvideos.csv] CSV syntax error: {exc}")

    # ------------------------------------------------------------------
    # LAYER 2C: Streaming Parse & Validate UScomments.csv (~70MB safe)
    # ------------------------------------------------------------------
    distinct_comment_video_ids: set[str] = set()
    cmt_path = input_path / "UScomments.csv"
    cmt_num_stats = _init_numeric_stats(COMMENTS_NUMERIC_COLS)
    cmt_empty_id_count = 0
    cmt_row_count = 0

    cmt_nul_lines = [0]
    try:
        fh, enc = _open_csv_stream(cmt_path)
        file_checks["UScomments.csv"]["encoding"] = enc
        with fh:
            reader = csv.DictReader(_iter_nul_safe_lines(fh, cmt_nul_lines), doublequote=True, escapechar="\\")
            headers = [h.strip() for h in (reader.fieldnames or []) if h is not None]
            header_set = set(headers)
            missing_cmt = sorted(COMMENTS_REQUIRED_COLS - header_set)
            if missing_cmt:
                file_checks["UScomments.csv"]["missing_columns"].extend(missing_cmt)
                errors.append(f"[UScomments.csv] Missing required column(s): {', '.join(missing_cmt)}.")
            else:
                for row in reader:
                    cmt_row_count += 1
                    vid = (row.get("video_id") or "").strip()
                    if not vid:
                        cmt_empty_id_count += 1
                    else:
                        distinct_comment_video_ids.add(vid)

                    for col in COMMENTS_NUMERIC_COLS:
                        ok, is_empty, _ = _parse_int_strict(row.get(col))
                        if ok:
                            cmt_num_stats[col]["valid_count"] += 1
                        elif is_empty:
                            cmt_num_stats[col]["empty_or_null_count"] += 1
                        else:
                            cmt_num_stats[col]["non_numeric_count"] += 1
                file_checks["UScomments.csv"]["syntax_ok"] = True
                file_checks["UScomments.csv"]["row_count"] = cmt_row_count
                file_checks["UScomments.csv"]["column_stats"] = cmt_num_stats
                file_checks["UScomments.csv"]["empty_video_id_count"] = cmt_empty_id_count
                file_checks["UScomments.csv"]["nul_byte_lines"] = cmt_nul_lines[0]
                if cmt_nul_lines[0] > 0:
                    warnings.append(
                        f"[UScomments.csv] {cmt_nul_lines[0]:,} line(s) contained NUL (\\x00) bytes; stripped in-memory during streaming check (raw file untouched)."
                    )

                if cmt_row_count == 0 or len(distinct_comment_video_ids) == 0:
                    errors.append("[UScomments.csv] Contains 0 valid comment video_id rows.")
                else:
                    cmt_id_rate = (cmt_row_count - cmt_empty_id_count) / cmt_row_count
                    if cmt_id_rate < min_numeric_validity_rate:
                        errors.append(
                            f"[UScomments.csv] Non-empty video_id rate {cmt_id_rate*100:.2f}% "
                            f"< required {min_numeric_validity_rate*100:.2f}% (empty={cmt_empty_id_count:,})."
                        )
                    elif cmt_empty_id_count > 0:
                        warnings.append(f"[UScomments.csv] {cmt_empty_id_count:,} row(s) have empty video_id.")
                    _finalize_numeric_stats(
                        cmt_num_stats,
                        cmt_row_count,
                        "UScomments.csv",
                        min_numeric_validity_rate,
                        errors,
                        warnings,
                    )
    except UnicodeDecodeError as exc:
        errors.append(f"[UScomments.csv] Encoding error (expected UTF-8): {exc}")
    except csv.Error as exc:
        errors.append(f"[UScomments.csv] CSV syntax error: {exc}")

    # ------------------------------------------------------------------
    # LAYER 3: Cross-file Consistency (Overlap, Mtime, Category)
    # ------------------------------------------------------------------
    # 3A. Distinct video_id overlap
    matched_ids = distinct_comment_video_ids & distinct_video_ids
    overlap_rate = (
        (len(matched_ids) / len(distinct_comment_video_ids)) * 100.0
        if distinct_comment_video_ids
        else 0.0
    )
    metrics["distinct_video_ids"] = len(distinct_video_ids)
    metrics["distinct_comment_video_ids"] = len(distinct_comment_video_ids)
    metrics["matched_video_ids"] = len(matched_ids)
    metrics["overlap_rate"] = round(overlap_rate, 2)

    if len(distinct_comment_video_ids) == 0:
        if not any("UScomments.csv" in e and "0 valid" in e for e in errors):
            errors.append("Cross-file check failed: distinct comment video_id set is empty.")
    elif overlap_rate < min_overlap_rate:
        errors.append(
            f"Cross-file video_id overlap {overlap_rate:.2f}% < required {min_overlap_rate:.2f}% "
            f"(matched={len(matched_ids):,} / comment_ids={len(distinct_comment_video_ids):,}, "
            f"video_ids={len(distinct_video_ids):,}). Files likely belong to different datasets."
        )

    # 3B. Timestamp (mtime) consistency between USvideos.csv and UScomments.csv
    mtime_videos = metrics["mtimes"].get("USvideos.csv")
    mtime_comments = metrics["mtimes"].get("UScomments.csv")
    if mtime_videos is not None and mtime_comments is not None:
        mtime_diff = round(abs(mtime_videos - mtime_comments), 2)
        metrics["mtime_diff_seconds"] = mtime_diff
        if mtime_diff > max_mtime_diff_seconds:
            msg = (
                f"Timestamp gap between USvideos.csv and UScomments.csv is {mtime_diff:.1f}s "
                f"(threshold={max_mtime_diff_seconds:.0f}s). Verify both files belong to the same snapshot."
            )
            if strict_mtime:
                errors.append(msg)
            else:
                warnings.append(msg)

    # 3C. Category ID consistency (USvideos.csv vs US_category_id.json)
    if video_category_rows and valid_category_ids:
        unmatched_cats = sorted(set(video_category_rows.keys()) - valid_category_ids)
        unmatched_rows = sum(video_category_rows[c] for c in unmatched_cats)
        metrics["unmatched_category_ids"] = unmatched_cats
        metrics["unmatched_category_video_rows"] = unmatched_rows
        if unmatched_cats:
            msg = (
                f"Category mismatch: {len(unmatched_cats)} category_id(s) {unmatched_cats} "
                f"({unmatched_rows:,} video rows) not found in US_category_id.json."
            )
            if strict_category_match:
                errors.append(msg)
            else:
                warnings.append(msg)

    status = "VALID" if not errors else "INVALID"
    return _build_report(status, fingerprint=bundle_fingerprint)


# ===========================================================================
# PySpark Raw Loaders (Step 1)
# ===========================================================================
def _validate_raw_files(input_dir: Path = RAW_DIR) -> None:
    """Verify that all required Kaggle raw input files exist in ``input_dir``."""
    missing = [
        str(input_dir / fname)
        for fname in REQUIRED_RAW_FILES
        if not (input_dir / fname).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing required raw data files in {input_dir}:\n  - "
            + "\n  - ".join(missing)
        )


def load_raw_videos(spark: Any, input_dir: Path = RAW_DIR) -> Any:
    """Load USvideos.csv with header, UTF-8 encoding, and inferred schema."""
    return (
        spark.read.option("header", "true")
        .option("inferSchema", "true")
        .option("multiLine", "true")
        .option("quote", '"')
        .option("escape", '"')
        .option("encoding", "UTF-8")
        .csv(str(Path(input_dir) / "USvideos.csv"))
    )


def load_raw_comments(spark: Any, input_dir: Path = RAW_DIR) -> Any:
    """Load UScomments.csv with multiLine=True and escape='"' to avoid broken rows."""
    return (
        spark.read.option("header", "true")
        .option("inferSchema", "true")
        .option("multiLine", "true")
        .option("quote", '"')
        .option("escape", '"')
        .option("encoding", "UTF-8")
        .csv(str(Path(input_dir) / "UScomments.csv"))
    )


def load_raw_categories(spark: Any, input_dir: Path = RAW_DIR) -> Any:
    """Load US_category_id.json and flatten items into (category_id, category_name)."""
    from pyspark.sql import functions as F

    raw_json_df = spark.read.option("multiLine", "true").json(
        str(Path(input_dir) / "US_category_id.json")
    )
    return raw_json_df.select(F.explode(F.col("items")).alias("item")).select(
        F.col("item.id").cast("int").alias("category_id"),
        F.col("item.snippet.title").alias("category_name"),
    )


def load_raw_data(spark: Any, input_dir: Path = RAW_DIR) -> tuple[Any, Any, Any]:
    """Load all raw datasets from ``input_dir`` and return (videos_df, comments_df, categories_df)."""
    input_path = Path(input_dir)
    _validate_raw_files(input_path)
    videos_df = load_raw_videos(spark, input_path)
    comments_df = load_raw_comments(spark, input_path)
    categories_df = load_raw_categories(spark, input_path)
    return videos_df, comments_df, categories_df


def _null_counts(df: Any) -> dict[str, int]:
    """Return null count per column in a single Spark aggregation pass."""
    from pyspark.sql import functions as F

    exprs = [
        F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
        for c in df.columns
    ]
    row = df.agg(*exprs).collect()[0]
    return {c: int(row[c] or 0) for c in df.columns}


def inspect_raw_data(
    videos_df: Any,
    comments_df: Any,
    categories_df: Any,
) -> dict[str, Any]:
    """Print schema, null counts, deduplication profile, and video_id match rates."""
    from pyspark.sql import functions as F

    videos_count = videos_df.count()
    comments_count = comments_df.count()
    categories_count = categories_df.count()

    print("=" * 72)
    print("1. RAW DATASET SUMMARY")
    print("=" * 72)
    print(f"USvideos.csv         : {videos_count:,} rows | {len(videos_df.columns)} cols")
    print(f"UScomments.csv       : {comments_count:,} rows | {len(comments_df.columns)} cols")
    print(f"US_category_id.json  : {categories_count:,} categories | {len(categories_df.columns)} cols")

    print("\n--- Schema: USvideos ---")
    videos_df.printSchema()

    print("--- Schema: UScomments ---")
    comments_df.printSchema()

    print("--- Schema: US_category_id (flattened) ---")
    categories_df.printSchema()

    print("=" * 72)
    print("2. NULL VALUE CHECK")
    print("=" * 72)
    videos_nulls = _null_counts(videos_df)
    comments_nulls = _null_counts(comments_df)
    print("USvideos nulls  :", videos_nulls)
    print("UScomments nulls:", comments_nulls)

    print("\n" + "=" * 72)
    print("3. DUPLICATE & VIDEO_ID JOIN-KEY MATCH REPORT")
    print("=" * 72)
    video_ids_df = (
        videos_df.select("video_id")
        .filter(F.col("video_id").isNotNull())
        .distinct()
    )
    comment_ids_df = (
        comments_df.select("video_id")
        .filter(F.col("video_id").isNotNull())
        .distinct()
    )

    distinct_video_ids = video_ids_df.count()
    distinct_comment_video_ids = comment_ids_df.count()
    matched_distinct_ids = video_ids_df.join(
        comment_ids_df, on="video_id", how="inner"
    ).count()
    matched_comment_rows = comments_df.join(
        video_ids_df, on="video_id", how="left_semi"
    ).count()

    duplicate_video_rows = videos_count - distinct_video_ids
    pct_videos_with_comments = (
        (matched_distinct_ids / distinct_video_ids) * 100
        if distinct_video_ids
        else 0.0
    )
    pct_comment_ids_in_videos = (
        (matched_distinct_ids / distinct_comment_video_ids) * 100
        if distinct_comment_video_ids
        else 0.0
    )
    pct_comment_rows_matched = (
        (matched_comment_rows / comments_count) * 100
        if comments_count
        else 0.0
    )

    print(f"USvideos total rows              : {videos_count:,}")
    print(f"USvideos distinct video_id       : {distinct_video_ids:,}")
    print(
        f"USvideos duplicate video_id rows : {duplicate_video_rows:,} "
        f"({(duplicate_video_rows / videos_count * 100) if videos_count else 0.0:.2f}%)"
    )
    print(f"UScomments distinct video_id     : {distinct_comment_video_ids:,}")
    print(f"Matched distinct video_id        : {matched_distinct_ids:,}")
    print(f"Videos having >= 1 comment       : {pct_videos_with_comments:.2f}% ({matched_distinct_ids:,}/{distinct_video_ids:,})")
    print(f"Comment video_ids in Videos      : {pct_comment_ids_in_videos:.2f}% ({matched_distinct_ids:,}/{distinct_comment_video_ids:,})")
    print(f"Comment rows matching Videos     : {pct_comment_rows_matched:.2f}% ({matched_comment_rows:,}/{comments_count:,})")

    non_numeric_likes = comments_df.filter(
        F.col("likes").isNotNull() & F.col("likes").cast("long").isNull()
    ).count()
    non_numeric_replies = comments_df.filter(
        F.col("replies").isNotNull() & F.col("replies").cast("long").isNull()
    ).count()
    print(f"UScomments non-numeric likes     : {non_numeric_likes:,}")
    print(f"UScomments non-numeric replies   : {non_numeric_replies:,}")

    return {
        "videos_count": videos_count,
        "comments_count": comments_count,
        "categories_count": categories_count,
        "distinct_video_ids": distinct_video_ids,
        "duplicate_video_rows": duplicate_video_rows,
        "distinct_comment_video_ids": distinct_comment_video_ids,
        "matched_distinct_ids": matched_distinct_ids,
        "matched_comment_rows": matched_comment_rows,
        "pct_videos_with_comments": round(pct_videos_with_comments, 2),
        "pct_comment_ids_in_videos": round(pct_comment_ids_in_videos, 2),
        "pct_comment_rows_matched": round(pct_comment_rows_matched, 2),
        "non_numeric_likes": non_numeric_likes,
        "non_numeric_replies": non_numeric_replies,
        "videos_nulls": videos_nulls,
        "comments_nulls": comments_nulls,
    }


def run_step_01(spark: Any, input_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Run Step 1 ingestion & inspection inside an existing SparkSession."""
    videos_df, comments_df, categories_df = load_raw_data(spark, input_dir=input_dir)
    return inspect_raw_data(videos_df, comments_df, categories_df)


def main() -> None:
    """Entry point for running Step 1 raw data ingestion and inspection."""
    report = validate_input_bundle(RAW_DIR, stability_polls=1)
    print(f"Validation Gate: status={report['status']} | overlap={report['metrics']['overlap_rate']}%")
    if not report["is_valid"]:
        raise RuntimeError(f"Input bundle validation failed: {report['errors']}")

    spark = create_spark_session(app_name="Step01_DataIngestion")
    try:
        run_step_01(spark, input_dir=RAW_DIR)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
