"""End-to-End Automated Pipeline Orchestrator (Single SparkSession + Atomic Publish).

Execution flow:
  Atomic Lock -> Validation Gate (Single Gatekeeper) -> Fingerprint Check ->
  Staging Workspace (data/staging/<run_id>/) ->
    1 SparkSession: Step 01 (Ingestion) -> Step 02 (Cleaning) -> Step 03 (Analytics/NLP) ->
  Step 05 (Zero-Downtime MongoDB Serving) ->
  Backup data/raw/ -> Atomic File Publication -> Update .last_processed_manifest.json ->
  [Optional] Visualization Notebook (--with-viz)

Skips ``04_benchmark.py`` by design. On any failure before final publication,
cleans up staging and preserves all active raw/processed/aggregated files and
MongoDB collections intact.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    AGGREGATED_DIR,
    BACKUP_DIR,
    FILE_STABILITY_INTERVAL_SEC,
    FILE_STABILITY_POLLS,
    MANIFEST_PATH,
    MARKETING_QUERY_OUTPUT_PATH,
    PIPELINE_LOCK_PATH,
    PROCESSED_DIR,
    RAW_DIR,
    REQUIRED_RAW_FILES,
    STAGING_DIR,
    STRICT_CATEGORY_MATCH,
    STRICT_MTIME_CHECK,
    create_spark_session,
    ensure_directories,
)
from utils.lock_manager import PipelineLock, PipelineLockError

step01_mod = importlib.import_module("src.01_data_ingestion")
step02_mod = importlib.import_module("src.02_data_cleaning")
step03_mod = importlib.import_module("src.03_analytics_nlp")
step05_mod = importlib.import_module("src.05_mongodb_serving")

ProgressCallback = Callable[[str, float, str], None]


def generate_run_id() -> str:
    """Return a filesystem- and MongoDB-safe unique run identifier."""
    return f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any] | None:
    """Load the last successfully published pipeline manifest if it exists."""
    path = Path(manifest_path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def save_manifest_atomic(manifest_data: dict[str, Any], manifest_path: Path = MANIFEST_PATH) -> None:
    """Write the manifest JSON atomically using temp file + os.replace."""
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest_data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp_path), str(path))


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Copy a file to ``dst`` atomically via a temporary sibling file + os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{uuid.uuid4().hex[:6]}.tmp"
    shutil.copy2(src, tmp)
    os.replace(str(tmp), str(dst))


def _swap_directory_contents(src_dir: Path, dst_dir: Path) -> None:
    """Publish staged directory contents into ``dst_dir`` cleanly."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        target = dst_dir / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            _atomic_copy_file(item, target)


def _backup_active_raw(raw_dir: Path, backup_root: Path, run_id: str) -> Path | None:
    """Copy existing active raw files (if present) into ``data/backup/<run_id>/``."""
    existing = [raw_dir / f for f in REQUIRED_RAW_FILES if (raw_dir / f).is_file()]
    if not existing:
        return None
    backup_dir = backup_root / run_id
    backup_dir.mkdir(parents=True, exist_ok=True)
    for fpath in existing:
        shutil.copy2(fpath, backup_dir / fpath.name)
    return backup_dir


def _run_visualization_notebook() -> dict[str, Any]:
    """Execute notebooks/02_visualization.ipynb via python -m nbconvert."""
    nb_path = PROJECT_ROOT / "notebooks" / "02_visualization.ipynb"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            str(nb_path),
        ],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Visualization notebook execution failed (rc={proc.returncode}): {proc.stderr[-500:]}"
        )
    return {"notebook": str(nb_path.relative_to(PROJECT_ROOT)), "elapsed_sec": elapsed}


def run_end_to_end_pipeline(
    input_dir: Path | str = RAW_DIR,
    *,
    force: bool = False,
    with_viz: bool = False,
    run_audit: bool = False,
    skip_mongo: bool = False,
    trigger_source: str = "manual",
    run_id: str | None = None,
    progress_callback: ProgressCallback | None = None,
    lock_path: Path = PIPELINE_LOCK_PATH,
    manifest_path: Path = MANIFEST_PATH,
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    aggregated_dir: Path = AGGREGATED_DIR,
    staging_root: Path = STAGING_DIR,
    backup_root: Path = BACKUP_DIR,
    query_output_path: Path = MARKETING_QUERY_OUTPUT_PATH,
    stability_polls: int = FILE_STABILITY_POLLS,
    stability_interval_sec: float = FILE_STABILITY_INTERVAL_SEC,
    strict_mtime: bool = STRICT_MTIME_CHECK,
    strict_category_match: bool = STRICT_CATEGORY_MATCH,
    fail_after_step: str | None = None,
) -> dict[str, Any]:
    """Execute the full validated, locked, staging-to-production YouTube pipeline.

    ``fail_after_step`` is an optional fault-injection hook (e.g. ``"step02"`` or
    ``"step03"``) used by rollback integration tests (TC11) to verify zero impact
    on active raw/aggregated/MongoDB state upon mid-pipeline failure.
    """
    ensure_directories()
    active_run_id = run_id or generate_run_id()
    source_path = Path(input_dir).resolve()
    raw_path = Path(raw_dir).resolve()
    processed_path = Path(processed_dir).resolve()
    aggregated_path = Path(aggregated_dir).resolve()
    staging_base = Path(staging_root).resolve()
    backup_base = Path(backup_root).resolve()
    query_out = Path(query_output_path).resolve()

    t_start = time.perf_counter()

    def _notify(stage: str, pct: float, msg: str) -> None:
        print(f"[{active_run_id}] ({int(pct*100):>3}%) {stage}: {msg}")
        if progress_callback is not None:
            progress_callback(stage, pct, msg)

    # Check whether source_path is already a staging/raw directory created by Web App upload
    is_source_inside_staging = False
    try:
        source_path.relative_to(staging_base)
        is_source_inside_staging = True
    except ValueError:
        is_source_inside_staging = False

    staging_run_dir = (
        source_path.parent
        if is_source_inside_staging and source_path.name == "raw"
        else staging_base / active_run_id
    )
    staging_raw = staging_run_dir / "raw"
    staging_processed = staging_run_dir / "processed"
    staging_aggregated = staging_run_dir / "aggregated"
    staging_query_out = staging_run_dir / "marketing_query_results.json"

    lock = PipelineLock(
        lock_path=lock_path,
        run_id=active_run_id,
        trigger_source=trigger_source,
    )

    try:
        lock.acquire()
    except PipelineLockError as exc:
        return {
            "status": "LOCKED",
            "run_id": active_run_id,
            "error": str(exc),
            "owner_info": exc.owner_info,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        }

    try:
        # ------------------------------------------------------------------
        # 1. Single Gatekeeper Validation (Pure Python, no Spark yet)
        # ------------------------------------------------------------------
        _notify("validation", 0.05, f"Validating 3-file atomic bundle in {source_path}...")
        validation_report = step01_mod.validate_input_bundle(
            source_path,
            stability_polls=stability_polls,
            stability_interval_sec=stability_interval_sec,
            strict_mtime=strict_mtime,
            strict_category_match=strict_category_match,
        )

        if not validation_report["is_valid"]:
            _notify(
                "validation",
                1.0,
                f"Blocked by Validation Gate: status={validation_report['status']}",
            )
            if is_source_inside_staging and staging_run_dir.exists():
                shutil.rmtree(staging_run_dir, ignore_errors=True)
            return {
                "status": validation_report["status"],
                "run_id": active_run_id,
                "validation": validation_report,
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
            }

        fingerprint = validation_report["bundle_fingerprint"]

        # ------------------------------------------------------------------
        # 2. Duplicate Bundle Check against .last_processed_manifest.json
        # ------------------------------------------------------------------
        existing_manifest = load_manifest(manifest_path)
        if (
            not force
            and existing_manifest
            and existing_manifest.get("bundle_fingerprint") == fingerprint
        ):
            _notify(
                "manifest",
                1.0,
                f"Bundle fingerprint {fingerprint[:12]}... already processed (use --force to re-run).",
            )
            if is_source_inside_staging and staging_run_dir.exists():
                shutil.rmtree(staging_run_dir, ignore_errors=True)
            return {
                "status": "SKIPPED_DUPLICATE",
                "run_id": active_run_id,
                "bundle_fingerprint": fingerprint,
                "validation": validation_report,
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
            }

        # ------------------------------------------------------------------
        # 3. Prepare Isolated Staging Workspace
        # ------------------------------------------------------------------
        staging_raw.mkdir(parents=True, exist_ok=True)
        staging_processed.mkdir(parents=True, exist_ok=True)
        staging_aggregated.mkdir(parents=True, exist_ok=True)

        if source_path != staging_raw:
            for fname in REQUIRED_RAW_FILES:
                shutil.copy2(source_path / fname, staging_raw / fname)

        # ------------------------------------------------------------------
        # 4. Run Steps 01 -> 02 -> 03 inside ONE Shared SparkSession
        # ------------------------------------------------------------------
        _notify("spark_init", 0.15, "Starting single shared PySpark local[*] session...")
        spark = create_spark_session(app_name=f"YouTubePipeline_{active_run_id}")
        try:
            _notify("step01", 0.25, "Running Step 1: PySpark Raw Data Ingestion & Inspection...")
            step01_stats = step01_mod.run_step_01(spark, input_dir=staging_raw)
            if fail_after_step == "step01":
                raise RuntimeError("Injected failure after step01 for rollback verification.")

            _notify("step02", 0.45, "Running Step 2: Cleaning, Deduplication & Parquet Export (staging)...")
            step02_stats = step02_mod.run_step_02(
                spark, input_dir=staging_raw, processed_dir=staging_processed
            )
            if fail_after_step == "step02":
                raise RuntimeError("Injected failure after step02 for rollback verification.")

            _notify("step03", 0.65, "Running Step 3: KPIs, Broadcast Join & Tuned VADER NLP (staging)...")
            step03_stats = step03_mod.run_step_03(
                spark,
                processed_dir=staging_processed,
                aggregated_dir=staging_aggregated,
                run_audit=run_audit,
                export_sample=False,
            )
            if fail_after_step == "step03":
                raise RuntimeError("Injected failure after step03 for rollback verification.")
        finally:
            spark.stop()

        # ------------------------------------------------------------------
        # 5. Step 05: Zero-Downtime MongoDB Staging -> Promotion
        # ------------------------------------------------------------------
        step05_stats: dict[str, Any] | None = None
        if not skip_mongo:
            _notify("step05", 0.80, "Running Step 5: Zero-Downtime MongoDB Staging & Promotion...")
            step05_stats = step05_mod.run_step_05(
                aggregated_dir=staging_aggregated,
                run_id=active_run_id,
                bundle_fingerprint=fingerprint,
                query_output_path=staging_query_out,
            )
            if fail_after_step == "step05":
                raise RuntimeError("Injected failure after step05 for rollback verification.")
        else:
            _notify("step05", 0.80, "Skipping MongoDB serving (--skip-mongo enabled).")

        # ------------------------------------------------------------------
        # 6. Atomic Local File Publication (Backup -> Publish -> Manifest)
        # ------------------------------------------------------------------
        _notify("publish", 0.90, "Backing up previous raw bundle & publishing staged outputs...")
        backup_dir = _backup_active_raw(raw_path, backup_base, active_run_id)

        # Publish raw files if triggered from outside active raw_dir (e.g., Web App upload)
        if source_path != raw_path:
            raw_path.mkdir(parents=True, exist_ok=True)
            for fname in REQUIRED_RAW_FILES:
                _atomic_copy_file(staging_raw / fname, raw_path / fname)

        _swap_directory_contents(staging_processed, processed_path)
        _swap_directory_contents(staging_aggregated, aggregated_path)
        if staging_query_out.is_file():
            _atomic_copy_file(staging_query_out, query_out)

        published_at = datetime.now(timezone.utc).isoformat()
        manifest_payload = {
            "run_id": active_run_id,
            "bundle_fingerprint": fingerprint,
            "published_at": published_at,
            "trigger_source": trigger_source,
            "backup_dir": str(backup_dir) if backup_dir else None,
            "validation_metrics": validation_report["metrics"],
            "validation_warnings": validation_report["warnings"],
            "step01_summary": {
                "videos_count": step01_stats["videos_count"],
                "comments_count": step01_stats["comments_count"],
                "distinct_video_ids": step01_stats["distinct_video_ids"],
            },
            "step02_summary": {
                "clean_videos_count": step02_stats["clean_videos_count"],
                "clean_comments_count": step02_stats["clean_comments_count"],
                "min_date": step02_stats["min_date"],
                "max_date": step02_stats["max_date"],
            },
            "step03_summary": {
                "videos_analyzed": step03_stats["videos_analyzed"],
                "comments_scored": step03_stats["comments_scored"],
                "avg_er": step03_stats["avg_er"],
                "med_er": step03_stats["med_er"],
                "avg_dr": step03_stats["avg_dr"],
                "med_dr": step03_stats["med_dr"],
                "sentiment_distribution": step03_stats["sentiment_distribution"],
            },
            "step05_summary": step05_stats,
        }
        save_manifest_atomic(manifest_payload, manifest_path=manifest_path)

        # Clean up staging workspace after successful publication
        shutil.rmtree(staging_run_dir, ignore_errors=True)

        # ------------------------------------------------------------------
        # 7. Optional Visualization Notebook Execution (--with-viz)
        # ------------------------------------------------------------------
        viz_stats: dict[str, Any] | None = None
        if with_viz:
            _notify("viz", 0.95, "Executing notebooks/02_visualization.ipynb...")
            viz_stats = _run_visualization_notebook()

        elapsed = round(time.perf_counter() - t_start, 2)
        _notify("done", 1.0, f"Pipeline published successfully in {elapsed:.2f}s.")
        return {
            "status": "SUCCESS",
            "run_id": active_run_id,
            "bundle_fingerprint": fingerprint,
            "published_at": published_at,
            "validation": validation_report,
            "step01": step01_stats,
            "step02": step02_stats,
            "step03": step03_stats,
            "step05": step05_stats,
            "viz": viz_stats,
            "elapsed_sec": elapsed,
        }
    except Exception as exc:
        # Rollback: remove failed staging workspace; active raw/processed/aggregated/MongoDB/manifest untouched
        if staging_run_dir.exists():
            shutil.rmtree(staging_run_dir, ignore_errors=True)
        elapsed = round(time.perf_counter() - t_start, 2)
        _notify("failed", 1.0, f"Pipeline failed & rolled back safely: {exc}")
        return {
            "status": "FAILED",
            "run_id": active_run_id,
            "error": str(exc),
            "elapsed_sec": elapsed,
        }
    finally:
        lock.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end YouTube Social Media Analytics pipeline (1 SparkSession + Atomic Publish)."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=RAW_DIR,
        help="Directory containing the 3-file atomic input bundle (default: data/raw/).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Re-run even if bundle_fingerprint matches .last_processed_manifest.json.",
    )
    parser.add_argument(
        "--with-viz",
        action="store_true",
        default=False,
        help="Also re-execute notebooks/02_visualization.ipynb after successful publish.",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        default=False,
        help="Enable optional RoBERTa boundary audit in Step 3.",
    )
    parser.add_argument(
        "--skip-mongo",
        action="store_true",
        default=False,
        help="Skip Step 5 MongoDB upload (local/offline dry run).",
    )
    parser.add_argument(
        "--trigger-source",
        type=str,
        default="manual",
        help="Origin label stored in atomic lock & manifest (manual/watchdog/streamlit_upload).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_end_to_end_pipeline(
        input_dir=args.input_dir,
        force=args.force,
        with_viz=args.with_viz,
        run_audit=args.audit,
        skip_mongo=args.skip_mongo,
        trigger_source=args.trigger_source,
    )
    print("\n" + "=" * 72)
    print(f"FINAL PIPELINE STATUS : {result['status']} (elapsed={result.get('elapsed_sec')}s)")
    if result.get("error"):
        print(f"ERROR DETAIL          : {result['error']}")
    print("=" * 72)
    if result["status"] not in {"SUCCESS", "SKIPPED_DUPLICATE"}:
        sys.exit(1)


if __name__ == "__main__":
    main()
