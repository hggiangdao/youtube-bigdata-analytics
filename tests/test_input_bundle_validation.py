"""Automated Test Suite (TC01–TC12) for Input Bundle Validation, Rollback & Atomic Lock.

Structured into 3 clear tiers:
  1. Unit Tests        (TC01–TC09): Layer 1/2/3 Single Gatekeeper ``validate_input_bundle()``
  2. Integration Tests (TC10–TC11): Staging isolation, failed-validation protection & mid-pipeline rollback
  3. Concurrency Tests (TC12)     : Multi-process OS-level ``O_CREAT | O_EXCL`` lock & stale-PID recovery
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_pipeline import load_manifest, run_end_to_end_pipeline, save_manifest_atomic
from utils.lock_manager import PipelineLock, PipelineLockError, get_lock_status

step01_mod = importlib.import_module("src.01_data_ingestion")
step02_mod = importlib.import_module("src.02_data_cleaning")
step03_mod = importlib.import_module("src.03_analytics_nlp")
step05_mod = importlib.import_module("src.05_mongodb_serving")
validate_input_bundle = step01_mod.validate_input_bundle


# ===========================================================================
# Test Fixture Helpers (Pure Synthetic Bundles — Never Touch Real data/raw/)
# ===========================================================================
def write_valid_bundle(
    target_dir: Path,
    *,
    video_ids: list[str] | None = None,
    comment_video_ids: list[str] | None = None,
    category_ids: list[int] | None = None,
    video_category_id: int = 10,
    date_col_name: str = "trending_date",
) -> Path:
    """Create a minimal, clean 3-file atomic input bundle in ``target_dir``."""
    target_dir.mkdir(parents=True, exist_ok=True)
    vids = video_ids if video_ids is not None else ["vid_001", "vid_002", "vid_003", "vid_004", "vid_005"]
    cvids = comment_video_ids if comment_video_ids is not None else list(vids)
    cats = category_ids if category_ids is not None else [10, 24, 26]

    # 1. USvideos.csv
    vid_lines = [
        f"video_id,{date_col_name},title,channel_title,category_id,views,likes,dislikes,comment_total"
    ]
    for i, vid in enumerate(vids, start=1):
        vid_lines.append(
            f'{vid},13.09,"Sample Video {i}","Channel {i}",{video_category_id},{100000 * i},{5000 * i},{100 * i},{400 * i}'
        )
    (target_dir / "USvideos.csv").write_text("\n".join(vid_lines) + "\n", encoding="utf-8")

    # 2. UScomments.csv
    cmt_lines = ["video_id,comment_text,likes,replies"]
    for i, vid in enumerate(cvids, start=1):
        cmt_lines.append(f'{vid},"Awesome video number {i}!",{i * 3},{i % 2}')
    (target_dir / "UScomments.csv").write_text("\n".join(cmt_lines) + "\n", encoding="utf-8")

    # 3. US_category_id.json
    cat_payload = {
        "kind": "youtube#videoCategoryListResponse",
        "items": [
            {"id": str(cid), "snippet": {"title": f"Category_{cid}"}}
            for cid in cats
        ],
    }
    (target_dir / "US_category_id.json").write_text(
        json.dumps(cat_payload, indent=2), encoding="utf-8"
    )
    return target_dir


# ===========================================================================
# 1. UNIT TESTS (TC01 – TC09): Single Gatekeeper Validation
# ===========================================================================
class TestInputBundleValidationUnit:
    """Unit tests covering all 3 layers of ``src/01_data_ingestion.validate_input_bundle``."""

    def test_tc01_valid_bundle_100pct_overlap_pass(self, tmp_path: Path) -> None:
        """TC01: Complete valid 3-file bundle with 100% overlap -> VALID."""
        bundle_dir = write_valid_bundle(tmp_path / "tc01")
        report = validate_input_bundle(bundle_dir, stability_polls=2, stability_interval_sec=0.05)

        assert report["is_valid"] is True
        assert report["status"] == "VALID"
        assert isinstance(report["bundle_fingerprint"], str) and len(report["bundle_fingerprint"]) == 64
        assert report["errors"] == []
        assert report["metrics"]["distinct_video_ids"] == 5
        assert report["metrics"]["distinct_comment_video_ids"] == 5
        assert report["metrics"]["matched_video_ids"] == 5
        assert report["metrics"]["overlap_rate"] == 100.0
        assert report["metrics"]["min_overlap_rate"] == 80.0
        assert report["validated_at"]

    def test_tc02_low_overlap_under_80pct_fail(self, tmp_path: Path) -> None:
        """TC02: 3 files present but distinct video_id overlap < 80% -> INVALID."""
        bundle_dir = write_valid_bundle(
            tmp_path / "tc02",
            video_ids=["v1", "v2", "v3", "v4", "v5"],
            comment_video_ids=["v1", "v2", "other_a", "other_b", "other_c"],  # 2/5 = 40%
        )
        report = validate_input_bundle(bundle_dir, stability_polls=1)

        assert report["is_valid"] is False
        assert report["status"] == "INVALID"
        assert report["metrics"]["overlap_rate"] == 40.0
        assert any("overlap" in e.lower() for e in report["errors"])

    def test_tc03_missing_comments_file_incomplete(self, tmp_path: Path) -> None:
        """TC03: Missing UScomments.csv -> INCOMPLETE (no fingerprint)."""
        bundle_dir = write_valid_bundle(tmp_path / "tc03")
        (bundle_dir / "UScomments.csv").unlink()

        report = validate_input_bundle(bundle_dir, stability_polls=1)

        assert report["is_valid"] is False
        assert report["status"] == "INCOMPLETE"
        assert report["bundle_fingerprint"] is None
        assert report["file_checks"]["UScomments.csv"]["exists"] is False
        assert any("UScomments.csv" in e for e in report["errors"])

    def test_tc04_zero_byte_file_fail(self, tmp_path: Path) -> None:
        """TC04: Any required file with size 0 bytes -> INVALID."""
        bundle_dir = write_valid_bundle(tmp_path / "tc04")
        (bundle_dir / "UScomments.csv").write_bytes(b"")

        report = validate_input_bundle(bundle_dir, stability_polls=1)

        assert report["is_valid"] is False
        assert report["status"] == "INVALID"
        assert report["file_checks"]["UScomments.csv"]["size_bytes"] == 0
        assert any("empty (0 bytes)" in e for e in report["errors"])

    def test_tc05_missing_video_id_column_fail(self, tmp_path: Path) -> None:
        """TC05: Missing required video_id column -> INVALID."""
        bundle_dir = write_valid_bundle(tmp_path / "tc05")
        (bundle_dir / "USvideos.csv").write_text(
            "trending_date,title,channel_title,category_id,views,likes,dislikes,comment_total\n"
            "13.09,No ID,Chan,10,1000,50,2,10\n",
            encoding="utf-8",
        )

        report = validate_input_bundle(bundle_dir, stability_polls=1)

        assert report["is_valid"] is False
        assert report["status"] == "INVALID"
        assert "video_id" in report["file_checks"]["USvideos.csv"]["missing_columns"]
        assert any("video_id" in e for e in report["errors"])

    def test_tc06_json_missing_items_key_fail(self, tmp_path: Path) -> None:
        """TC06: US_category_id.json missing 'items' list key -> INVALID."""
        bundle_dir = write_valid_bundle(tmp_path / "tc06")
        (bundle_dir / "US_category_id.json").write_text(
            json.dumps({"kind": "youtube#videoCategoryListResponse", "categories": []}),
            encoding="utf-8",
        )

        report = validate_input_bundle(bundle_dir, stability_polls=1)

        assert report["is_valid"] is False
        assert report["status"] == "INVALID"
        assert any("items" in e for e in report["errors"])

    def test_tc07_file_actively_copying_waiting(self, tmp_path: Path) -> None:
        """TC07: File size changing across stability polls -> WAITING (never INVALID)."""
        bundle_dir = write_valid_bundle(tmp_path / "tc07")
        comments_file = bundle_dir / "UScomments.csv"
        stop_flag = threading.Event()

        def _simulate_slow_copy() -> None:
            time.sleep(0.05)
            with comments_file.open("a", encoding="utf-8") as fh:
                for i in range(5):
                    if stop_flag.is_set():
                        break
                    fh.write(f'vid_001,"Streaming chunk {i}",1,0\n')
                    fh.flush()
                    time.sleep(0.05)

        writer = threading.Thread(target=_simulate_slow_copy, daemon=True)
        writer.start()
        try:
            report = validate_input_bundle(
                bundle_dir,
                stability_polls=3,
                stability_interval_sec=0.12,
            )
        finally:
            stop_flag.set()
            writer.join(timeout=2.0)

        assert report["is_valid"] is False
        assert report["status"] == "WAITING"
        assert report["bundle_fingerprint"] is None
        assert report["errors"] == []
        assert any("changing size" in w.lower() for w in report["warnings"])

    def test_tc08_mtime_gap_warning_and_strict_fail_policy(self, tmp_path: Path) -> None:
        """TC08: mtime diff > threshold -> WARNING by default, INVALID if strict_mtime=True."""
        bundle_dir = write_valid_bundle(tmp_path / "tc08")
        now = time.time()
        os.utime(bundle_dir / "USvideos.csv", (now - 1800, now - 1800))
        os.utime(bundle_dir / "UScomments.csv", (now, now))

        # Default policy: WARNING & VALID
        rep_warn = validate_input_bundle(
            bundle_dir,
            max_mtime_diff_seconds=600.0,
            strict_mtime=False,
            stability_polls=1,
        )
        assert rep_warn["is_valid"] is True
        assert rep_warn["status"] == "VALID"
        assert rep_warn["metrics"]["mtime_diff_seconds"] >= 1790.0
        assert any("timestamp gap" in w.lower() for w in rep_warn["warnings"])

        # Strict policy: FAIL (INVALID)
        rep_fail = validate_input_bundle(
            bundle_dir,
            max_mtime_diff_seconds=600.0,
            strict_mtime=True,
            stability_polls=1,
        )
        assert rep_fail["is_valid"] is False
        assert rep_fail["status"] == "INVALID"
        assert any("timestamp gap" in e.lower() for e in rep_fail["errors"])

    def test_tc09_unmatched_category_warning_and_strict_fail_policy(self, tmp_path: Path) -> None:
        """TC09: Unmatched category_id -> WARNING by default, INVALID if strict_category_match=True."""
        bundle_dir = write_valid_bundle(
            tmp_path / "tc09",
            category_ids=[10, 24],
            video_category_id=999,
        )
        raw_before = (bundle_dir / "USvideos.csv").read_bytes()

        # Default policy: WARNING & VALID, source file never mutated
        rep_warn = validate_input_bundle(
            bundle_dir,
            strict_category_match=False,
            stability_polls=1,
        )
        assert rep_warn["is_valid"] is True
        assert rep_warn["status"] == "VALID"
        assert rep_warn["metrics"]["unmatched_category_ids"] == [999]
        assert rep_warn["metrics"]["unmatched_category_video_rows"] == 5
        assert any("category mismatch" in w.lower() for w in rep_warn["warnings"])
        assert (bundle_dir / "USvideos.csv").read_bytes() == raw_before

        # Strict policy: FAIL (INVALID)
        rep_fail = validate_input_bundle(
            bundle_dir,
            strict_category_match=True,
            stability_polls=1,
        )
        assert rep_fail["is_valid"] is False
        assert rep_fail["status"] == "INVALID"
        assert any("category mismatch" in e.lower() for e in rep_fail["errors"])


# ===========================================================================
# 2. INTEGRATION TESTS (TC10 – TC11): Staging Isolation & Rollback Safety
# ===========================================================================
class TestPipelineStagingAndRollbackIntegration:
    """Integration tests verifying active raw, aggregated, manifest, and MongoDB safety."""

    def _setup_active_env(self, base: Path) -> dict[str, Path]:
        paths = {
            "raw_dir": base / "raw",
            "processed_dir": base / "processed",
            "aggregated_dir": base / "aggregated",
            "staging_root": base / "staging",
            "backup_root": base / "backup",
            "lock_path": base / ".pipeline.lock",
            "manifest_path": base / ".last_processed_manifest.json",
            "query_output_path": base / "marketing_query_results.json",
        }
        write_valid_bundle(paths["raw_dir"], video_ids=["active_v1", "active_v2"])
        paths["aggregated_dir"].mkdir(parents=True, exist_ok=True)
        (paths["aggregated_dir"] / "category_kpis.json").write_text(
            json.dumps([{"category_id": 10, "video_count": 2, "tag": "ORIGINAL_ACTIVE"}]),
            encoding="utf-8",
        )
        save_manifest_atomic(
            {"run_id": "run_original", "bundle_fingerprint": "orig_fp_123456"},
            manifest_path=paths["manifest_path"],
        )
        return paths

    def test_tc10_failed_upload_preserves_active_raw_and_serving(self, tmp_path: Path) -> None:
        """TC10: Upload failing validation leaves active raw, aggregated, and manifest untouched."""
        env = self._setup_active_env(tmp_path / "tc10")
        raw_snapshot = (env["raw_dir"] / "USvideos.csv").read_bytes()
        agg_snapshot = (env["aggregated_dir"] / "category_kpis.json").read_bytes()

        # Simulate Web App uploading a bad bundle (overlap = 0%) into staging/<run_id>/raw
        bad_run_id = "run_bad_upload"
        staged_bad_raw = env["staging_root"] / bad_run_id / "raw"
        write_valid_bundle(
            staged_bad_raw,
            video_ids=["new_v1", "new_v2"],
            comment_video_ids=["wrong_x", "wrong_y"],
        )

        result = run_end_to_end_pipeline(
            input_dir=staged_bad_raw,
            run_id=bad_run_id,
            trigger_source="streamlit_upload",
            skip_mongo=True,
            stability_polls=1,
            **env,
        )

        assert result["status"] == "INVALID"
        # Active files & manifest must be 100% preserved
        assert (env["raw_dir"] / "USvideos.csv").read_bytes() == raw_snapshot
        assert (env["aggregated_dir"] / "category_kpis.json").read_bytes() == agg_snapshot
        assert load_manifest(env["manifest_path"])["run_id"] == "run_original"
        # Failed staging directory cleaned up & lock released
        assert not (env["staging_root"] / bad_run_id).exists()
        assert not env["lock_path"].exists()

    def test_tc11_mid_pipeline_failure_rolls_back_local_and_mongo(self, tmp_path: Path) -> None:
        """TC11: Valid bundle failing mid-pipeline rolls back cleanly (raw/aggregated/MongoDB preserved)."""
        env = self._setup_active_env(tmp_path / "tc11")
        raw_snapshot = (env["raw_dir"] / "USvideos.csv").read_bytes()
        agg_snapshot = (env["aggregated_dir"] / "category_kpis.json").read_bytes()

        # Stage a brand-new VALID bundle
        new_run_id = "run_midfail_01"
        staged_new_raw = env["staging_root"] / new_run_id / "raw"
        write_valid_bundle(staged_new_raw, video_ids=["fresh_1", "fresh_2", "fresh_3"])

        # Mock Spark steps to run fast & verify Step 5 MongoDB failure rolls back staging collections
        fake_spark = MagicMock()
        mock_step01 = MagicMock(return_value={"videos_count": 3, "comments_count": 3, "distinct_video_ids": 3})
        mock_step02 = MagicMock(return_value={"clean_videos_count": 3, "clean_comments_count": 3, "min_date": "2017-09-13", "max_date": "2017-09-13"})

        def _fake_step03(spark: Any, processed_dir: Path, aggregated_dir: Path, **kw: Any) -> dict[str, Any]:
            aggregated_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("category_kpis.json", "sentiment_by_category.json", "top_videos_kpis.json", "sentiment_vs_engagement.json"):
                (aggregated_dir / fname).write_text(json.dumps([{"id": 1}]), encoding="utf-8")
            return {"videos_analyzed": 3, "comments_scored": 3, "avg_er": 5.0, "med_er": 5.0, "avg_dr": 1.0, "med_dr": 1.0, "sentiment_distribution": {}}

        # Simulate MongoDB staging succeeding, then failing during Pipeline 1 query -> MUST rollback staging collections!
        mock_db = MagicMock()
        dropped_cols: list[str] = []
        mock_db.drop_collection.side_effect = lambda name: dropped_cols.append(name)
        mock_client = MagicMock()
        mock_client.__getitem__.return_value = mock_db

        staged_cols = {
            "category_kpis": f"category_kpis_staging_{new_run_id}",
            "sentiment_by_category": f"sentiment_by_category_staging_{new_run_id}",
            "top_videos_kpis": f"top_videos_kpis_staging_{new_run_id}",
            "sentiment_vs_engagement": f"sentiment_vs_engagement_staging_{new_run_id}",
        }
        staged_counts = {k: 1 for k in staged_cols}

        with (
            patch("run_pipeline.create_spark_session", return_value=fake_spark),
            patch.object(step01_mod, "run_step_01", mock_step01),
            patch.object(step02_mod, "run_step_02", mock_step02),
            patch.object(step03_mod, "run_step_03", side_effect=_fake_step03),
            patch.object(step05_mod, "get_mongo_client", return_value=mock_client),
            patch.object(step05_mod, "stage_aggregated_to_mongodb", return_value=(staged_cols, staged_counts)),
            patch.object(
                step05_mod,
                "run_pipeline_1_brand_safe_channels",
                side_effect=RuntimeError("Simulated MongoDB pipeline failure mid-step05"),
            ),
            patch.object(step05_mod, "promote_staging_to_active") as mock_promote,
        ):
            result = run_end_to_end_pipeline(
                input_dir=staged_new_raw,
                run_id=new_run_id,
                trigger_source="streamlit_upload",
                skip_mongo=False,
                stability_polls=1,
                **env,
            )

        assert result["status"] == "FAILED"
        assert "Simulated MongoDB pipeline failure" in result["error"]
        # MongoDB promotion was NEVER executed & all 4 staging collections were dropped on rollback
        mock_promote.assert_not_called()
        assert set(dropped_cols) == set(staged_cols.values())
        # Local active raw, aggregated, and manifest remain 100% untouched
        assert (env["raw_dir"] / "USvideos.csv").read_bytes() == raw_snapshot
        assert (env["aggregated_dir"] / "category_kpis.json").read_bytes() == agg_snapshot
        assert load_manifest(env["manifest_path"])["run_id"] == "run_original"
        # Failed staging directory cleaned up & lock released
        assert not (env["staging_root"] / new_run_id).exists()
        assert not env["lock_path"].exists()
        fake_spark.stop.assert_called_once()


# ===========================================================================
# 3. CONCURRENCY TESTS (TC12): Process-Verified Atomic Lock
# ===========================================================================
class TestAtomicLockConcurrency:
    """True multi-process concurrency test for OS-level atomic lock & stale-PID cleanup."""

    def test_tc12_concurrent_processes_only_one_acquires_lock(self, tmp_path: Path) -> None:
        """TC12: Two simultaneous OS processes compete for .pipeline.lock -> exactly 1 runs, 2nd blocked."""
        lock_file = tmp_path / ".pipeline.lock"

        worker_code = (
            "import json, sys, time\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from utils.lock_manager import PipelineLock, PipelineLockError\n"
            "lp = Path(sys.argv[2])\n"
            "lk = PipelineLock(lock_path=lp, trigger_source=sys.argv[3])\n"
            "try:\n"
            "    lk.acquire()\n"
            "    time.sleep(0.8)\n"
            "    print(json.dumps({'result': 'ACQUIRED', 'pid': lk.pid}))\n"
            "    lk.release()\n"
            "except PipelineLockError as exc:\n"
            "    print(json.dumps({'result': 'LOCKED', 'owner_pid': exc.owner_info.get('pid')}))\n"
        )

        p1 = subprocess.Popen(
            [sys.executable, "-c", worker_code, str(PROJECT_ROOT), str(lock_file), "proc_1"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        p2 = subprocess.Popen(
            [sys.executable, "-c", worker_code, str(PROJECT_ROOT), str(lock_file), "proc_2"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        out1, err1 = p1.communicate(timeout=15)
        out2, err2 = p2.communicate(timeout=15)

        assert p1.returncode == 0, err1
        assert p2.returncode == 0, err2

        r1 = json.loads(out1.strip())
        r2 = json.loads(out2.strip())
        outcomes = sorted([r1["result"], r2["result"]])
        assert outcomes == ["ACQUIRED", "LOCKED"], f"Unexpected outcomes: {r1}, {r2}"

        # Lock must be cleanly released after holder exits
        assert not lock_file.exists()
        assert get_lock_status(lock_file)["locked"] is False

    def test_tc12b_stale_lock_with_dead_pid_recovered_safely(self, tmp_path: Path) -> None:
        """Bonus verification: Stale lock from a confirmed dead PID is safely reclaimed."""
        lock_file = tmp_path / ".pipeline.lock"
        lock_file.write_text(
            json.dumps(
                {
                    "pid": 99999999,
                    "started_at": "2020-01-01T00:00:00+00:00",
                    "run_id": "run_dead_process",
                    "trigger_source": "manual",
                }
            ),
            encoding="utf-8",
        )
        assert get_lock_status(lock_file)["stale"] is True

        with PipelineLock(lock_path=lock_file, trigger_source="recovery_test") as lk:
            assert lk.acquired is True
            status = get_lock_status(lock_file)
            assert status["locked"] is True
            assert status["owner"]["pid"] == os.getpid()

        assert not lock_file.exists()
