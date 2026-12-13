"""Watchdog daemon monitoring data/raw/ for atomic 3-file YouTube input bundles.

Monitors ONLY the 3 canonical target files (``USvideos.csv``, ``UScomments.csv``,
``US_category_id.json``) with configurable debounce (default 5s). After debounce,
delegates strictly to the Single Gatekeeper ``validate_input_bundle()``:
  - INCOMPLETE / WAITING -> logs calm waiting status (no false error)
  - INVALID              -> logs concrete error reasons & waits for changes
  - VALID                -> checks fingerprint vs .last_processed_manifest.json
                            and atomic lock before invoking ``run_pipeline.py``
"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
import threading
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from config.config import (
    MANIFEST_PATH,
    PIPELINE_LOCK_PATH,
    RAW_DIR,
    REQUIRED_RAW_FILES,
    WATCHDOG_DEBOUNCE_SEC,
    ensure_directories,
)
from run_pipeline import load_manifest, run_end_to_end_pipeline
from utils.lock_manager import get_lock_status

step01_mod = importlib.import_module("src.01_data_ingestion")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("watch_raw")

TARGET_FILENAMES: frozenset[str] = frozenset(REQUIRED_RAW_FILES)


class RawBundleEventHandler(FileSystemEventHandler):
    """Debounced Watchdog handler watching only the 3 target raw files."""

    def __init__(
        self,
        watch_dir: Path = RAW_DIR,
        debounce_sec: float = WATCHDOG_DEBOUNCE_SEC,
        with_viz: bool = False,
        skip_mongo: bool = False,
    ) -> None:
        super().__init__()
        self.watch_dir = Path(watch_dir)
        self.debounce_sec = float(debounce_sec)
        self.with_viz = with_viz
        self.skip_mongo = skip_mongo
        self._timer: threading.Timer | None = None
        self._guard = threading.Lock()
        self._last_invalid_fingerprint: str | None = None

    def _is_target_event(self, event: FileSystemEvent) -> bool:
        if event.is_directory:
            return False
        names = {Path(str(event.src_path)).name}
        dest = getattr(event, "dest_path", None)
        if dest:
            names.add(Path(str(dest)).name)
        return bool(names & TARGET_FILENAMES)

    def on_any_event(self, event: FileSystemEvent) -> None:
        if event.event_type not in {"created", "modified", "moved"}:
            return
        if not self._is_target_event(event):
            return
        logger.info("Detected %s on %s — scheduling validation in %.1fs...", event.event_type, Path(str(event.src_path)).name, self.debounce_sec)
        self._schedule_check(delay=self.debounce_sec)

    def _schedule_check(self, delay: float) -> None:
        with self._guard:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(delay, self.evaluate_and_trigger)
            self._timer.daemon = True
            self._timer.start()

    def evaluate_and_trigger(self) -> None:
        """Run Single Gatekeeper validation, manifest check, lock check, and pipeline."""
        logger.info("Evaluating input bundle in %s...", self.watch_dir)
        report = step01_mod.validate_input_bundle(self.watch_dir)
        status = report["status"]

        if status == "INCOMPLETE":
            logger.info("Bundle INCOMPLETE — waiting for remaining files: %s", "; ".join(report["errors"]))
            return

        if status == "WAITING":
            logger.info("Bundle WAITING (files still copying) — re-checking in %.1fs...", self.debounce_sec)
            self._schedule_check(delay=self.debounce_sec)
            return

        if status == "INVALID":
            fp = report.get("bundle_fingerprint")
            if fp != self._last_invalid_fingerprint:
                self._last_invalid_fingerprint = fp
                logger.warning("Bundle INVALID — pipeline NOT triggered:")
                for err in report["errors"]:
                    logger.warning("  - %s", err)
            return

        # Status == VALID
        self._last_invalid_fingerprint = None
        fp = report["bundle_fingerprint"]
        manifest = load_manifest(MANIFEST_PATH)
        if manifest and manifest.get("bundle_fingerprint") == fp:
            logger.info("Bundle VALID (fingerprint=%s...) matches last processed manifest — skipping.", fp[:12])
            return

        lock_info = get_lock_status(PIPELINE_LOCK_PATH)
        if lock_info["locked"]:
            logger.info(
                "Pipeline currently locked by pid=%s (run_id=%s) — skipping duplicate trigger.",
                (lock_info["owner"] or {}).get("pid"),
                (lock_info["owner"] or {}).get("run_id"),
            )
            return

        logger.info(
            "Bundle VALID (overlap=%.2f%%, fingerprint=%s...) — launching automated pipeline!",
            report["metrics"]["overlap_rate"],
            fp[:12],
        )
        result = run_end_to_end_pipeline(
            input_dir=self.watch_dir,
            force=False,
            with_viz=self.with_viz,
            skip_mongo=self.skip_mongo,
            trigger_source="watchdog",
        )
        logger.info(
            "Pipeline finished: status=%s | run_id=%s | elapsed=%ss",
            result["status"],
            result.get("run_id"),
            result.get("elapsed_sec"),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Watch data/raw/ for atomic 3-file YouTube datasets and trigger pipeline automatically."
    )
    parser.add_argument(
        "--watch-dir",
        type=Path,
        default=RAW_DIR,
        help="Directory to monitor (default: data/raw/).",
    )
    parser.add_argument(
        "--debounce",
        type=float,
        default=WATCHDOG_DEBOUNCE_SEC,
        help=f"Debounce delay in seconds (default: {WATCHDOG_DEBOUNCE_SEC}s).",
    )
    parser.add_argument(
        "--with-viz",
        action="store_true",
        default=False,
        help="Also re-run notebooks/02_visualization.ipynb after each publish.",
    )
    parser.add_argument(
        "--skip-mongo",
        action="store_true",
        default=False,
        help="Skip MongoDB Atlas serving (local/offline mode).",
    )
    return parser.parse_args()


def main() -> None:
    ensure_directories()
    args = parse_args()
    watch_dir = Path(args.watch_dir)
    watch_dir.mkdir(parents=True, exist_ok=True)

    handler = RawBundleEventHandler(
        watch_dir=watch_dir,
        debounce_sec=args.debounce,
        with_viz=args.with_viz,
        skip_mongo=args.skip_mongo,
    )
    observer = Observer()
    observer.schedule(handler, str(watch_dir), recursive=False)
    observer.start()
    logger.info(
        "Watching %s for %s (debounce=%.1fs). Press Ctrl+C to stop.",
        watch_dir,
        list(REQUIRED_RAW_FILES),
        args.debounce,
    )
    try:
        while observer.is_alive():
            observer.join(timeout=1.0)
    except KeyboardInterrupt:
        logger.info("Stopping Watchdog daemon...")
    finally:
        observer.stop()
        observer.join()


if __name__ == "__main__":
    main()
