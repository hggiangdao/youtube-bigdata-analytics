"""Process-verified atomic file lock for YouTube Big Data Pipeline.

Guarantees mutual exclusion across all pipeline entry points (CLI ``run_pipeline.py``,
``watch_raw.py`` Watchdog daemon, and Streamlit ``app.py``) using OS-level atomic
``O_CREAT | O_EXCL`` file creation plus live PID verification via ``psutil``.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

from config.config import PIPELINE_LOCK_PATH


class PipelineLockError(RuntimeError):
    """Raised when an active pipeline process already holds the atomic lock."""

    def __init__(self, message: str, owner_info: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.owner_info = owner_info or {}


def _is_pid_alive(pid: int | None) -> bool:
    """Return True if ``pid`` refers to a live, non-zombie OS process."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if not psutil.pid_exists(pid):
        return False
    try:
        proc = psutil.Process(pid)
        return proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False
    except psutil.AccessDenied:
        # Process exists on OS even if owned by another user
        return True


def _read_lock_payload(lock_path: Path, retries: int = 3, delay_sec: float = 0.05) -> dict[str, Any] | None:
    """Safely read JSON metadata from an existing lock file (handles write race)."""
    for attempt in range(retries):
        try:
            raw = lock_path.read_text(encoding="utf-8").strip()
            if raw:
                data = json.loads(raw)
                if isinstance(data, dict):
                    return data
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError):
            pass
        if attempt + 1 < retries:
            time.sleep(delay_sec)
    return None


def get_lock_status(lock_path: Path = PIPELINE_LOCK_PATH) -> dict[str, Any]:
    """Inspect current lock state without acquiring or modifying the lock."""
    lock_path = Path(lock_path)
    if not lock_path.exists():
        return {"locked": False, "stale": False, "owner": None}
    payload = _read_lock_payload(lock_path)
    if payload is None:
        return {"locked": True, "stale": False, "owner": None}
    alive = _is_pid_alive(payload.get("pid"))
    return {
        "locked": alive,
        "stale": not alive,
        "owner": payload,
    }


class PipelineLock:
    """Context manager implementing OS-level atomic lock with stale-PID recovery."""

    def __init__(
        self,
        lock_path: Path = PIPELINE_LOCK_PATH,
        run_id: str | None = None,
        trigger_source: str = "manual",
    ) -> None:
        self.lock_path = Path(lock_path)
        self.run_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
        self.trigger_source = trigger_source
        self.pid = os.getpid()
        self.acquired = False
        self.payload: dict[str, Any] = {}

    def _try_atomic_create(self) -> dict[str, Any]:
        """Atomically create the lock file using O_CREAT | O_EXCL | O_WRONLY."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": self.pid,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "trigger_source": self.trigger_source,
        }
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        fd = os.open(str(self.lock_path), flags, 0o644)
        try:
            encoded = json.dumps(payload, indent=2).encode("utf-8")
            os.write(fd, encoded)
            os.fsync(fd)
        finally:
            os.close(fd)
        return payload

    def acquire(self) -> dict[str, Any]:
        """Acquire the atomic lock, recovering verified stale locks if needed."""
        for attempt in range(2):
            try:
                self.payload = self._try_atomic_create()
                self.acquired = True
                return self.payload
            except FileExistsError:
                owner = _read_lock_payload(self.lock_path)
                owner_pid = owner.get("pid") if owner else None

                # If payload exists and owner PID is still live -> reject immediately
                if owner and _is_pid_alive(owner_pid):
                    raise PipelineLockError(
                        f"Pipeline is already running (pid={owner_pid}, "
                        f"run_id={owner.get('run_id')}, "
                        f"trigger={owner.get('trigger_source')}, "
                        f"started_at={owner.get('started_at')}).",
                        owner_info=owner,
                    )

                # If payload is unreadable right now (another process mid-creation), reject safely
                if owner is None:
                    raise PipelineLockError(
                        "Pipeline lock file exists and is currently being initialized by another process.",
                        owner_info={},
                    )

                # Confirmed stale lock: PID does not exist on OS -> reclaim once and retry O_EXCL
                if attempt == 0:
                    try:
                        # Re-verify PID is still dead right before unlinking
                        recheck = _read_lock_payload(self.lock_path, retries=1)
                        if recheck and recheck.get("pid") == owner_pid and not _is_pid_alive(owner_pid):
                            self.lock_path.unlink(missing_ok=True)
                        else:
                            raise PipelineLockError(
                                "Pipeline lock changed ownership while verifying stale lock.",
                                owner_info=recheck or {},
                            )
                    except OSError as exc:
                        raise PipelineLockError(
                            f"Unable to remove stale lock {self.lock_path}: {exc}",
                            owner_info=owner,
                        ) from exc
                else:
                    raise PipelineLockError(
                        "Another process acquired the pipeline lock concurrently.",
                        owner_info=owner,
                    )

        raise PipelineLockError("Failed to acquire pipeline lock.")

    def release(self) -> bool:
        """Release the lock ONLY if this process (matching PID & run_id) still owns it."""
        if not self.acquired:
            return False
        try:
            current = _read_lock_payload(self.lock_path, retries=1)
            if current is None:
                self.acquired = False
                return False
            if current.get("pid") == self.pid and current.get("run_id") == self.run_id:
                self.lock_path.unlink(missing_ok=True)
                self.acquired = False
                return True
            return False
        except OSError:
            return False

    def __enter__(self) -> "PipelineLock":
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()
