"""State models, micro-batching buffer, and pluggable storage for experiment runs.

This module intentionally uses only the Python standard library and has no
Langfuse imports so it can be shared cleanly between ``langfuse.experiment``
and ``langfuse._client.client`` without circular dependencies.
"""

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, Union


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_buffer_config(
    *, batch_size: int, flush_interval_seconds: Optional[float]
) -> None:
    if batch_size < 1:
        message = "batch_size must be at least 1."
        raise ValueError(message)
    if flush_interval_seconds is not None and flush_interval_seconds <= 0:
        message = "flush_interval_seconds must be greater than 0 if provided."
        raise ValueError(message)


def serialize_state_payload(value: Any) -> str:
    """Serialize an evaluation payload to JSON.

    Uses ``default=str`` so non-JSON-native evaluation values never prevent a
    completed item from being checkpointed.
    """
    return json.dumps(value, default=str, ensure_ascii=False)


def deserialize_state_payload(raw: Optional[str]) -> Any:
    """Deserialize a JSON payload stored by ``serialize_state_payload``."""
    if raw is None:
        return None
    return json.loads(raw)


class ExperimentRunStatus(str, Enum):
    """Lifecycle status for an experiment run.

    This minimal set covers the crash/resume and partial-failure workflow:

    - ``RUNNING``: Execution is in progress, or terminated abruptly before
      finalizing.
    - ``COMPLETED``: Every item in the run finished with status ``SUCCEEDED``.
    - ``INCOMPLETE``: Execution finished with one or more non-succeeded items
      and can be resumed.

    The state machine is intentionally extensible. A server-backed
    ``RemoteRunStateStore`` or future SDK versions can introduce additional
    states such as ``CREATED`` (manifest pre-registered before workers start)
    or ``CANCELLED`` (explicit operator cancellation), along with custom
    transition policies.
    """

    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    INCOMPLETE = "INCOMPLETE"


class ExperimentItemStatus(str, Enum):
    """Lifecycle status for a single experiment run item.

    In-progress execution (``RUNNING``) is tracked at the experiment-run level
    via :class:`ExperimentRunStatus`. Any item whose outcome has not been
    flushed when a process dies abruptly remains ``PENDING`` and is re-executed
    on resume (bounded replay window with micro-batching).

    - ``PENDING``: Implicit/sparse state before a durable outcome is recorded.
    - ``SUCCEEDED``: Terminal state. Already-succeeded items are skipped on
      resume so tasks are not re-executed unnecessarily.
    - ``FAILED``: Item execution raised an exception. Recorded explicitly and
      retried on resume with ``attempt + 1``.

    The state machine is intentionally extensible. Additional states such as
    item-level ``RUNNING`` (for multi-worker leases), ``TIMED_OUT`` (for
    per-item timeouts), or ``SKIPPED`` (for invalid or filtered items) can be
    added without changing the ``RunStateStore`` contract.
    """

    PENDING = "PENDING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class ExperimentRunState:
    """Persisted control-plane metadata for a single experiment run."""

    run_id: str
    name: str
    run_name: str
    dataset_id: Optional[str]
    dataset_version: Optional[str]
    manifest_hash: str
    status: ExperimentRunStatus
    total_items: int
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ExperimentRunItemRecord:
    """Persisted execution state for one ``(run_id, item_id, trial_index)`` key.

    Task outputs live in traces rather than control-plane state; only compact
    item-level evaluations and trace linkage are persisted here.
    """

    run_id: str
    item_id: str
    trial_index: int = 0
    status: ExperimentItemStatus = ExperimentItemStatus.PENDING
    attempt: int = 0
    trace_id: Optional[str] = None
    evaluations_json: Optional[str] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    updated_at: Optional[str] = None


class RunStateStore(Protocol):
    """Batch-native control-plane interface for resumable experiment runs.

    ``LocalRunStateStore`` implements this protocol on top of an append-only
    JSONL log for offline development, testing, and single-machine runs. A
    server-backed ``RemoteRunStateStore`` can implement the exact same
    four-method contract using batched HTTP commits
    (for example ``POST /runs/{id}/items:batch``).
    """

    def init_or_resume_run(
        self,
        *,
        run_id: str,
        name: str,
        run_name: str,
        dataset_id: Optional[str],
        dataset_version: Optional[str],
        manifest_hash: str,
        total_items: int,
        resume: bool,
    ) -> ExperimentRunState:
        """Create a new run record or validate and resume an existing one."""
        ...

    def get_item_records(
        self, run_id: str
    ) -> Dict[Tuple[str, int], ExperimentRunItemRecord]:
        """Return all persisted item records keyed by ``(item_id, trial_index)``."""
        ...

    def upsert_item_records(self, records: Sequence[ExperimentRunItemRecord]) -> None:
        """Persist a batch of item state transitions."""
        ...

    def finalize_run(
        self, run_id: str, *, status: ExperimentRunStatus
    ) -> ExperimentRunState:
        """Transition a run to its finalized status after execution completes."""
        ...


class RunStateBuffer:
    """Micro-batches item state transitions before committing to a store.

    Follows the batch-and-flush model used by trace exporters, except callers
    flush periodically by ``batch_size`` and/or ``flush_interval_seconds`` so
    an abrupt process kill loses at most the unflushed tail batch.
    """

    def __init__(
        self,
        store: RunStateStore,
        *,
        batch_size: int = 1,
        flush_interval_seconds: Optional[float] = None,
    ) -> None:
        """Initialize a buffer wrapping ``store``."""
        _validate_buffer_config(
            batch_size=batch_size,
            flush_interval_seconds=flush_interval_seconds,
        )
        self._store = store
        self.batch_size = batch_size
        self.flush_interval_seconds = flush_interval_seconds
        self._lock = threading.Lock()
        self._pending: List[ExperimentRunItemRecord] = []
        self._last_flush = time.monotonic()

    def add(self, record: ExperimentRunItemRecord) -> int:
        """Buffer one record and flush if batch size or interval is reached."""
        with self._lock:
            self._pending.append(record)
            elapsed = time.monotonic() - self._last_flush
            should_flush = len(self._pending) >= self.batch_size or (
                self.flush_interval_seconds is not None
                and elapsed >= self.flush_interval_seconds
            )
            if should_flush:
                return self._flush_locked()
            return 0

    def flush(self) -> int:
        """Flush all currently buffered records immediately."""
        with self._lock:
            return self._flush_locked()

    def _flush_locked(self) -> int:
        if not self._pending:
            return 0
        batch = list(self._pending)
        self._store.upsert_item_records(batch)
        self._pending.clear()
        self._last_flush = time.monotonic()
        return len(batch)


class LocalRunStateStore:
    """Append-only JSONL implementation of :class:`RunStateStore`.

    Each committed batch is appended in one file write and ``fsync``'d so
    flushed items survive abrupt process kills (such as ``SIGKILL``, OOM
    kills, or ``os._exit``) while keeping the on-disk state human-readable.
    """

    def __init__(
        self,
        path: Union[str, Path],
        *,
        batch_size: int = 1,
        flush_interval_seconds: Optional[float] = None,
    ) -> None:
        """Open or initialize a local append-only JSONL state file.

        Args:
            path: Filesystem path for the JSONL transition log.
            batch_size: Number of item outcomes buffered before flushing when
                used by ``run_experiment`` (default: ``1`` for immediate local
                durability).
            flush_interval_seconds: Optional maximum time in seconds before a
                partial batch is flushed by ``RunStateBuffer``.
        """
        _validate_buffer_config(
            batch_size=batch_size,
            flush_interval_seconds=flush_interval_seconds,
        )
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self.flush_interval_seconds = flush_interval_seconds
        self._lock = threading.Lock()
        self._runs: Dict[str, ExperimentRunState] = {}
        self._items: Dict[str, Dict[Tuple[str, int], ExperimentRunItemRecord]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return

        raw_lines = self.path.read_bytes().splitlines(keepends=True)
        valid_offset = 0
        needs_truncate = False
        needs_trailing_newline = False
        for idx, raw_line in enumerate(raw_lines):
            if not raw_line.strip():
                valid_offset += len(raw_line)
                continue
            try:
                entry = json.loads(raw_line.decode("utf-8").strip())
                if not isinstance(entry, dict):
                    message = "Expected JSON object in experiment state log."
                    raise TypeError(message)
                event = entry.get("event")
                if event is None:
                    message = "Missing event field in experiment state log."
                    raise KeyError(message)
                if event == "run":
                    run = ExperimentRunState(
                        run_id=entry["run_id"],
                        name=entry["name"],
                        run_name=entry["run_name"],
                        dataset_id=entry.get("dataset_id"),
                        dataset_version=entry.get("dataset_version"),
                        manifest_hash=entry["manifest_hash"],
                        status=ExperimentRunStatus(entry["status"]),
                        total_items=entry["total_items"],
                        created_at=entry["created_at"],
                        updated_at=entry["updated_at"],
                    )
                    self._runs[run.run_id] = run
                elif event == "item":
                    record = ExperimentRunItemRecord(
                        run_id=entry["run_id"],
                        item_id=entry["item_id"],
                        trial_index=entry.get("trial_index", 0),
                        status=ExperimentItemStatus(entry["status"]),
                        attempt=entry.get("attempt", 0),
                        trace_id=entry.get("trace_id"),
                        evaluations_json=entry.get("evaluations_json"),
                        error_code=entry.get("error_code"),
                        error_message=entry.get("error_message"),
                        updated_at=entry.get("updated_at"),
                    )
                    run_items = self._items.setdefault(record.run_id, {})
                    key = (record.item_id, record.trial_index)
                    existing = run_items.get(key)
                    if (
                        existing is None
                        or existing.status != ExperimentItemStatus.SUCCEEDED
                    ):
                        run_items[key] = record
            except (
                UnicodeDecodeError,
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
            ):
                if not any(later.strip() for later in raw_lines[idx + 1 :]):
                    # Ignore and truncate a partial or malformed trailing line left by a crash.
                    needs_truncate = True
                    break
                raise

            valid_offset += len(raw_line)
            needs_trailing_newline = not raw_line.endswith(b"\n")

        if needs_truncate:
            with open(self.path, "r+b") as handle:
                handle.truncate(valid_offset)
                if valid_offset > 0:
                    handle.seek(valid_offset - 1)
                    if handle.read(1) != b"\n":
                        handle.write(b"\n")
                handle.flush()
                os.fsync(handle.fileno())
        elif needs_trailing_newline:
            with open(self.path, "ab") as handle:
                handle.write(b"\n")
                handle.flush()
                os.fsync(handle.fileno())

    def _append_many(self, payloads: Sequence[Dict[str, Any]]) -> None:
        if not payloads:
            return
        chunk = "".join(
            json.dumps(payload, ensure_ascii=False) + "\n" for payload in payloads
        )
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())

    @staticmethod
    def _run_payload(state: ExperimentRunState) -> Dict[str, Any]:
        payload = asdict(state)
        payload["event"] = "run"
        payload["status"] = state.status.value
        return payload

    @staticmethod
    def _item_payload(record: ExperimentRunItemRecord) -> Dict[str, Any]:
        payload = asdict(record)
        payload["event"] = "item"
        payload["status"] = record.status.value
        return payload

    def init_or_resume_run(
        self,
        *,
        run_id: str,
        name: str,
        run_name: str,
        dataset_id: Optional[str],
        dataset_version: Optional[str],
        manifest_hash: str,
        total_items: int,
        resume: bool,
    ) -> ExperimentRunState:
        """Create a new run record or validate and resume an existing run."""
        now = _utc_now_iso()
        with self._lock:
            existing = self._runs.get(run_id)
            if existing is None:
                state = ExperimentRunState(
                    run_id=run_id,
                    name=name,
                    run_name=run_name,
                    dataset_id=dataset_id,
                    dataset_version=dataset_version,
                    manifest_hash=manifest_hash,
                    status=ExperimentRunStatus.RUNNING,
                    total_items=total_items,
                    created_at=now,
                    updated_at=now,
                )
                self._runs[run_id] = state
                self._append_many([self._run_payload(state)])
                return state

            if not resume:
                if existing.status == ExperimentRunStatus.COMPLETED:
                    message = (
                        f"Experiment run '{existing.run_name}' (id='{run_id}') "
                        "already exists in state store with status COMPLETED. "
                        "Choose a different run_name/experiment_id to start a new "
                        "run, or pass resume=True to load its persisted results."
                    )
                else:
                    message = (
                        f"Experiment run '{existing.run_name}' (id='{run_id}') "
                        f"already exists in state store with status "
                        f"{existing.status.value}. Pass resume=True to continue it "
                        "or choose a different run_name/experiment_id."
                    )
                raise ValueError(message)

            if existing.manifest_hash != manifest_hash:
                message = (
                    f"Cannot resume experiment run '{run_id}': dataset items, "
                    "dataset version, or evaluators changed since the run started."
                )
                raise ValueError(message)

            if existing.status == ExperimentRunStatus.COMPLETED:
                return existing

            updated = replace(
                existing,
                status=ExperimentRunStatus.RUNNING,
                updated_at=now,
            )
            self._runs[run_id] = updated
            self._append_many([self._run_payload(updated)])
            return updated

    def get_item_records(
        self, run_id: str
    ) -> Dict[Tuple[str, int], ExperimentRunItemRecord]:
        """Return all persisted item records keyed by ``(item_id, trial_index)``."""
        with self._lock:
            return dict(self._items.get(run_id, {}))

    def upsert_item_records(self, records: Sequence[ExperimentRunItemRecord]) -> None:
        """Persist a batch of item transitions without downgrading ``SUCCEEDED``."""
        if not records:
            return
        with self._lock:
            payloads: List[Dict[str, Any]] = []
            for record in records:
                run_items = self._items.setdefault(record.run_id, {})
                key = (record.item_id, record.trial_index)
                existing = run_items.get(key)
                if (
                    existing is not None
                    and existing.status == ExperimentItemStatus.SUCCEEDED
                ):
                    continue

                updated = replace(
                    record,
                    updated_at=record.updated_at or _utc_now_iso(),
                )
                run_items[key] = updated
                payloads.append(self._item_payload(updated))

            self._append_many(payloads)

    def finalize_run(
        self, run_id: str, *, status: ExperimentRunStatus
    ) -> ExperimentRunState:
        """Update the persisted status of an experiment run."""
        with self._lock:
            existing = self._runs.get(run_id)
            if existing is None:
                message = f"Experiment run '{run_id}' does not exist in state store."
                raise ValueError(message)

            updated = replace(existing, status=status, updated_at=_utc_now_iso())
            self._runs[run_id] = updated
            self._append_many([self._run_payload(updated)])
            return updated

    def get_run(self, run_id: str) -> Optional[ExperimentRunState]:
        """Return persisted metadata for ``run_id``, or ``None`` if absent."""
        with self._lock:
            return self._runs.get(run_id)

    def list_runs(self) -> List[ExperimentRunState]:
        """Return all persisted experiment runs ordered by creation time."""
        with self._lock:
            return sorted(
                self._runs.values(),
                key=lambda run: (run.created_at, run.run_id),
            )
