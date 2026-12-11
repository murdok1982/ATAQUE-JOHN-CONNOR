"""Benchmark endpoints: queue one run and fetch its completed result.

The HTTP layer is intentionally thin (``SPEC.md REQ-40``): the request is validated by a Pydantic
schema, the run is delegated to :func:`john_connor.benchmarks.suite.run_benchmark`, and the response
is a schema projection. No NumPy math is executed in a handler.

Long-running contract
---------------------
``POST /api/v1/benchmarks/run`` returns ``202 Accepted`` with a ``run_id`` immediately and executes
the benchmark on a daemon worker thread. ``GET /api/v1/benchmarks/results/{run_id}`` returns ``404``
until the job is finished and ``200`` once the result is stored. A local single-user deployment
still needs this shape because a full 2,000-resample run is not an interactive read; the client
polls the run it created rather than holding an HTTP connection open.

Job registry
------------
The in-memory registry is process-local, thread-safe and bounded to :data:`MAX_JOBS` entries.
When it is full, a finished job is evicted first; if every job is still running the new request is
rejected with ``409`` instead of growing memory without bound. Results never touch the database or
the filesystem - this endpoint is an observation surface, not a persistence layer.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Final

import numpy as np
from fastapi import APIRouter, Depends, Path, status

from john_connor.api.deps import Role, require_role
from john_connor.api.schemas.benchmarks import (
    BenchmarkResultResponse,
    BenchmarkRunRequest,
    BenchmarkRunResponse,
    BenchmarkStatus,
)
from john_connor.api.schemas.common import ErrorEnvelope
from john_connor.benchmarks.suite import BenchmarkResult, run_benchmark
from john_connor.core.clock import SystemClock
from john_connor.core.errors import ConflictError, JCError, NotFoundError
from john_connor.core.ids import uuid7
from john_connor.core.logging import get_logger

__all__ = ["MAX_JOBS", "BenchmarkExecutionError", "router"]

_LOGGER = get_logger("john_connor.api.benchmarks")

#: Maximum number of retained jobs. Bound is part of the resource contract, not a tuning knob.
MAX_JOBS: Final[int] = 8

#: Run ids are UUIDv7 strings; the bound also accepts the 32-hex form.
_RUN_ID_PATTERN: Final[str] = r"^[0-9a-f][0-9a-f-]{31,63}$"

#: Terminal states a job can reach.
_TERMINAL: Final[frozenset[BenchmarkStatus]] = frozenset({"FINISHED", "FAILED"})


class BenchmarkExecutionError(JCError):
    """A queued benchmark completed with an internal failure."""

    code = "jc.benchmark.failed"
    http_status = 500
    title = "Benchmark Execution Failed"


@dataclass(slots=True)
class _Job:
    """Mutable job record guarded by the registry lock."""

    run_id: str
    status: BenchmarkStatus
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    result: BenchmarkResult | None = None
    error: BaseException | None = None
    worker: threading.Thread | None = None


@dataclass(slots=True)
class _JobSnapshot:
    """Immutable view of a job returned to a request handler."""

    run_id: str
    status: BenchmarkStatus
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    result: BenchmarkResult | None
    error: BaseException | None


class _BenchmarkJobRegistry:
    """Thread-safe, bounded in-memory run registry."""

    def __init__(self, limit: int = MAX_JOBS) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("registry limit must be a positive integer")
        self._limit = limit
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()

    def submit(self, request: BenchmarkRunRequest) -> _JobSnapshot:
        """Create a job, start its daemon worker and return the queued snapshot.

        Raises:
            ConflictError: The registry is full and no job has finished yet.
        """
        created_at = SystemClock().now()
        run_id = str(uuid7(SystemClock()))
        with self._lock:
            if len(self._jobs) >= self._limit:
                self._evict_finished_locked()
                if len(self._jobs) >= self._limit:
                    raise ConflictError(
                        "the benchmark registry is full of active runs",
                        {"limit": self._limit, "reason": "BENCHMARK_QUEUE_FULL"},
                    )
            job = _Job(run_id=run_id, status="QUEUED", created_at=created_at)
            self._jobs[run_id] = job
            worker = threading.Thread(
                target=self._execute,
                args=(run_id, request),
                name=f"jc-benchmark-{run_id}",
                daemon=True,
            )
            job.worker = worker
            queued = _snapshot(job)
        worker.start()
        return queued

    def snapshot(self, run_id: str) -> _JobSnapshot | None:
        """Return a consistent snapshot, or ``None`` for an unknown run id."""
        with self._lock:
            job = self._jobs.get(run_id)
            return None if job is None else _snapshot(job)

    def clear(self) -> None:
        """Drop every retained job. Used by tests; production never calls it."""
        with self._lock:
            self._jobs.clear()

    def _evict_finished_locked(self) -> None:
        """Remove the oldest terminal job. Caller holds the lock."""
        for run_id, job in list(self._jobs.items()):
            if job.status in _TERMINAL:
                del self._jobs[run_id]
                return

    def _execute(self, run_id: str, request: BenchmarkRunRequest) -> None:
        """Run one benchmark on the worker thread and store its outcome."""
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:  # pragma: no cover - eviction cannot happen while the job runs
                return
            job.status = "RUNNING"
            job.started_at = SystemClock().now()
        try:
            matrix = np.asarray(request.features, dtype=np.float64)
            result = run_benchmark(
                matrix,
                request.labels,
                request.config.to_config(),
                run_id=run_id,
                clock=SystemClock(),
            )
        except Exception as exc:  # a worker must never leak into the request thread
            with self._lock:
                job = self._jobs.get(run_id)
                if job is not None:
                    job.status = "FAILED"
                    job.error = exc
                    job.finished_at = SystemClock().now()
            _LOGGER.exception(
                "benchmark run failed",
                extra={
                    "run_id": run_id,
                    "error_code": getattr(exc, "code", "jc.internal"),
                    "error_type": type(exc).__name__,
                },
            )
            return
        with self._lock:
            job = self._jobs.get(run_id)
            if job is not None:
                job.status = "FINISHED"
                job.result = result
                job.finished_at = result.finished_at
                job.error = None


def _snapshot(job: _Job) -> _JobSnapshot:
    """Copy a mutable job into an immutable view. Caller holds (or has released) the lock."""
    return _JobSnapshot(
        run_id=job.run_id,
        status=job.status,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        result=job.result,
        error=job.error,
    )


#: Process-local registry shared by every request handled by this process.
_REGISTRY = _BenchmarkJobRegistry()

router = APIRouter(tags=["benchmarks"])

_FORBIDDEN_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "The resolved capability label cannot perform this operation.",
}
_NOT_FOUND_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "No finished benchmark result exists for this run id.",
}
_CONFLICT_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "The bounded benchmark registry has no finished slot to evict.",
}
_UNPROCESSABLE_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "The feature matrix, labels or configuration violate the schema.",
}
_INTERNAL_RESPONSE: dict[str, object] = {
    "model": ErrorEnvelope,
    "description": "The benchmark worker failed; the reason is recorded in the local log.",
}

_RESULT_PATH: Final[str] = "/benchmarks/results/{run_id}"
_RUN_PATH: Final[str] = "/benchmarks/run"


@router.post(
    _RUN_PATH,
    response_model=BenchmarkRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        status.HTTP_403_FORBIDDEN: _FORBIDDEN_RESPONSE,
        status.HTTP_409_CONFLICT: _CONFLICT_RESPONSE,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
    },
    summary="Queue one decoder benchmark (researcher).",
)
def run_benchmark_endpoint(
    body: BenchmarkRunRequest,
    _role: Annotated[Role, Depends(require_role(Role.RESEARCHER))],
) -> BenchmarkRunResponse:
    """Validate the request and enqueue it on the bounded worker registry."""
    job = _REGISTRY.submit(body)
    return BenchmarkRunResponse(
        run_id=job.run_id,
        status=job.status,
        created_at=job.created_at,
    )


@router.get(
    _RESULT_PATH,
    response_model=BenchmarkResultResponse,
    responses={
        status.HTTP_404_NOT_FOUND: _NOT_FOUND_RESPONSE,
        status.HTTP_422_UNPROCESSABLE_CONTENT: _UNPROCESSABLE_RESPONSE,
        status.HTTP_500_INTERNAL_SERVER_ERROR: _INTERNAL_RESPONSE,
    },
    summary="Read a finished benchmark result (auditor).",
)
def get_benchmark_result(
    run_id: Annotated[
        str,
        Path(
            min_length=32,
            max_length=64,
            pattern=_RUN_ID_PATTERN,
            description="Canonical UUIDv7 run identifier returned by POST /benchmarks/run.",
        ),
    ],
    _role: Annotated[Role, Depends(require_role(Role.AUDITOR))],
) -> BenchmarkResultResponse:
    """Return the stored result once the worker has finished; ``404`` while it is pending."""
    job = _REGISTRY.snapshot(run_id)
    if job is None or job.status not in _TERMINAL:
        raise NotFoundError(
            "no finished benchmark result exists for this run id",
            {"run_id": run_id, "reason": "RESULT_NOT_READY"},
        )
    if job.status == "FAILED" or job.result is None:
        raise BenchmarkExecutionError(
            "the benchmark worker failed",
            {"run_id": run_id, "reason": "WORKER_FAILED"},
        )
    return BenchmarkResultResponse.from_result(job.result)
