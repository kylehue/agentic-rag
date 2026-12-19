from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.utils.events import Event, EventBus

ProcessJob = Callable[["Job"], Awaitable[None]]

# Job statuses. A job ends in exactly one of the last three.
QUEUED, RUNNING, DONE, ERROR, CANCELLED = (
    "queued",
    "running",
    "done",
    "error",
    "cancelled",
)
FINISHED = frozenset({DONE, ERROR, CANCELLED})


@dataclass
class Job:
    """A unit of background work: an id, a status, an event bus, and a payload.

    `group` is an optional shared key (e.g. a chat id) used to find related
    jobs and to bound their concurrency; `payload` is the work itself,
    interpreted by the processor, and is released once the job finishes (it
    can be large, like an uploaded file). `label` is a short name for the job
    that outlives the payload.
    """

    job_id: str
    events: EventBus
    payload: Any
    group: str | None = None
    status: str = QUEUED
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    label: str = ""
    process: ProcessJob | None = field(default=None, repr=False)


class JobQueue:
    """An in-process job queue with per-group concurrency.

    Each job runs in its own task, and at most `workers` jobs of one group run
    at a time (so one chat's big upload doesn't hold up another chat). The
    queue owns ordering, concurrency, the registry, and status transitions.
    It publishes no domain events itself, except the terminal `error_event`
    when a job raises or is cancelled, so every job's event stream ends.

    Finished jobs stay listed for `finished_ttl` seconds, then are dropped.
    """

    def __init__(
        self,
        *,
        process_job: ProcessJob | None = None,
        events: Callable[[], EventBus],
        workers: int = 1,
        error_event: Callable[[BaseException], Event] | None = None,
        finished_ttl: float = 3600.0,
    ) -> None:
        self._process_job = process_job
        self._events = events
        self._workers = max(1, workers)
        self._error_event = error_event
        self._finished_ttl = finished_ttl
        self._jobs: dict[str, Job] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._semaphores: dict[str | None, asyncio.Semaphore] = {}
        self._pending: list[Job] = []
        self._started = False
        self._idle: asyncio.Event | None = None

    # --- registry ---

    def enqueue(
        self,
        payload: Any,
        group: str | None = None,
        *,
        label: str = "",
        process: ProcessJob | None = None,
    ) -> Job:
        """Register a job (with a fresh event bus) and schedule it.

        `process` overrides the queue's default processor for this job, so a
        shared queue can run jobs for different services.
        """
        self._prune()
        job = Job(
            job_id=uuid.uuid4().hex,
            events=self._events(),
            payload=payload,
            group=group,
            label=label,
            process=process or self._process_job,
        )
        if job.process is None:
            raise ValueError("No processor for this job.")
        self._jobs[job.job_id] = job
        if self._started:
            self._spawn(job)
        else:
            self._pending.append(job)
        return job

    def get(self, job_id: str) -> Job | None:
        self._prune()
        return self._jobs.get(job_id)

    def jobs(self, group: str | None = None) -> list[Job]:
        """All registered jobs, or just those sharing `group` when given."""
        self._prune()
        if group is None:
            return list(self._jobs.values())
        return [job for job in self._jobs.values() if job.group == group]

    def has_active(self, group: str) -> bool:
        """Whether any job of the group is queued or running."""
        return any(
            job.group == group and job.status not in FINISHED
            for job in self._jobs.values()
        )

    def forget(self, group: str) -> None:
        """Drop a group's finished jobs from the registry."""
        for job_id, job in list(self._jobs.items()):
            if job.group == group and job.status in FINISHED:
                del self._jobs[job_id]

    # --- lifecycle ---

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        pending, self._pending = self._pending, []
        for job in pending:
            self._spawn(job)

    async def join(self) -> None:
        """Wait until every scheduled job has finished (tests)."""
        while self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)

    async def cancel(self, group: str | None = None) -> None:
        """Cancel the queued and running jobs (of one group, or all) and wait
        for them to wind down. Each gets a terminal error event."""
        tasks = [
            task
            for job_id, task in self._tasks.items()
            if group is None or self._jobs[job_id].group == group
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if group is None:
            for job in self._pending:
                self._finish(job, CANCELLED, asyncio.CancelledError())
            self._pending = []

    async def stop(self) -> None:
        await self.cancel()
        self._started = False

    # --- internals ---

    def _spawn(self, job: Job) -> None:
        task = asyncio.create_task(self._run(job))
        self._tasks[job.job_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(job.job_id, None))

    async def _run(self, job: Job) -> None:
        semaphore = self._semaphores.get(job.group)
        if semaphore is None:
            semaphore = self._semaphores[job.group] = asyncio.Semaphore(self._workers)
        try:
            async with semaphore:
                job.status = RUNNING
                assert job.process is not None
                await job.process(job)
        except asyncio.CancelledError as exc:
            self._finish(job, CANCELLED, exc)
            raise
        except Exception as exc:
            self._finish(job, ERROR, exc)
        else:
            self._finish(job, DONE if job.status == RUNNING else job.status, None)

    def _finish(self, job: Job, status: str, exc: BaseException | None) -> None:
        job.status = status
        job.finished_at = time.time()
        job.payload = None
        job.process = None
        if (
            exc is not None
            and self._error_event is not None
            and not job.events.finished
        ):
            job.events.publish(self._error_event(exc))

    def _prune(self) -> None:
        cutoff = time.time() - self._finished_ttl
        for job_id, job in list(self._jobs.items()):
            if job.finished_at is not None and job.finished_at < cutoff:
                del self._jobs[job_id]
