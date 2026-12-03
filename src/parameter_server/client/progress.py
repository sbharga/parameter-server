"""The global progress vector clock used by the consistency models."""

import threading

from parameter_server.models.vector_clock import dominates


class ProgressClock:
    """Vector clock of completed iterations, one entry per worker, shared by all clients."""

    def __init__(self) -> None:
        self._clock: dict[int, int] = {}
        self._cond = threading.Condition()

    def join(self, worker_id: int) -> None:
        """Start tracking a worker, at iteration 0."""

        with self._cond:
            self._clock.setdefault(worker_id, 0)

    def leave(self, worker_id: int) -> None:
        """A finished or killed worker must not hold the others back."""

        with self._cond:
            self._clock.pop(worker_id, None)
            self._cond.notify_all()

    def publish(self, worker_id: int, completed: int) -> None:
        """Record that ``worker_id`` has completed iterations 1..completed (never moves backwards)."""

        with self._cond:
            if worker_id in self._clock:
                self._clock[worker_id] = max(self._clock[worker_id], completed)
                self._cond.notify_all()

    def wait_until(self, worker_id: int, required: int) -> None:
        """Block until every worker's entry is >= required, or ``worker_id`` has left."""

        with self._cond:
            self._cond.wait_for(
                lambda: (
                    worker_id not in self._clock
                    or dominates(self._clock, {k: required for k in self._clock})
                )
            )

    def min_clock(self) -> int:
        """Progress of the slowest worker still running."""

        with self._cond:
            return min(self._clock.values(), default=0)
