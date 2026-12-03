"""C4 consistency bound across all workers (stale synchronous parallel, Ho et al. 2013).

A shared vector clock {worker_id: c}: worker k's pushes 1..c are all applied.  Iteration t may
start only once every worker's entry is >= t - tau - 1 (Section 2.6 "Consistency models"):
  tau = 0  -> sequential: everyone moves in lock-step
  0 < tau  -> bounded delay: the fastest worker is at most tau iterations ahead of the slowest
  tau = oo -> eventual: nobody waits

The emulated workers are threads in the driver process, so the clock is a shared object.  With
workers in separate processes it would live on the manager behind one RPC.
"""

import threading

from parameter_server.models.vector_clock import dominates


class ProgressClock:
    def __init__(self) -> None:
        self._clock: dict[int, int] = {}
        self._cond = threading.Condition()

    def join(self, worker_id: int) -> None:
        with self._cond:
            self._clock.setdefault(worker_id, 0)

    def leave(self, worker_id: int) -> None:
        """A finished or killed worker must not hold the others back (F4)."""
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
                lambda: worker_id not in self._clock
                or dominates(self._clock, {k: required for k in self._clock})
            )

    def min_clock(self) -> int:
        """Progress of the slowest worker still running."""
        with self._cond:
            return min(self._clock.values(), default=0)
