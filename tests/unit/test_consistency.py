"""C4: consistency bound across all workers (stale synchronous parallel)."""

import threading

from parameter_server.harness.config import ExperimentConfig, ModelConfig
from parameter_server.harness.metrics import MetricsCollector
from parameter_server.harness.progress import ProgressClock
from parameter_server.harness.worker import WorkerEmulator
from parameter_server.harness.workload import WorkloadGenerator


class FakeHandle:
    def __init__(self, done):
        self._done = done
        self.waited = False

    def done(self):
        return self._done

    def wait(self, timeout_ms=None):
        self.waited = True
        self._done = True


def make_worker(worker_id=1, progress=None):
    cfg = ExperimentConfig(model=ModelConfig(num_keys=100))
    return WorkerEmulator(worker_id, None, cfg, WorkloadGenerator(cfg), MetricsCollector(), progress=progress)


def blocked(fn, timeout_s=0.2) -> tuple[threading.Thread, threading.Event]:
    """Run fn in a thread; return it and an event set when fn returns."""
    finished = threading.Event()
    th = threading.Thread(target=lambda: (fn(), finished.set()), daemon=True)
    th.start()
    finished.wait(timeout_s)
    return th, finished


# ---------------------------------------------------------------- ProgressClock
def test_wait_until_blocks_until_every_worker_catches_up():
    clock = ProgressClock()
    for w in (1, 2):
        clock.join(w)
    clock.publish(1, 3)

    _, finished = blocked(lambda: clock.wait_until(1, 3))
    assert not finished.is_set()          # worker 2 is still at 0

    clock.publish(2, 3)
    assert finished.wait(1.0)


def test_leave_releases_waiters():
    clock = ProgressClock()
    for w in (1, 2):
        clock.join(w)
    clock.publish(1, 5)

    _, finished = blocked(lambda: clock.wait_until(1, 5))
    assert not finished.is_set()

    clock.leave(2)                        # F4: a killed worker no longer counts
    assert finished.wait(1.0)


def test_min_clock_is_the_slowest_worker():
    clock = ProgressClock()
    for w, c in ((1, 5), (2, 3)):
        clock.join(w)
        clock.publish(w, c)
    assert clock.min_clock() == 3
    clock.publish(2, 1)                   # never moves backwards
    assert clock.min_clock() == 3


# ---------------------------------------------------------------- WorkerEmulator bound
def test_eventual_never_waits_or_blocks_on_own_pushes():
    w = make_worker()
    h1, h2 = FakeHandle(False), FakeHandle(False)
    w.push_handles = {1: h1, 2: h2}
    w._wait_for_bound(3, "eventual", 0)
    assert not h1.waited and not h2.waited


def test_sequential_waits_for_own_pushes_and_publishes():
    w = make_worker()
    h1, h2 = FakeHandle(False), FakeHandle(False)
    w.push_handles = {1: h1, 2: h2}
    w._wait_for_bound(3, "sequential", 0)
    assert h1.waited and h2.waited
    assert w.clock[1] == 2 and w.progress.min_clock() == 2


def test_bounded_only_waits_for_t_minus_tau_minus_1():
    w = make_worker()
    h1, h2, h3 = FakeHandle(False), FakeHandle(False), FakeHandle(False)
    w.push_handles = {1: h1, 2: h2, 3: h3}
    w._wait_for_bound(4, "bounded", 2)    # requires only iteration 1
    assert h1.waited and not h2.waited and not h3.waited
    assert w.clock[1] == 1


def test_fast_worker_waits_for_slow_worker():
    progress = ProgressClock()
    fast, slow = make_worker(1, progress), make_worker(2, progress)
    fast.push_handles = {1: FakeHandle(True), 2: FakeHandle(True)}

    # Sequential iteration 3 needs everyone through iteration 2; the slow worker is at 0.
    _, finished = blocked(lambda: fast._wait_for_bound(3, "sequential", 0))
    assert not finished.is_set()

    progress.publish(2, 2)                # slow worker catches up
    assert finished.wait(1.0)


def test_bounded_lets_fast_worker_run_tau_ahead():
    progress = ProgressClock()
    fast, slow = make_worker(1, progress), make_worker(2, progress)
    fast.push_handles = {i: FakeHandle(True) for i in range(1, 4)}

    # tau = 2: iteration 3 needs everyone through iteration 0 -> no wait although slow is at 0.
    _, finished = blocked(lambda: fast._wait_for_bound(3, "bounded", 2))
    assert finished.is_set()

    # Iteration 4 needs everyone through iteration 1 -> waits for the slow worker.
    _, finished = blocked(lambda: fast._wait_for_bound(4, "bounded", 2))
    assert not finished.is_set()
    progress.publish(2, 1)
    assert finished.wait(1.0)
