"""C4: consistency models, enforced by the client library (task deps + progress vector clock)."""

import threading

from parameter_server import KeyRange, ServerCore
from parameter_server.client import ParameterServerClient
from parameter_server.client.progress import ProgressClock


def blocked(fn, timeout_s=0.2) -> threading.Event:
    """Run fn in a thread; return an event that is set when fn returns."""
    finished = threading.Event()
    threading.Thread(target=lambda: (fn(), finished.set()), daemon=True).start()
    finished.wait(timeout_s)
    return finished


def make_clients(core, n, progress=None):
    progress = progress or ProgressClock()
    return progress, [ParameterServerClient(core, worker_id=w, progress=progress) for w in range(1, n + 1)]


def run_iteration(client, t, mode="eventual", tau=0):
    """One pull -> push cycle on key 0, then publish progress (the push is acked)."""
    hp = client.pull(KeyRange(0, 1), iteration=t, consistency=mode, tau=tau)
    hp.wait(1000)
    client.push(hp, [1.0], deps=[hp], iteration=t)
    client.flush()


# ---------------------------------------------------------------- ProgressClock
def test_wait_until_blocks_until_every_worker_catches_up():
    clock = ProgressClock()
    for w in (1, 2):
        clock.join(w)
    clock.publish(1, 3)

    finished = blocked(lambda: clock.wait_until(1, 3))
    assert not finished.is_set()          # worker 2 is still at 0

    clock.publish(2, 3)
    assert finished.wait(1.0)


def test_leave_releases_waiters():
    clock = ProgressClock()
    for w in (1, 2):
        clock.join(w)
    clock.publish(1, 5)

    finished = blocked(lambda: clock.wait_until(1, 5))
    assert not finished.is_set()

    clock.leave(2)                        # a killed worker no longer counts
    assert finished.wait(1.0)


def test_min_clock_is_the_slowest_worker():
    clock = ProgressClock()
    for w, c in ((1, 5), (2, 3)):
        clock.join(w)
        clock.publish(w, c)
    assert clock.min_clock() == 3
    clock.publish(2, 1)                   # never moves backwards
    assert clock.min_clock() == 3


# ---------------------------------------------------------------- client-side bound
def test_acked_pushes_advance_the_clients_clock_entry():
    with ServerCore() as core:
        progress, (c1,) = make_clients(core, 1)
        for t in (1, 2, 3):
            run_iteration(c1, t)
        c1.flush()
        assert progress.min_clock() == 3


def test_eventual_never_waits_for_other_workers():
    with ServerCore() as core:
        _, (fast, _slow) = make_clients(core, 2)
        for t in range(1, 6):             # the slow worker never starts
            assert blocked(lambda: run_iteration(fast, t)).is_set()


def test_sequential_fast_worker_waits_for_slow_worker():
    with ServerCore() as core:
        _, (fast, slow) = make_clients(core, 2)
        run_iteration(fast, 1, "sequential")

        # Iteration 2 needs everyone through iteration 1; the slow worker is at 0.
        finished = blocked(lambda: run_iteration(fast, 2, "sequential"))
        assert not finished.is_set()

        run_iteration(slow, 1, "sequential")
        assert finished.wait(1.0)


def test_bounded_lets_fast_worker_run_tau_ahead():
    with ServerCore() as core:
        _, (fast, slow) = make_clients(core, 2)
        tau = 2
        # Iterations 1..3 need everyone through iteration <= 0: no waiting although slow is at 0.
        for t in (1, 2, 3):
            assert blocked(lambda: run_iteration(fast, t, "bounded", tau)).is_set()

        # Iteration 4 needs everyone through iteration 1 -> waits for the slow worker.
        finished = blocked(lambda: run_iteration(fast, 4, "bounded", tau))
        assert not finished.is_set()
        run_iteration(slow, 1, "bounded", tau)
        assert finished.wait(1.0)


def test_pull_depends_on_own_push_of_t_minus_tau_minus_1():
    with ServerCore() as core:
        _, (c1,) = make_clients(core, 1)
        run_iteration(c1, 1, "sequential")
        hp = c1.pull(KeyRange(0, 1), iteration=2, consistency="sequential")
        # The push of iteration 1 is declared as a task dependency of the pull (A3).
        push_1 = c1._pushes[1][0]
        assert push_1.task_id in hp._record.deps


def test_leaving_worker_releases_the_others():
    with ServerCore() as core:
        _, (fast, slow) = make_clients(core, 2)
        run_iteration(fast, 1, "sequential")
        finished = blocked(lambda: run_iteration(fast, 2, "sequential"))
        assert not finished.is_set()

        slow.leave()                      # e.g. kill_worker
        assert finished.wait(1.0)


def test_read_only_client_does_not_hold_workers_back():
    with ServerCore() as core:
        progress, (worker,) = make_clients(core, 1)
        observer = ParameterServerClient(core, worker_id=0)   # private clock
        observer.pull(KeyRange(0, 1)).wait(1000)
        run_iteration(worker, 1, "sequential")
        assert blocked(lambda: run_iteration(worker, 2, "sequential")).is_set()
        assert 0 not in progress._clock
