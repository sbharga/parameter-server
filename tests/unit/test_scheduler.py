"""Unit tests for ``TaskScheduler``."""

import re
import threading
import time

import pytest

from parameter_server.exceptions import DependencyFailed, InvalidArgument, Unavailable
from parameter_server.models.task_id import TaskId
from parameter_server.tasks.scheduler import TaskScheduler
from parameter_server.tasks.task import TaskRecord, TaskStatus

WAIT_MS = 5000


def tid(n: int, worker: int = 0) -> TaskId:
    return TaskId(worker, n)


def eventually(condition, timeout_s: float = 5.0) -> bool:
    """Poll ``condition`` until true.  The scheduler processes a finished task
    on its pool thread just *after* the task's done-event fires, so bookkeeping
    checks need a short grace period."""

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


def gated(gate: threading.Event, value=None, log=None, name=None):
    """A task body that blocks until ``gate`` is set."""

    def fn():
        assert gate.wait(5), "gate never opened"
        if log is not None:
            log.append(name)
        return value

    return fn


def boom():
    raise RuntimeError("task failed on purpose")


@pytest.fixture
def sched():
    s = TaskScheduler(max_workers=4)
    yield s
    s.shutdown(wait=True)


class TestRunning:
    def test_task_without_deps_runs(self, sched):
        r = sched.submit(TaskRecord(tid(1), lambda: "a"))
        assert r.wait(WAIT_MS) == "a"

    def test_dependent_does_not_run_before_dependency(self, sched):
        gate, log = threading.Event(), []
        a = sched.submit(TaskRecord(tid(1), gated(gate, "A", log, "a")))
        b = sched.submit(TaskRecord(tid(2), lambda: log.append("b") or "B", [tid(1)]))

        time.sleep(0.1)
        assert not b.done() and log == []
        assert sched.status_of(tid(2)) is TaskStatus.PENDING

        gate.set()
        assert b.wait(WAIT_MS) == "B"
        assert a.wait(WAIT_MS) == "A"
        assert log == ["a", "b"]

    def test_waits_for_all_dependencies(self, sched):
        g1, g2, log = threading.Event(), threading.Event(), []
        sched.submit(TaskRecord(tid(1), gated(g1, log=log, name="1")))
        sched.submit(TaskRecord(tid(2), gated(g2, log=log, name="2")))
        c = sched.submit(TaskRecord(tid(3), lambda: log.append("3"), [tid(1), tid(2)]))

        g1.set()
        assert eventually(lambda: log == ["1"])
        time.sleep(0.05)
        assert not c.done()

        g2.set()
        c.wait(WAIT_MS)
        assert log == ["1", "2", "3"]

    def test_diamond_dependencies(self, sched):
        #     1
        #    / \
        #   2   3
        #    \ /
        #     4
        log, lock = [], threading.Lock()

        def note(name):
            def fn():
                with lock:
                    log.append(name)

            return fn

        gate = threading.Event()
        sched.submit(TaskRecord(tid(1), gated(gate, log=log, name="1")))
        sched.submit(TaskRecord(tid(2), note("2"), [tid(1)]))
        sched.submit(TaskRecord(tid(3), note("3"), [tid(1)]))
        last = sched.submit(TaskRecord(tid(4), note("4"), [tid(2), tid(3)]))
        gate.set()
        last.wait(WAIT_MS)
        assert log[0] == "1" and log[-1] == "4" and sorted(log[1:3]) == ["2", "3"]

    def test_dependency_already_completed(self, sched):
        sched.submit(TaskRecord(tid(1), lambda: 1)).wait(WAIT_MS)
        assert eventually(lambda: sched.status_of(tid(1)) is TaskStatus.COMPLETED)
        b = sched.submit(TaskRecord(tid(2), lambda: 2, [tid(1)]))
        assert b.wait(WAIT_MS) == 2

    def test_long_chain_runs_in_order(self, sched):
        log = []
        prev = None
        for i in range(500):
            deps = [prev] if prev else []
            last = sched.submit(TaskRecord(tid(i), lambda i=i: log.append(i), deps))
            prev = tid(i)
        last.wait(WAIT_MS)
        assert log == list(range(500))

    def test_small_pool_does_not_deadlock(self):
        # 2 threads, 20 independent chains of 25: tasks only reach the pool
        # when ready, so nothing ever blocks a pool thread.
        with TaskScheduler(max_workers=2) as s:
            tails = []
            for chain in range(20):
                prev = None
                for step in range(25):
                    t = tid(step, worker=chain)
                    r = s.submit(TaskRecord(t, lambda: None, [prev] if prev else []))
                    prev = t
                tails.append(r)
            for r in tails:
                r.wait(WAIT_MS)


class TestFailure:
    def test_failed_dependency_fails_dependent_without_running_it(self, sched):
        gate, ran = threading.Event(), []
        sched.submit(TaskRecord(tid(1), lambda: (gate.wait(5), boom())))
        b = sched.submit(TaskRecord(tid(2), lambda: ran.append(1), [tid(1)]))
        gate.set()
        with pytest.raises(DependencyFailed, match=re.escape(str(tid(1)))):
            b.wait(WAIT_MS)
        assert ran == []

    def test_dependency_already_failed_at_submit(self, sched):
        a = sched.submit(TaskRecord(tid(1), boom))
        with pytest.raises(RuntimeError):
            a.wait(WAIT_MS)
        ran = []
        b = sched.submit(TaskRecord(tid(2), lambda: ran.append(1), [tid(1)]))
        with pytest.raises(DependencyFailed):
            b.wait(WAIT_MS)
        assert ran == []

    def test_failure_cascades_transitively(self, sched):
        gate, ran = threading.Event(), []
        sched.submit(TaskRecord(tid(1), lambda: (gate.wait(5), boom())))
        sched.submit(TaskRecord(tid(2), lambda: ran.append(2), [tid(1)]))
        c = sched.submit(TaskRecord(tid(3), lambda: ran.append(3), [tid(2)]))
        gate.set()
        with pytest.raises(DependencyFailed):
            c.wait(WAIT_MS)
        assert ran == []

    def test_cascade_over_very_long_chain_has_no_recursion_error(self, sched):
        gate, ran = threading.Event(), []
        sched.submit(TaskRecord(tid(0), lambda: (gate.wait(5), boom())))
        for i in range(1, 3001):
            sched.submit(TaskRecord(tid(i), lambda: ran.append(1), [tid(i - 1)]))
        gate.set()
        assert eventually(lambda: sched.status_of(tid(3000)) is TaskStatus.FAILED)
        assert ran == []
        assert sched.in_flight == 0

    def test_one_failed_dep_of_two_fails_child_even_if_other_succeeds(self, sched):
        g_ok, g_bad, ran = threading.Event(), threading.Event(), []
        sched.submit(TaskRecord(tid(1), gated(g_ok, "ok")))
        sched.submit(TaskRecord(tid(2), lambda: (g_bad.wait(5), boom())))
        c = sched.submit(TaskRecord(tid(3), lambda: ran.append(1), [tid(1), tid(2)]))
        g_bad.set()
        with pytest.raises(DependencyFailed):
            c.wait(WAIT_MS)
        g_ok.set()
        assert eventually(lambda: sched.status_of(tid(1)) is TaskStatus.COMPLETED)
        time.sleep(0.05)
        assert ran == []

    def test_failed_id_may_be_resubmitted(self, sched):
        first = sched.submit(TaskRecord(tid(1), boom))
        with pytest.raises(RuntimeError):
            first.wait(WAIT_MS)
        # Resubmitting straight away must work even if the pool thread has not
        # reported back yet.
        retry = sched.submit(TaskRecord(tid(1), lambda: "second try"))
        assert retry.wait(WAIT_MS) == "second try"


class TestValidation:
    def test_unknown_dependency_rejected_and_nothing_registered(self, sched):
        with pytest.raises(InvalidArgument, match="unknown"):
            sched.submit(TaskRecord(tid(2), lambda: None, [tid(999)]))
        assert sched.status_of(tid(2)) is None
        assert sched.in_flight == 0

    def test_self_dependency_rejected(self, sched):
        with pytest.raises(InvalidArgument, match="itself"):
            sched.submit(TaskRecord(tid(1), lambda: None, [tid(1)]))
        assert sched.status_of(tid(1)) is None

    def test_duplicate_in_flight_id_rejected(self, sched):
        gate = threading.Event()
        original = sched.submit(TaskRecord(tid(1), gated(gate, "original")))
        with pytest.raises(InvalidArgument, match="in flight"):
            sched.submit(TaskRecord(tid(1), lambda: "imposter"))
        gate.set()
        assert original.wait(WAIT_MS) == "original"

    def test_duplicate_completed_id_rejected(self, sched):
        sched.submit(TaskRecord(tid(1), lambda: 1)).wait(WAIT_MS)
        assert eventually(lambda: sched.status_of(tid(1)) is TaskStatus.COMPLETED)
        with pytest.raises(InvalidArgument, match="completed"):
            sched.submit(TaskRecord(tid(1), lambda: 2))

    def test_rejects_non_record(self, sched):
        with pytest.raises(InvalidArgument):
            sched.submit(lambda: None)  # type: ignore[arg-type]


class TestBookkeeping:
    def test_finished_tasks_are_released(self, sched):
        r = sched.submit(TaskRecord(tid(1), lambda: "big result"))
        assert r.wait(WAIT_MS) == "big result"
        assert eventually(lambda: sched.in_flight == 0)
        assert sched.get_task(tid(1)) is None  # scheduler dropped its reference
        assert sched.status_of(tid(1)) is TaskStatus.COMPLETED
        assert r.wait(0) == "big result"  # the caller's record still works

    def test_status_of_unknown_is_none(self, sched):
        assert sched.status_of(tid(42)) is None


class TestShutdown:
    def test_pending_tasks_fail_with_unavailable(self):
        s = TaskScheduler(max_workers=2)
        gate = threading.Event()
        running = s.submit(TaskRecord(tid(1), gated(gate, "finished")))
        pending = s.submit(TaskRecord(tid(2), lambda: "never", [tid(1)]))

        threading.Timer(0.1, gate.set).start()
        s.shutdown(wait=True)

        assert running.wait(0) == "finished"  # started work is allowed to finish
        with pytest.raises(Unavailable):
            pending.wait(0)

    def test_submit_after_shutdown_raises_unavailable(self):
        s = TaskScheduler(max_workers=1)
        s.shutdown()
        with pytest.raises(Unavailable):
            s.submit(TaskRecord(tid(1), lambda: None))

    def test_shutdown_is_idempotent(self):
        s = TaskScheduler(max_workers=1)
        s.shutdown()
        s.shutdown()

    @pytest.mark.parametrize("bad", [0, -1, 1.5, True])
    def test_rejects_bad_max_workers(self, bad):
        with pytest.raises(InvalidArgument):
            TaskScheduler(max_workers=bad)
