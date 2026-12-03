"""Unit tests for ``TaskRecord``."""

import threading

import pytest

from parameter_server.exceptions import DependencyFailed, InvalidArgument, Timeout
from parameter_server.models.task_id import TaskId
from parameter_server.tasks.task import TaskRecord, TaskStatus


def tid(n: int) -> TaskId:
    return TaskId(0, n)


def run_in_thread(record: TaskRecord) -> threading.Thread:
    t = threading.Thread(target=record.execute, daemon=True)
    t.start()
    return t


class TestBasics:
    def test_new_record_is_pending_and_not_done(self):
        r = TaskRecord(tid(1), lambda: 42)
        assert r.status is TaskStatus.PENDING
        assert not r.done()

    def test_execute_stores_result(self):
        r = TaskRecord(tid(1), lambda: 42)
        r.execute()
        assert r.done()
        assert r.status is TaskStatus.COMPLETED
        assert r.wait() == 42

    def test_exception_from_fn_is_raised_by_wait(self):
        def boom():
            raise ValueError("update rule exploded")

        r = TaskRecord(tid(1), boom)
        r.execute()  # must not raise
        assert r.status is TaskStatus.FAILED
        with pytest.raises(ValueError, match="exploded"):
            r.wait()
        with pytest.raises(ValueError):  # and again: the error is sticky
            r.wait()

    def test_execute_runs_fn_only_once(self):
        calls = []
        r = TaskRecord(tid(1), lambda: calls.append(1))
        r.execute()
        r.execute()
        assert calls == [1]

    def test_deps_are_stored_as_tuple(self):
        r = TaskRecord(tid(3), lambda: None, [tid(1), tid(2)])
        assert r.deps == (tid(1), tid(2))


class TestValidation:
    def test_rejects_non_taskid(self):
        with pytest.raises(InvalidArgument):
            TaskRecord((0, 1), lambda: None)  # type: ignore[arg-type]

    def test_rejects_non_callable(self):
        with pytest.raises(InvalidArgument):
            TaskRecord(tid(1), 42)  # type: ignore[arg-type]

    def test_rejects_non_taskid_dependency(self):
        with pytest.raises(InvalidArgument):
            TaskRecord(tid(2), lambda: None, ["handle"])  # type: ignore[list-item]

    @pytest.mark.parametrize("bad", [-1, "10", True])
    def test_rejects_bad_timeout(self, bad):
        r = TaskRecord(tid(1), lambda: 1)
        r.execute()
        with pytest.raises(InvalidArgument):
            r.wait(bad)


class TestWaitAndTimeout:
    def test_timeout_raises_and_task_keeps_running(self):
        gate = threading.Event()
        r = TaskRecord(tid(1), lambda: (gate.wait(5), "done")[1])
        t = run_in_thread(r)

        with pytest.raises(Timeout):
            r.wait(timeout_ms=20)
        assert r.status is TaskStatus.RUNNING  # the timeout did not cancel it

        gate.set()
        assert r.wait(timeout_ms=2000) == "done"  # calling wait again is legal
        t.join(2)

    def test_zero_timeout_on_unfinished_task(self):
        r = TaskRecord(tid(1), lambda: 1)
        with pytest.raises(Timeout):
            r.wait(timeout_ms=0)

    def test_zero_timeout_on_finished_task_returns(self):
        r = TaskRecord(tid(1), lambda: 1)
        r.execute()
        assert r.wait(timeout_ms=0) == 1

    def test_many_waiters_all_get_the_result(self):
        gate = threading.Event()
        r = TaskRecord(tid(1), lambda: (gate.wait(5), "x")[1])
        results, lock = [], threading.Lock()

        def waiter():
            value = r.wait(timeout_ms=5000)
            with lock:
                results.append(value)

        waiters = [threading.Thread(target=waiter) for _ in range(10)]
        for w in waiters:
            w.start()
        run_in_thread(r)
        gate.set()
        for w in waiters:
            w.join(5)
        assert results == ["x"] * 10


class TestDependencyFailure:
    def test_dependency_failed_task_never_runs(self):
        calls = []
        r = TaskRecord(tid(2), lambda: calls.append(1), [tid(1)])
        assert r.mark_dependency_failed(tid(1)) is True
        r.execute()  # must be a no-op now
        assert calls == []
        assert r.status is TaskStatus.FAILED
        with pytest.raises(DependencyFailed):
            r.wait(timeout_ms=0)

    def test_cannot_fail_a_finished_task(self):
        r = TaskRecord(tid(1), lambda: "ok")
        r.execute()
        assert r.mark_dependency_failed(tid(0)) is False
        assert r.wait() == "ok"

    def test_cannot_fail_a_running_task(self):
        started, gate = threading.Event(), threading.Event()

        def slow():
            started.set()
            gate.wait(5)
            return "ok"

        r = TaskRecord(tid(1), slow)
        run_in_thread(r)
        assert started.wait(2)
        assert r.mark_dependency_failed(tid(0)) is False
        gate.set()
        assert r.wait(timeout_ms=2000) == "ok"

    def test_fail_and_execute_race_never_both_happen(self):
        # Whichever wins, the outcome must be consistent: fn ran <=> COMPLETED.
        for i in range(300):
            ran = []
            r = TaskRecord(tid(i), lambda: ran.append(1))
            barrier = threading.Barrier(2)

            def do_execute():
                barrier.wait()
                r.execute()

            def do_fail():
                barrier.wait()
                r.mark_dependency_failed(tid(10_000))

            threads = [
                threading.Thread(target=do_execute),
                threading.Thread(target=do_fail),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(2)

            assert r.done()
            if ran:
                assert r.status is TaskStatus.COMPLETED
            else:
                assert r.status is TaskStatus.FAILED
                assert isinstance(r.error, DependencyFailed)
