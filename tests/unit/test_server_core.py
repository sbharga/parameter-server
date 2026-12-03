"""Unit tests for ``ServerCore``."""

import math
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from parameter_server.core.operations import add_update_rule, sgd_update_rule
from parameter_server.core.server_core import ServerCore
from parameter_server.exceptions import DependencyFailed, InvalidArgument, Unavailable
from parameter_server.models.keys import KeyList, KeyRange
from parameter_server.models.task_id import TaskId
from parameter_server.models.values import Ack, Values
from parameter_server.tasks.task import TaskRecord, TaskStatus

WAIT_MS = 5000
LR = 0.1


def tid(n: int, worker: int = 1) -> TaskId:
    return TaskId(worker, n)


@pytest.fixture
def core():
    c = ServerCore(width=2, learning_rate=LR, default_value=0.0, max_workers=4)
    yield c
    c.shutdown(wait=True)


def gate_task(core: ServerCore, gate: threading.Event, task_id: TaskId) -> TaskRecord:
    """Submit a do-nothing task that finishes only when ``gate`` is set; used as
    a dependency to hold other tasks back."""

    return core.scheduler.submit(TaskRecord(task_id, lambda: gate.wait(5)))


def failing_task(core: ServerCore, task_id: TaskId) -> TaskRecord:
    def boom():
        raise RuntimeError("upstream failure")

    return core.scheduler.submit(TaskRecord(task_id, boom))


class TestPullAndPush:
    def test_absent_keys_read_as_initial_value(self, core):
        v = core.submit_pull(tid(1), KeyList([5, 9])).wait(WAIT_MS)
        assert isinstance(v, Values)
        assert v.keys == [5, 9] and v.data == [0.0, 0.0, 0.0, 0.0] and v.width == 2

    def test_push_applies_sgd_then_pull_sees_it(self, core):
        ack = core.submit_push(tid(1), KeyList([7]), [1.0, -2.0], iteration=1).wait(
            WAIT_MS
        )
        assert isinstance(ack, Ack) and ack.duplicate is False
        v = core.submit_pull(tid(2), KeyList([7])).wait(WAIT_MS)
        assert v.data == pytest.approx([-LR * 1.0, LR * 2.0])

    def test_ack_clock_records_worker_iteration(self, core):
        ack = core.submit_push(
            tid(1, worker=3), KeyList([0]), [1.0, 1.0], iteration=4
        ).wait(WAIT_MS)
        assert ack.clock[3] == 4

    def test_empty_range_pull_and_push(self, core):
        assert core.submit_pull(tid(1), KeyRange(5, 5)).wait(WAIT_MS).data == []
        assert (
            core.submit_push(tid(2), KeyRange(5, 5), []).wait(WAIT_MS).duplicate
            is False
        )

    def test_ranges_and_lists_agree(self):
        """'ranges and key lists agree'."""

        grads = [float(i) for i in range(20)]  # 10 keys * width 2
        with (
            ServerCore(width=2, learning_rate=LR) as a,
            ServerCore(width=2, learning_rate=LR) as b,
        ):
            a.submit_push(tid(1), KeyRange(10, 20), grads).wait(WAIT_MS)
            b.submit_push(tid(1), KeyList(list(range(10, 20))), grads).wait(WAIT_MS)
            va = a.submit_pull(tid(2), KeyRange(10, 20)).wait(WAIT_MS)
            vb = b.submit_pull(tid(2), KeyList(list(range(10, 20)))).wait(WAIT_MS)
        assert va.keys == vb.keys and va.data == vb.data


class TestEagerValidation:
    """Malformed requests raise INVALID_ARGUMENT from the submit call itself."""

    def test_length_mismatch(self, core):
        with pytest.raises(InvalidArgument, match="length mismatch"):
            core.submit_push(tid(1), KeyList([1, 2]), [1.0, 2.0, 3.0])  # needs 4
        assert core.status_of(tid(1)) is None  # nothing was scheduled

    def test_non_finite_gradient(self, core):
        with pytest.raises(InvalidArgument):
            core.submit_push(tid(1), KeyList([1]), [float("nan"), 0.0])

    @pytest.mark.parametrize("bad_keys", [[1, 2], (0, 10), "0:10", None])
    def test_keys_must_be_keyspec(self, core, bad_keys):
        with pytest.raises(InvalidArgument):
            core.submit_pull(tid(1), bad_keys)
        with pytest.raises(InvalidArgument):
            core.submit_push(tid(2), bad_keys, [])

    def test_unknown_dependency(self, core):
        with pytest.raises(InvalidArgument, match="unknown"):
            core.submit_pull(tid(1), KeyList([1]), dep_ids=[tid(99)])

    def test_reused_pull_id(self, core):
        core.submit_pull(tid(1), KeyList([1])).wait(WAIT_MS)
        with pytest.raises(InvalidArgument):
            core.submit_pull(tid(1), KeyList([1]))


class TestDependencies:
    def test_push_waits_for_its_dependency(self, core):
        """Dependencies are honoured -- the push is not applied early."""

        gate = threading.Event()
        gate_task(core, gate, tid(100))
        push = core.submit_push(tid(1), KeyList([3]), [10.0, 10.0], dep_ids=[tid(100)])

        before = core.submit_pull(tid(2), KeyList([3])).wait(WAIT_MS)
        assert before.data == [0.0, 0.0] and not push.done()

        gate.set()
        push.wait(WAIT_MS)
        after = core.submit_pull(tid(3), KeyList([3])).wait(WAIT_MS)
        assert after.data == pytest.approx([-1.0, -1.0])

    def test_pull_then_dependent_push(self, core):
        hp = core.submit_pull(tid(1), KeyRange(0, 3))
        hq = core.submit_push(
            tid(2), KeyRange(0, 3), [1.0] * 6, dep_ids=[tid(1)], iteration=1
        )
        assert hp.wait(WAIT_MS).data == [0.0] * 6  # pull ran before the push
        hq.wait(WAIT_MS)

    def test_failed_dependency_means_push_never_applies(self, core):
        failing_task(core, tid(100))
        push = core.submit_push(tid(1), KeyList([4]), [5.0, 5.0], dep_ids=[tid(100)])
        with pytest.raises(DependencyFailed):
            push.wait(WAIT_MS)
        assert core.submit_pull(tid(2), KeyList([4])).wait(WAIT_MS).data == [0.0, 0.0]
        assert core.applied_push_count() == 0


class TestIdempotence:
    def test_sequential_retry_is_suppressed(self, core):
        first = core.submit_push(tid(7), KeyList([1]), [1.0, 1.0], iteration=1).wait(
            WAIT_MS
        )
        retry = core.submit_push(tid(7), KeyList([1]), [1.0, 1.0], iteration=1).wait(
            WAIT_MS
        )

        assert first.duplicate is False and retry.duplicate is True
        assert retry.task_id == first.task_id and retry.clock == first.clock
        v = core.submit_pull(tid(8), KeyList([1])).wait(WAIT_MS)
        assert v.data == pytest.approx([-LR, -LR])  # applied exactly once

    def test_retry_while_original_pending_returns_original(self, core):
        gate = threading.Event()
        gate_task(core, gate, tid(100))
        original = core.submit_push(
            tid(7), KeyList([1]), [1.0, 1.0], dep_ids=[tid(100)]
        )
        retry = core.submit_push(tid(7), KeyList([1]), [1.0, 1.0], dep_ids=[tid(100)])
        assert retry is original

        gate.set()
        original.wait(WAIT_MS)
        v = core.submit_pull(tid(8), KeyList([1])).wait(WAIT_MS)
        assert v.data == pytest.approx([-LR, -LR])
        assert core.applied_push_count() == 1

    def test_concurrent_retries_apply_once(self, core):
        def retry(_):
            return core.submit_push(
                tid(7), KeyRange(0, 4), [1.0] * 8, iteration=1
            ).wait(WAIT_MS)

        with ThreadPoolExecutor(max_workers=16) as pool:
            acks = list(pool.map(retry, range(64)))

        # Retries that arrived while the original was in flight share its Ack;
        # later ones get duplicate=True.  Either way there is one real apply.
        assert len({id(a) for a in acks if not a.duplicate}) == 1
        v = core.submit_pull(tid(8), KeyRange(0, 4)).wait(WAIT_MS)
        assert v.data == pytest.approx([-LR] * 8)
        assert core.applied_push_count() == 1

    def test_reusing_id_for_different_keys_is_rejected(self, core):
        core.submit_push(tid(7), KeyList([1]), [1.0, 1.0]).wait(WAIT_MS)
        with pytest.raises(InvalidArgument, match="different keys"):
            core.submit_push(tid(7), KeyList([2]), [1.0, 1.0])

    def test_failed_push_can_be_retried_and_applies_once(self, core):
        attempts = []

        def flaky_rule(w, g, lr):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("transient failure")
            return sgd_update_rule(w, g, lr)

        core.register_update_rule(flaky_rule)
        first = core.submit_push(tid(7), KeyList([1]), [1.0, 1.0])
        with pytest.raises(RuntimeError, match="transient"):
            first.wait(WAIT_MS)
        assert core.submit_pull(tid(8), KeyList([1])).wait(WAIT_MS).data == [0.0, 0.0]

        retry = core.submit_push(tid(7), KeyList([1]), [1.0, 1.0]).wait(WAIT_MS)
        assert retry.duplicate is False  # a real apply: the first attempt never landed
        again = core.submit_push(tid(7), KeyList([1]), [1.0, 1.0]).wait(WAIT_MS)
        assert again.duplicate is True
        assert core.submit_pull(tid(9), KeyList([1])).wait(
            WAIT_MS
        ).data == pytest.approx([-LR, -LR])

    def test_dedup_capacity_evicts_oldest(self):
        with ServerCore(width=1, learning_rate=LR, dedup_capacity=2) as c:
            for n in range(3):
                c.submit_push(tid(n), KeyList([0]), [1.0]).wait(WAIT_MS)
            assert c.applied_push_count() == 2


class TestConcurrency:
    def test_concurrent_pushes_from_many_workers_lose_nothing(self, core):

        workers, pushes = 8, 50

        def worker(w):
            for n in range(pushes):
                core.submit_push(
                    tid(n, worker=w), KeyRange(0, 5), [1.0, 2.0] * 5, iteration=n + 1
                ).wait(WAIT_MS)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(worker, range(workers)))

        total = workers * pushes
        v = core.submit_pull(tid(10_000), KeyRange(0, 5)).wait(WAIT_MS)
        assert v.data == pytest.approx(
            [-LR * 1.0 * total, -LR * 2.0 * total] * 5, rel=1e-9
        )
        assert v.clock == {w: pushes for w in range(workers)}


class TestUpdateRule:
    def test_registered_rule_is_used(self, core):
        core.register_update_rule(add_update_rule)  # w <- w + lr * g
        core.submit_push(tid(1), KeyList([1]), [1.0, 2.0]).wait(WAIT_MS)
        v = core.submit_pull(tid(2), KeyList([1])).wait(WAIT_MS)
        assert v.data == pytest.approx([LR * 1.0, LR * 2.0])

    def test_rejects_non_callable_rule(self, core):
        with pytest.raises(InvalidArgument):
            core.register_update_rule("sgd")  # type: ignore[arg-type]


class TestShutdown:
    def test_pending_push_fails_with_unavailable_and_is_not_applied(self):
        c = ServerCore(width=1, learning_rate=LR)
        gate = threading.Event()
        gate_task(c, gate, tid(100))
        push = c.submit_push(tid(1), KeyList([0]), [1.0], dep_ids=[tid(100)])
        threading.Timer(0.1, gate.set).start()
        c.shutdown(wait=True)
        with pytest.raises(Unavailable):
            push.wait(0)
        assert c.store.pull(KeyList([0])).data == [0.0]

    def test_submit_after_shutdown(self):
        c = ServerCore()
        c.shutdown()
        with pytest.raises(Unavailable):
            c.submit_pull(tid(1), KeyList([0]))


class TestEndToEnd:
    def test_single_worker_sequential_training_matches_oracle(self):
        """Mini X1: target_diff gradients, one worker, tau = 0."""

        keys = KeyRange(0, 50)
        w_star = [math.sin(k) for k in range(50)]
        T = 20
        with ServerCore(width=1, learning_rate=LR) as c:
            seq = 0
            prev_push = None
            for t in range(1, T + 1):
                hp = c.submit_pull(
                    tid(seq), keys, dep_ids=[prev_push] if prev_push else []
                )
                seq += 1
                w = hp.wait(WAIT_MS).data
                g = [wi - ws for wi, ws in zip(w, w_star)]
                hq = c.submit_push(tid(seq), keys, g, dep_ids=[hp.task_id], iteration=t)
                prev_push = hq.task_id
                seq += 1
                hq.wait(WAIT_MS)
            final = c.submit_pull(tid(seq), keys).wait(WAIT_MS).data

        dist = math.dist(final, w_star)
        expected = abs(1 - LR) ** T * math.dist([0.0] * 50, w_star)
        assert dist == pytest.approx(expected, rel=1e-9)
