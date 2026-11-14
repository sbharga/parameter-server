"""Unit tests for the client library (``ParameterServerClient``, ``TaskHandle``, validation)."""

import threading

import pytest

from parameter_server.client import ParameterServerClient
from parameter_server.client.validation import normalize_target
from parameter_server.core.operations import add_update_rule
from parameter_server.core.server_core import ServerCore
from parameter_server.exceptions import InvalidArgument, Timeout
from parameter_server.models.keys import KeyList, KeyRange
from parameter_server.models.task_id import TaskId
from parameter_server.tasks.task import TaskRecord

WAIT_MS = 5000
LR = 0.1
GATE_ID = TaskId(99, 0)


@pytest.fixture
def core():
    c = ServerCore(width=1, learning_rate=LR, max_workers=4)
    yield c
    c.shutdown(wait=True)


@pytest.fixture
def client(core):
    return ParameterServerClient(core, worker_id=1)


def hold_back(core, gate):
    """A task that finishes only when ``gate`` is set; pass GATE_ID in ``deps`` to delay a call."""
    core.scheduler.submit(TaskRecord(GATE_ID, lambda: gate.wait(5)))


class TestNormalizeTarget:
    @pytest.mark.parametrize("target, expected", [
        (5, KeyRange(5, 6)),
        ((2, 5), KeyRange(2, 5)),
        (range(2, 5), KeyRange(2, 5)),
        (range(0, 6, 2), KeyList([0, 2, 4])),
        ([3, 1], KeyList([3, 1])),
    ])
    def test_forms(self, target, expected):
        assert normalize_target(target) == expected

    @pytest.mark.parametrize("bad", ["0:10", None, 2.5, (1, 2, 3), (5, 2), -1, [1, -1]])
    def test_bad_targets_raise(self, bad):
        with pytest.raises(InvalidArgument):
            normalize_target(bad)


class TestClient:
    def test_worker_loop_reuses_keys_from_pull_handle(self, client):
        """A2: pull, push to the same keys via the handle, wait."""
        hp = client.pull((0, 3))
        hq = client.push(hp, [1.0, 2.0, 3.0], deps=[hp], iteration=1)
        assert hp.wait(WAIT_MS).data == [0.0] * 3  # the pull ran before the push
        assert hq.wait(WAIT_MS).clock[1] == 1
        assert client.wait(client.pull((0, 3)), WAIT_MS).data == pytest.approx([-0.1, -0.2, -0.3])

    def test_bad_calls_raise_at_the_call(self, client):
        with pytest.raises(InvalidArgument):
            client.pull((5, 2))
        with pytest.raises(InvalidArgument):
            client.push((0, 3), [1.0])  # needs 3 values
        with pytest.raises(InvalidArgument):
            client.pull(0, deps=["not a handle"])

    def test_push_waits_for_task_id_dependency(self, core, client):
        gate = threading.Event()
        hold_back(core, gate)
        hq = client.push(4, [10.0], deps=[GATE_ID])
        assert client.pull(4).wait(WAIT_MS).data == [0.0] and not hq.done()
        gate.set()
        hq.wait(WAIT_MS)
        assert client.pull(4).wait(WAIT_MS).data == pytest.approx([-1.0])

    def test_timeout_does_not_cancel_the_task(self, core, client):
        gate = threading.Event()
        hold_back(core, gate)
        hq = client.push(4, [1.0], deps=[GATE_ID])
        with pytest.raises(Timeout):
            hq.wait(timeout_ms=10)
        gate.set()
        assert hq.wait(WAIT_MS).duplicate is False and hq.done()

    def test_retry_with_same_task_id_applies_once(self, client):
        first = client.push(1, [1.0])
        first.wait(WAIT_MS)
        assert client.push(1, [1.0], task_id=first.task_id).wait(WAIT_MS).duplicate is True
        assert client.pull(1).wait(WAIT_MS).data == pytest.approx([-LR])

    def test_register_update_rule(self, client):
        client.register_update_rule(add_update_rule)
        client.push(2, [3.0]).wait(WAIT_MS)
        assert client.pull(2).wait(WAIT_MS).data == pytest.approx([3.0 * LR])

    # simple test for pulling keys 10,20 and 30, pushing values to them, and checking the updated values
    def test_pull_push_multiple_keys(self, client):
        # Pull initial values for keys 10, 20, 30
        pull_handle = client.pull([10, 20, 30])
        initial_values = pull_handle.wait(WAIT_MS).data
        assert initial_values == [0.0, 0.0, 0.0]  # Assuming default value is 0.0

        # Push new values to keys 10, 20, 30
        push_handle = client.push([10, 20, 30], [1.0, 2.0, 3.0])
        push_handle.wait(WAIT_MS)

        # Pull again to check updated values
        updated_values = client.pull([10, 20, 30]).wait(WAIT_MS).data
        assert updated_values == pytest.approx([-LR * val for val in [1.0, 2.0, 3.0]])
