import threading
from concurrent import futures

import grpc
import pytest

from parameter_server import (
    Ack,
    DependencyFailed,
    KeyList,
    ServerCore,
    TaskId,
    TaskRecord,
    Timeout,
    Values,
)
from parameter_server.grpc import parameter_server_pb2
from parameter_server.grpc import parameter_server_pb2_grpc
from parameter_server.grpc.client import GrpcServerProxy
from parameter_server.grpc.server import ParameterServerServicer


@pytest.fixture
def grpc_server():
    core = ServerCore(width=2, learning_rate=0.1, max_workers=4)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(
        ParameterServerServicer(core, grpc_server=server),
        server,
    )

    port = server.add_insecure_port("127.0.0.1:0")
    server.start()

    proxy = GrpcServerProxy(f"127.0.0.1:{port}")

    try:
        yield core, proxy
    finally:
        proxy.close()
        server.stop(grace=0)
        core.shutdown(wait=True)


def test_pull_and_push_round_trip(grpc_server):
    _, proxy = grpc_server

    pull = proxy.submit_pull(
        TaskId(1, 1),
        KeyList([10]),
        [],
    )

    initial = pull.wait(1000)

    assert isinstance(initial, Values)
    assert initial.keys == [10]
    assert initial.data == [0.0, 0.0]
    assert initial.width == 2

    push = proxy.submit_push(
        TaskId(1, 2),
        KeyList([10]),
        [1.0, -2.0],
        [],
        iteration=4,
    )

    acknowledgement = push.wait(1000)

    assert isinstance(acknowledgement, Ack)
    assert acknowledgement.duplicate is False
    assert acknowledgement.clock[1] == 4

    updated = proxy.submit_pull(
        TaskId(1, 3),
        KeyList([10]),
        [],
    ).wait(1000)

    assert updated.data == pytest.approx([-0.1, 0.2])


def test_status_reports_completed_task(grpc_server):
    _, proxy = grpc_server

    handle = proxy.submit_pull(
        TaskId(2, 1),
        KeyList([3]),
        [],
    )

    assert handle.wait(1000).data == [0.0, 0.0]
    assert handle.done() is True


def test_timeout_does_not_cancel_task(grpc_server):
    core, proxy = grpc_server
    gate = threading.Event()
    dependency_id = TaskId(99, 1)

    core.scheduler.submit(TaskRecord(dependency_id, lambda: gate.wait(5)))

    handle = proxy.submit_push(
        TaskId(3, 1),
        KeyList([4]),
        [1.0, 1.0],
        [dependency_id],
        iteration=1,
    )

    with pytest.raises(Timeout):
        handle.wait(1)

    assert handle.done() is False

    gate.set()

    result = handle.wait(1000)

    assert isinstance(result, Ack)
    assert result.duplicate is False


def test_dependency_failure_is_returned_as_failed_precondition(grpc_server):
    core, proxy = grpc_server
    dependency_id = TaskId(99, 2)

    def fail():
        raise RuntimeError("upstream failure")

    core.scheduler.submit(TaskRecord(dependency_id, fail))

    handle = proxy.submit_push(
        TaskId(4, 1),
        KeyList([1]),
        [1.0, 1.0],
        [dependency_id],
        iteration=1,
    )

    with pytest.raises(DependencyFailed):
        handle.wait(1000)


def test_invalid_request_returns_invalid_argument(grpc_server):
    _, proxy = grpc_server

    with pytest.raises(Exception) as exc_info:
        proxy.submit_push(
            TaskId(5, 1),
            KeyList([1, 2]),
            [1.0],
            [],
            iteration=1,
        )

    assert "length mismatch" in str(exc_info.value)


def test_unknown_task_returns_not_found(grpc_server):
    _, proxy = grpc_server

    request = parameter_server_pb2.WaitRequest(
        task_id=parameter_server_pb2.TaskId(
            worker_id=123,
            sequence_number=456,
        )
    )

    with pytest.raises(grpc.RpcError) as exc_info:
        proxy.stub.Wait(request)

    assert exc_info.value.code() is grpc.StatusCode.NOT_FOUND


from parameter_server import (
    InvalidArgument,
    KeyRange,
    ParameterServerClient,
    Unavailable,
)
from parameter_server.harness.cluster import ClusterHandle


def test_key_range_and_key_list_equivalence(grpc_server):
    """Dense KeyRange and sparse KeyList must read/write the exact same weights."""

    _, proxy = grpc_server

    # Push using a dense range [10, 13) -> keys 10, 11, 12 (width=2 -> 6 floats)
    push = proxy.submit_push(
        TaskId(10, 1),
        KeyRange(10, 13),
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [],
        iteration=1,
    )
    ack = push.wait(1000)
    assert ack.duplicate is False

    # Pull back with KeyRange and with KeyList and verify they match
    range_vals = proxy.submit_pull(TaskId(10, 2), KeyRange(10, 13), []).wait(1000)
    list_vals = proxy.submit_pull(TaskId(10, 3), KeyList([10, 11, 12]), []).wait(1000)

    assert range_vals.keys == [10, 11, 12]
    assert list_vals.keys == [10, 11, 12]
    assert range_vals.data == pytest.approx([-0.1, -0.2, -0.3, -0.4, -0.5, -0.6])
    assert list_vals.data == pytest.approx(range_vals.data)


def test_push_retry_is_idempotent_over_grpc(grpc_server):
    """Retrying a push with the same TaskId must not double-apply the gradient."""

    _, proxy = grpc_server
    task_id = TaskId(11, 1)

    first_ack = proxy.submit_push(
        task_id, KeyList([20]), [10.0, -10.0], [], iteration=1
    ).wait(1000)
    assert first_ack.duplicate is False

    # Simulate a client retrying the exact same push after a dropped response
    second_ack = proxy.submit_push(
        task_id, KeyList([20]), [10.0, -10.0], [], iteration=1
    ).wait(1000)
    assert second_ack.duplicate is True

    # Weight should reflect only ONE update: 0 - 0.1 * [10, -10] = [-1.0, 1.0]
    vals = proxy.submit_pull(TaskId(11, 2), KeyList([20]), []).wait(1000)
    assert vals.data == pytest.approx([-1.0, 1.0])


def test_task_id_reuse_with_different_keys_raises_invalid_argument(grpc_server):
    """Reusing a TaskId for a different key set must return InvalidArgument."""

    _, proxy = grpc_server
    task_id = TaskId(12, 1)

    proxy.submit_push(task_id, KeyList([30]), [1.0, 1.0], [], iteration=1).wait(1000)

    with pytest.raises(InvalidArgument):
        proxy.submit_push(task_id, KeyList([31]), [1.0, 1.0], [], iteration=1).wait(
            1000
        )


def test_concurrent_pushes_over_grpc_do_not_lose_updates(grpc_server):
    """Multiple threads pushing concurrently over gRPC must aggregate all gradients."""

    _, proxy = grpc_server
    num_workers = 8
    pushes_per_worker = 10
    errors = []

    def worker_fn(worker_id: int):
        try:
            for seq in range(1, pushes_per_worker + 1):
                handle = proxy.submit_push(
                    TaskId(worker_id, seq),
                    KeyList([50]),
                    [1.0, 2.0],
                    [],
                    iteration=seq,
                )
                handle.wait(2000)
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=worker_fn, args=(wid,))
        for wid in range(100, 100 + num_workers)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors

    # Total pushes = 8 * 10 = 80; lr = 0.1 -> expected = [-8.0, -16.0]
    final = proxy.submit_pull(TaskId(200, 1), KeyList([50]), []).wait(1000)
    assert final.data == pytest.approx([-8.0, -16.0])


def test_parameter_server_client_works_transparently_over_grpc(grpc_server):
    """Verify the public ParameterServerClient API works unchanged over GrpcServerProxy."""

    _, proxy = grpc_server
    client = ParameterServerClient(proxy, worker_id=7)

    hp = client.pull(KeyRange(0, 2))
    initial = hp.wait(1000)
    assert initial.data == [0.0, 0.0, 0.0, 0.0]

    hq = client.push(KeyRange(0, 2), [2.0, 4.0, 6.0, 8.0], deps=[hp], iteration=1)
    ack = hq.wait(1000)
    assert ack.duplicate is False

    updated = client.pull(KeyRange(0, 2), deps=[hq]).wait(1000)
    assert updated.data == pytest.approx([-0.2, -0.4, -0.6, -0.8])


def test_unavailable_raised_when_server_is_stopped():
    """Calling a stopped gRPC server must map to Unavailable, not raw grpc.RpcError."""

    core = ServerCore(width=1, learning_rate=0.1, max_workers=2)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(
        ParameterServerServicer(core, grpc_server=server),
        server,
    )
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()

    proxy = GrpcServerProxy(f"127.0.0.1:{port}")
    try:
        # Confirm it works while alive
        assert proxy.submit_pull(TaskId(1, 1), KeyList([0]), []).wait(1000).data == [
            0.0
        ]

        # Stop the server and verify the client gets Unavailable
        server.stop(grace=0).wait()
        with pytest.raises(Unavailable):
            proxy.submit_pull(TaskId(1, 2), KeyList([0]), []).wait(1000)
    finally:
        proxy.close()
        core.shutdown(wait=True)


def test_cluster_handle_subprocess_lifecycle_and_kill():
    """End-to-end test of ClusterHandle spawning, serving, and abruptly killing a server process."""

    cluster = ClusterHandle.start(servers=1, replication=0)
    try:
        client = cluster.connect(worker_id=1)

        # Pull -> Push -> Pull across a real OS process boundary
        hp = client.pull(KeyList([5]))
        assert hp.wait(2000).data == [0.0]

        hq = client.push(KeyList([5]), [10.0], deps=[hp], iteration=1)
        assert hq.wait(2000).duplicate is False

        updated = client.pull(KeyList([5])).wait(2000)
        assert updated.data == pytest.approx([-0.1])  # default lr=0.01

        # Abruptly kill node 0 and verify subsequent calls fail with Unavailable
        cluster.kill(0)
        assert cluster.ownership_map() == []

        with pytest.raises(Unavailable):
            client.pull(KeyList([5])).wait(2000)
    finally:
        cluster.shutdown()
