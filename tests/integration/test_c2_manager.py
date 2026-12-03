import time
from concurrent import futures

import grpc
import pytest

from parameter_server import (
    InvalidArgument,
    KeyList,
    KeyRange,
    NotOwner,
    ServerCore,
    StaleMap,
    TaskId,
)
from parameter_server.client.client import ParameterServerClient
from parameter_server.client.router import ManagedRouter
from parameter_server.grpc import parameter_server_pb2_grpc
from parameter_server.grpc.client import GrpcServerProxy
from parameter_server.grpc.server import ParameterServerServicer
from parameter_server.manager.server_manager import ServerManager
from parameter_server.models.ownership import (
    KEY_SPACE_END,
    OwnershipEntry,
    OwnershipMap,
)


def start_node(node_id: int, learning_rate: float = 0.1):
    """Start an in-process gRPC parameter-server node."""

    core = ServerCore(width=1, learning_rate=learning_rate)

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=4)
    )

    servicer = ParameterServerServicer(
        core,
        node_id=node_id,
        grpc_server=server,
    )

    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(
        servicer,
        server,
    )

    port = server.add_insecure_port("127.0.0.1:0")
    server.start()

    address = f"127.0.0.1:{port}"
    proxy = GrpcServerProxy(address)

    return server, core, proxy, address


def broadcast_map(
    manager: ServerManager,
    proxies: dict[int, GrpcServerProxy],
) -> None:
    ownership_map = manager.ownership_map()

    for node_id, proxy in proxies.items():
        proxy.update_assignment(node_id, ownership_map)
        proxy.map_version = ownership_map.version

def stop_node(node) -> None:
    server, core, proxy, _ = node
    proxy.close()
    server.stop(grace=0)
    core.shutdown(wait=True)


def test_manager_creates_versioned_contiguous_ranges():
    manager = ServerManager(num_keys=100, replication=1)

    assert manager.version == 0
    assert manager.ownership_map().entries == ()

    manager.register_server(0, "node-0")

    first_map = manager.ownership_map()

    assert first_map.version == 1
    assert first_map.entries == (
        OwnershipEntry(
            KeyRange(0, KEY_SPACE_END),
            primary=0,
        ),
    )

    manager.register_server(1, "node-1")

    second_map = manager.ownership_map()

    assert second_map.version == 2
    assert [entry.key_range for entry in second_map.entries] == [
        KeyRange(0, 50),
        KeyRange(50, KEY_SPACE_END),
    ]
    assert [entry.primary for entry in second_map.entries] == [0, 1]
    assert second_map.entries[0].replicas == (1,)
    assert second_map.entries[1].replicas == (0,)

    manager.remove_server(1)

    third_map = manager.ownership_map()

    assert third_map.version == 3
    assert third_map.entries[0].primary == 0
    assert third_map.entries[0].key_range == KeyRange(0, KEY_SPACE_END)

    manager.remove_server(0)

    assert manager.version == 4
    assert manager.ownership_map().entries == ()


def test_manager_detects_nodes_that_stop_heartbeating():
    manager = ServerManager(
        num_keys=100,
        heartbeat_timeout=0.05,
    )

    manager.register_server(0)
    manager.register_server(1)

    time.sleep(0.03)
    manager.heartbeat(0)

    time.sleep(0.03)

    failed = manager.detect_failures()

    assert failed == [1]
    assert manager.live_nodes == {0}
    assert manager.version == 3


def test_ownership_map_rejects_invalid_ranges():
    with pytest.raises(InvalidArgument):
        OwnershipMap(
            1,
            (
                OwnershipEntry(
                    KeyRange(10, KEY_SPACE_END),
                    primary=0,
                ),
            ),
        )

    with pytest.raises(InvalidArgument):
        OwnershipMap(
            1,
            (
                OwnershipEntry(KeyRange(0, 40), primary=0),
                OwnershipEntry(KeyRange(50, KEY_SPACE_END), primary=1),
            ),
        )

    with pytest.raises(InvalidArgument):
        OwnershipMap(
            1,
            (
                OwnershipEntry(KeyRange(0, 100), primary=0),
            ),
        )

    with pytest.raises(InvalidArgument):
        OwnershipEntry(
            KeyRange(0, KEY_SPACE_END),
            primary=0,
            replicas=(0,),
        )


def test_ownership_map_rpc_round_trip():
    node = start_node(0)

    try:
        _, _, proxy, address = node

        manager = ServerManager(num_keys=100)
        manager.register_server(0, address)

        expected = manager.ownership_map()

        proxy.update_assignment(0, expected)
        received = proxy.get_ownership_map()

        assert received == expected

    finally:
        stop_node(node)


def test_server_rejects_stale_map_version():
    node = start_node(0)

    try:
        _, _, proxy, address = node

        manager = ServerManager(num_keys=100)
        manager.register_server(0, address)

        ownership_map = manager.ownership_map()
        proxy.update_assignment(0, ownership_map)

        proxy.map_version = ownership_map.version + 1

        with pytest.raises(StaleMap):
            proxy.submit_pull(
                TaskId(1, 1),
                KeyRange(0, 10),
                [],
            )

    finally:
        stop_node(node)


def test_server_rejects_requests_for_ranges_it_does_not_own():
    nodes = [start_node(0), start_node(1)]

    try:
        proxies = {
            node_id: node[2]
            for node_id, node in enumerate(nodes)
        }

        manager = ServerManager(num_keys=100)
        manager.register_server(0, nodes[0][3])
        manager.register_server(1, nodes[1][3])

        broadcast_map(manager, proxies)

        with pytest.raises(NotOwner):
            proxies[0].submit_pull(
                TaskId(2, 1),
                KeyRange(60, 70),
                [],
            )

    finally:
        for node in nodes:
            stop_node(node)


def test_managed_router_routes_range_requests_to_the_correct_nodes():
    nodes = [start_node(0), start_node(1)]

    try:
        proxies = {
            node_id: node[2]
            for node_id, node in enumerate(nodes)
        }

        manager = ServerManager(num_keys=100)
        manager.register_server(0, nodes[0][3])
        manager.register_server(1, nodes[1][3])
        broadcast_map(manager, proxies)

        router = ManagedRouter(
            manager=manager,
            server_proxies=proxies,
            width=1,
        )
        client = ParameterServerClient(router, worker_id=1)

        push = client.push(
            KeyRange(40, 60),
            [1.0] * 20,
            iteration=1,
        )
        acknowledgement = push.wait(1000)

        assert acknowledgement.duplicate is False

        values = client.pull(KeyRange(40, 60)).wait(1000)

        assert values.keys == list(range(40, 60))
        assert values.data == pytest.approx([-0.1] * 20)

    finally:
        for node in nodes:
            stop_node(node)


def test_managed_router_preserves_sparse_key_order_and_duplicates():
    nodes = [start_node(0), start_node(1), start_node(2)]

    try:
        proxies = {
            node_id: node[2]
            for node_id, node in enumerate(nodes)
        }

        manager = ServerManager(num_keys=90)
        manager.register_server(0, nodes[0][3])
        manager.register_server(1, nodes[1][3])
        manager.register_server(2, nodes[2][3])
        broadcast_map(manager, proxies)

        router = ManagedRouter(
            manager=manager,
            server_proxies=proxies,
            width=1,
        )
        client = ParameterServerClient(router, worker_id=2)

        keys = KeyList([75, 10, 45, 10])
        gradients = [1.0, 2.0, 3.0, 4.0]

        client.push(keys, gradients, iteration=1).wait(1000)

        values = client.pull(
            KeyList([75, 10, 45])
        ).wait(1000)

        assert values.keys == [75, 10, 45]
        assert values.data == pytest.approx([-0.1, -0.6, -0.3])

    finally:
        for node in nodes:
            stop_node(node)


def test_managed_router_refreshes_after_a_topology_change():
    nodes = [start_node(0), start_node(1), start_node(2)]

    try:
        proxies = {
            node_id: node[2]
            for node_id, node in enumerate(nodes)
        }

        manager = ServerManager(num_keys=90)
        manager.register_server(0, nodes[0][3])
        manager.register_server(1, nodes[1][3])
        broadcast_map(manager, proxies)

        router = ManagedRouter(
            manager=manager,
            server_proxies=proxies,
            width=1,
        )
        client = ParameterServerClient(router, worker_id=3)

        old_version = manager.version

        manager.register_server(2, nodes[2][3])
        broadcast_map(manager, proxies)

        assert manager.version > old_version

        values = client.pull(KeyRange(0, 90)).wait(1000)

        assert len(values.data) == 90
        assert proxies[0].map_version == manager.version

    finally:
        for node in nodes:
            stop_node(node)


def test_managed_router_refreshes_after_server_removal():
    nodes = [start_node(0), start_node(1)]

    try:
        proxies = {
            node_id: node[2]
            for node_id, node in enumerate(nodes)
        }

        manager = ServerManager(num_keys=100)
        manager.register_server(0, nodes[0][3])
        manager.register_server(1, nodes[1][3])
        broadcast_map(manager, proxies)

        router = ManagedRouter(
            manager=manager,
            server_proxies=proxies,
            width=1,
        )
        client = ParameterServerClient(router, worker_id=4)

        manager.remove_server(1)
        broadcast_map(manager, proxies)

        client.push(
            KeyRange(60, 70),
            [1.0] * 10,
            iteration=1,
        ).wait(1000)

        values = client.pull(KeyRange(60, 70)).wait(1000)

        assert values.data == pytest.approx([-0.1] * 10)
        assert proxies[0].map_version == manager.version

    finally:
        for node in nodes:
            stop_node(node)


def test_managed_router_raises_after_retry_limit_is_exhausted():
    node = start_node(0)

    try:
        _, _, proxy, address = node

        manager = ServerManager(num_keys=100)
        manager.register_server(0, address)

        newer_map = OwnershipMap(
            version=99,
            entries=(
                OwnershipEntry(
                    KeyRange(0, KEY_SPACE_END),
                    primary=0,
                ),
            ),
        )

        proxy.update_assignment(0, newer_map)

        router = ManagedRouter(
            manager=manager,
            server_proxies={0: proxy},
            width=1,
            max_retries=2,
        )
        client = ParameterServerClient(router, worker_id=5)

        with pytest.raises(StaleMap):
            client.pull(KeyRange(0, 10)).wait(1000)

    finally:
        stop_node(node)

def test_pull_retry_after_partial_submit_uses_a_fresh_task_id():
    """A pull split over two servers: node 0 accepts its piece, node 1 says the map is stale.

    The retry must not reuse the TaskId, or node 0 rejects it as already in flight.
    """
    nodes = [start_node(0), start_node(1), start_node(2)]

    try:
        proxies = {node_id: node[2] for node_id, node in enumerate(nodes)}

        manager = ServerManager(num_keys=90)
        manager.register_server(0, nodes[0][3])
        manager.register_server(1, nodes[1][3])
        router = ManagedRouter(manager=manager, server_proxies=proxies, width=1)
        client = ParameterServerClient(router, worker_id=6)

        # The map changes; nodes 1 and 2 learn it, node 0 has no map so it accepts anything.
        manager.register_server(2, nodes[2][3])
        for node_id in (1, 2):
            proxies[node_id].update_assignment(node_id, manager.ownership_map())

        values = client.pull(KeyRange(0, 90)).wait(1000)

        assert len(values.data) == 90

    finally:
        for node in nodes:
            stop_node(node)
