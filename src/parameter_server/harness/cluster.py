# Section 5.2 Cluster Configuration - defines the configuration for the cluster of parameter servers.

from __future__ import annotations

import socket
import subprocess
import sys
import time

import grpc
from google.protobuf import empty_pb2

from parameter_server.client import ParameterServerClient
from parameter_server.client.router import KEY_SPACE_END, RangeRouter
from parameter_server.grpc.client import GrpcServerProxy
from parameter_server.models.keys import KeyRange

NodeId = int


def _find_free_port(host: str = "127.0.0.1") -> int:
    """Ask the OS for an unused localhost port to avoid collisions between runs."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


class ClusterHandle:
    """Manages gRPC server processes, ownership map, and fault injection."""

    def __init__(
        self,
        servers: int,
        replication: int,
        num_keys: int,
        width: int,
        lr: float,
    ):
        self.replication = replication
        self.num_keys = num_keys
        self.width = width
        self.lr = lr

        self.processes: dict[NodeId, subprocess.Popen] = {}
        self.addresses: dict[NodeId, str] = {}
        self.proxies: dict[NodeId, GrpcServerProxy] = {}
        self.links: dict[tuple[NodeId, NodeId], tuple[float, float, float]] = {}
        self._next_node_id: NodeId = 0

        nodes = [self._spawn_server() for _ in range(servers)]
        # C1 static range partitioning: node i owns the i-th equal slice of [0, num_keys); the last
        # slice extends to 2**64. Nodes added by add_server own nothing until Part E.
        self.partitions: list[tuple[int, NodeId]] = [
            (i * num_keys // servers, node) for i, node in enumerate(nodes)
        ]

    def _spawn_server(self) -> NodeId:
        """Spawn a single gRPC parameter server process and wait until it is ready."""
        node_id = self._next_node_id
        self._next_node_id += 1

        port = _find_free_port()
        address = f"127.0.0.1:{port}"

        cmd = [
            sys.executable,
            "-m",
            "parameter_server.grpc.server",
            "--address",
            address,
            "--width",
            str(self.width),
            "--learning-rate",
            str(self.lr),
        ]
        proc = subprocess.Popen(cmd)

        try:
            self._wait_until_ready(address, proc)
        except Exception:
            proc.kill()
            proc.wait()
            raise

        self.processes[node_id] = proc
        self.addresses[node_id] = address
        self.proxies[node_id] = GrpcServerProxy(address)
        return node_id

    @staticmethod
    def _wait_until_ready(
        address: str,
        proc: subprocess.Popen,
        timeout_s: float = 10.0,
    ) -> None:
        """Block until the gRPC port accepts connections or the process crashes."""
        deadline = time.monotonic() + timeout_s
        channel = grpc.insecure_channel(address)
        try:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"gRPC server process exited early with code {proc.returncode}"
                    )
                try:
                    grpc.channel_ready_future(channel).result(timeout=0.25)
                    return
                except grpc.FutureTimeoutError:
                    continue
            raise TimeoutError(
                f"gRPC server at {address} did not become ready within {timeout_s}s"
            )
        finally:
            channel.close()

    @classmethod
    def start(cls, servers: int = 1, replication: int = 0, opts=None) -> ClusterHandle:
        """Start a new cluster with the given number of servers and replication factor."""
        num_keys = opts.model.num_keys if opts else 1000
        width = opts.model.value_width if opts else 1
        lr = opts.model.learning_rate if opts else 0.01
        return cls(servers, replication, num_keys, width, lr)

    def connect(self, worker_id: int) -> ParameterServerClient:
        """Connect a client that routes each request to the servers owning its keys."""
        for _, node in self.partitions:
            if node not in self.addresses:
                raise RuntimeError(f"owner node {node} is not running")
        # One fresh channel per server per client.
        router = RangeRouter(
            [(start, GrpcServerProxy(self.addresses[node])) for start, node in self.partitions],
            width=self.width,
        )
        return ParameterServerClient(router, worker_id=worker_id)

    def kill(self, node: NodeId) -> None:
        """Abruptly terminate a server process (SIGKILL-style)."""
        proc = self.processes.pop(node, None)
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()

        proxy = self.proxies.pop(node, None)
        if proxy is not None:
            proxy.close()

        self.addresses.pop(node, None)

    def add_server(self) -> NodeId:
        """Spawn a new server process under load."""
        return self._spawn_server()

    def remove_server(self, node: NodeId) -> None:
        """Gracefully shut down a server process."""
        proxy = self.proxies.pop(node, None)
        if proxy is not None:
            try:
                proxy.stub.Shutdown(empty_pb2.Empty(), timeout=2.0)
            except grpc.RpcError:
                pass
            proxy.close()

        proc = self.processes.pop(node, None)
        if proc is not None:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()

        self.addresses.pop(node, None)

    def link(
        self,
        a: NodeId,
        b: NodeId,
        delay_ms: float = 0.0,
        jitter_ms: float = 0.0,
        drop_p: float = 0.0,
    ) -> None:
        """Section 5.2: Set link delay, jitter, and drop probability between nodes a and b."""
        self.links[(a, b)] = (delay_ms, jitter_ms, drop_p)

    def ownership_map(self) -> list[tuple[KeyRange, NodeId, list[NodeId]]]:
        """Returns a list of (KeyRange, NodeId, replicas: NodeId[]) tuples."""
        ends = [s for s, _ in self.partitions[1:]] + [KEY_SPACE_END]
        return [
            (KeyRange(start, end), node, [])
            for (start, node), end in zip(self.partitions, ends)
            if node in self.processes
        ]

    def shutdown(self) -> None:
        """Gracefully shut down all running server processes."""
        for node_id in list(self.processes.keys()):
            self.remove_server(node_id)