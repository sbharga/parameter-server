"""Starts and controls a local cluster of server processes (Part B, spec 5.2)."""

from __future__ import annotations

import socket
import subprocess
import sys
import time

import grpc
from google.protobuf import empty_pb2

from parameter_server.client import ParameterServerClient
from parameter_server.client.progress import ProgressClock
from parameter_server.grpc.client import GrpcServerProxy
from parameter_server.models.keys import KeyRange
from parameter_server.client.router import ManagedRouter
from parameter_server.manager.server_manager import ServerManager


NodeId = int


def _find_free_port(host: str = "127.0.0.1") -> int:
    """Ask the OS for an unused localhost port to avoid collisions between runs."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


class ClusterHandle:
    """Server processes, the manager, the shared progress clock and injected link delays."""

    def __init__(
        self,
        servers: int,
        replication: int,
        num_keys: int,
        width: int,
        lr: float,
        update_rule: str = "sgd",
    ):
        """Start the servers, register them with the manager and publish the map."""

        self.replication = replication
        self.num_keys = num_keys
        self.width = width
        self.lr = lr
        self.update_rule = update_rule

        self.processes: dict[NodeId, subprocess.Popen] = {}
        self.addresses: dict[NodeId, str] = {}
        self.proxies: dict[NodeId, GrpcServerProxy] = {}
        # delay_link settings {server node_id: (delay_ms, jitter_ms)}, read by every GrpcServerProxy.
        self.links: dict[NodeId, tuple[float, float]] = {}
        # C4: the global progress vector clock shared by every worker's client.
        self.progress = ProgressClock()
        self._next_node_id: NodeId = 0

        self.manager = ServerManager(num_keys=num_keys, replication=replication)
        for _ in range(servers):
            self.manager.register_server(*self._spawn_server())
        self._publish_map()

    def _spawn_server(self) -> tuple[NodeId, str]:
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
            "--node-id",
            str(node_id),
            "--update-rule",
            self.update_rule,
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
        return node_id, address

    def _publish_map(self) -> None:
        """Send the manager's current map to every live server (C2 'publishes the ownership map')."""
        ownership = self.manager.ownership_map()
        for node_id, proxy in self.proxies.items():
            proxy.update_assignment(node_id, ownership)

    def connect(self, worker_id: int, read_only: bool = False) -> ParameterServerClient:
        """Return a client connected to the cluster, with a router that uses the current map."""
        proxies = {n: GrpcServerProxy(a, node_id=n, links=self.links) for n, a in self.addresses.items()}
        router = ManagedRouter(self.manager, proxies, width=self.width, links=self.links)
        progress = None if read_only else self.progress
        return ParameterServerClient(router, worker_id=worker_id, progress=progress)

    def ownership_map(self) -> list[tuple[KeyRange, NodeId, list[NodeId]]]:
        """Current map as (range, primary, replicas) tuples."""

        return [(e.key_range, e.primary, list(e.replicas)) for e in self.manager.ownership_map().entries]


    @staticmethod
    def _wait_until_ready(
        address: str,
        proc: subprocess.Popen,
        timeout_s: float = 10.0,
    ) -> None:
        """Block until the gRPC port accepts connections or the process crashes."""
        deadline = time.monotonic() + timeout_s
        channel = grpc.insecure_channel(address)
        ready = grpc.channel_ready_future(channel)  # one future, so one polling thread
        try:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"gRPC server process exited early with code {proc.returncode}"
                    )
                try:
                    ready.result(timeout=0.25)
                    return
                except grpc.FutureTimeoutError:
                    continue
            raise TimeoutError(
                f"gRPC server at {address} did not become ready within {timeout_s}s"
            )
        finally:
            ready.cancel()  # stop its polling thread before the channel closes
            channel.close()

    @classmethod
    def start(cls, servers: int = 1, replication: int = 0, opts=None) -> ClusterHandle:
        """Start a new cluster with the given number of servers and replication factor."""
        num_keys = opts.model.num_keys if opts else 1000
        width = opts.model.value_width if opts else 1
        lr = opts.model.learning_rate if opts else 0.01
        update_rule = opts.model.update_rule if opts else "sgd"
        return cls(servers, replication, num_keys, width, lr, update_rule)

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
        self.manager.remove_server(node)
        self._publish_map()

    def add_server(self) -> NodeId:
        """Spawn a new server process under load (Part E will give it a range)."""
        node_id, _ = self._spawn_server()
        return node_id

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
        self.manager.remove_server(node)
        self._publish_map()

    def link(
        self,
        a: NodeId,
        b: NodeId,
        delay_ms: float = 0.0,
        jitter_ms: float = 0.0,
        drop_p: float = 0.0,
    ) -> None:
        """Add a link between two nodes with the specified delay and jitter."""

        if drop_p > 0:
            raise NotImplementedError("drop_link / partition are not implemented (Part F)")
        for node in (a, b):
            if node in self.addresses:
                self.links[node] = (delay_ms, jitter_ms)

    def shutdown(self) -> None:
        """Gracefully shut down all running server processes."""
        for node_id in list(self.processes.keys()):
            self.remove_server(node_id)