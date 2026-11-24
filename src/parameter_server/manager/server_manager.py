import threading
import time

from parameter_server.exceptions import InvalidArgument
from parameter_server.models.keys import MAX_UINT64, KeyRange
from parameter_server.models.ownership import (
    KEY_SPACE_END,
    OwnershipEntry,
    OwnershipMap,
)


class ServerManager:
    def __init__(
            self,
            num_keys: int,
            replication: int = 0,
            heartbeat_timeout: float = 5.0,
    ):
        if num_keys <= 0:
            raise InvalidArgument("num_keys must be positive")
        if replication < 0:
            raise InvalidArgument("replication must be non-negative")

        self._num_keys = num_keys
        self._replication = replication
        self._heartbeat_timeout = heartbeat_timeout

        self._lock = threading.RLock()
        self._version = 0
        self._live_nodes: set[int] = set()
        self._addresses: dict[int, str] = {}
        self._heartbeats: dict[int, float] = {}
        self._ownership_map = OwnershipMap(0, ())

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @property
    def addresses(self) -> dict[int, str]: # this property returns a copy of the addresses dictionary to ensure thread safety
        with self._lock:
            return dict(self._addresses)

    @property
    def live_nodes(self) -> set[int]: # this property returns a copy of the live_nodes set to ensure thread safety
        with self._lock:
            return set(self._live_nodes)

    def register_server(self, node_id: int, address: str | None = None):
        with self._lock:
            self._live_nodes.add(node_id)

            if address is not None:
                self._addresses[node_id] = address

            self._heartbeats[node_id] = time.monotonic()
            self._rebuild_map()

    add_server = register_server

    def heartbeat(self, node_id: int):
        with self._lock:
            if node_id in self._live_nodes:
                self._heartbeats[node_id] = time.monotonic()

    def remove_server(self, node_id: int):
        with self._lock:
            self._live_nodes.discard(node_id)
            self._addresses.pop(node_id, None)
            self._heartbeats.pop(node_id, None)
            self._rebuild_map()

    kill = remove_server
    unregister_server = remove_server

    def detect_failures(self) -> list[int]:
        with self._lock:
            now = time.monotonic()
            failed = [
                node_id
                for node_id in self._live_nodes
                if now - self._heartbeats.get(node_id, 0)
                   > self._heartbeat_timeout
            ]

            for node_id in failed:
                self._live_nodes.discard(node_id)
                self._addresses.pop(node_id, None)
                self._heartbeats.pop(node_id, None)

            if failed:
                self._rebuild_map()

            return failed

    def _rebuild_map(self):
        nodes = sorted(self._live_nodes)

        if not nodes:
            self._version += 1
            self._ownership_map = OwnershipMap(self._version, ())
            return

        starts = [
            i * self._num_keys // len(nodes)
            for i in range(len(nodes))
        ]

        entries = []

        for index, primary in enumerate(nodes):
            end = (
                starts[index + 1]
                if index + 1 < len(nodes)
                else KEY_SPACE_END
            )

            replicas = tuple(
                nodes[(index + offset) % len(nodes)]
                for offset in range(1, self._replication + 1)
                if (index + offset) % len(nodes) != index
            )

            entries.append(
                OwnershipEntry(
                    key_range=KeyRange(starts[index], end),
                    primary=primary,
                    replicas=replicas,
                )
            )

        self._version += 1
        self._ownership_map = OwnershipMap(
            self._version,
            tuple(entries),
        )

    def ownership_map(self) -> OwnershipMap:
        with self._lock:
            return self._ownership_map

    get_ownership_map = ownership_map

    def assignment_for(
            self,
            node_id: int,
    ) -> tuple[int, tuple[OwnershipEntry, ...]]:
        ownership = self.ownership_map()

        entries = tuple(
            entry
            for entry in ownership.entries
            if entry.primary == node_id
        )

        return ownership.version, entries