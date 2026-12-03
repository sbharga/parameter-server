"""Server manager (C2): tracks live servers and publishes a versioned ownership map."""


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
    """Splits the key space into one contiguous range per live server (C1).

    Server i of S starts at i * num_keys // S; the last range extends to 2^64. Every
    membership change rebuilds the map with a new version. No weights are moved
    (Part E not attempted).
    """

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
        """Current map version."""

        with self._lock:
            return self._version

    @property
    def addresses(self) -> dict[int, str]:
        """Copy of {node_id: address}."""

        with self._lock:
            return dict(self._addresses)

    @property
    def live_nodes(self) -> set[int]:
        """Copy of the set of live node ids."""

        with self._lock:
            return set(self._live_nodes)

    def register_server(self, node_id: int, address: str | None = None):
        """Add a server and rebuild the map."""

        with self._lock:
            self._live_nodes.add(node_id)

            if address is not None:
                self._addresses[node_id] = address

            self._heartbeats[node_id] = time.monotonic()
            self._rebuild_map()

    add_server = register_server

    def heartbeat(self, node_id: int):
        """Record that a live server is still alive."""

        with self._lock:
            if node_id in self._live_nodes:
                self._heartbeats[node_id] = time.monotonic()

    def remove_server(self, node_id: int):
        """Drop a server and rebuild the map. Its weights are not recovered."""

        with self._lock:
            self._live_nodes.discard(node_id)
            self._addresses.pop(node_id, None)
            self._heartbeats.pop(node_id, None)
            self._rebuild_map()

    kill = remove_server
    unregister_server = remove_server

    def detect_failures(self) -> list[int]:
        """Remove servers whose heartbeat has timed out and return their ids.

        Not called by the running system (Part F not attempted).
        """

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
        """Recompute equal ranges over the live servers and increment the version."""

        nodes = sorted(self._live_nodes)

        # If there are no live nodes, we create an empty ownership map with version incremented.
        if not nodes:
            self._version += 1
            self._ownership_map = OwnershipMap(self._version, ())
            return

        # Calculate the start keys for each node based on the number of keys and the number of live nodes.
        starts = [
            i * self._num_keys // len(nodes)
            for i in range(len(nodes))
        ]

        entries = []

        # Build the ownership entries for each node, including primary and replica assignments.
        for index, primary in enumerate(nodes):
            end = (
                starts[index + 1]
                if index + 1 < len(nodes)
                else KEY_SPACE_END
            )

            # for part F - didnt complete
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

        # Increment the version and update the ownership map with the new entries.
        self._version += 1
        self._ownership_map = OwnershipMap(
            self._version,
            tuple(entries),
        )

    def ownership_map(self) -> OwnershipMap:
        """Return the current ownership map."""
        with self._lock:
            return self._ownership_map

    get_ownership_map = ownership_map

    def assignment_for(
            self,
            node_id: int,
    ) -> tuple[int, tuple[OwnershipEntry, ...]]:
        """Map version and the entries for which node_id is primary."""

        ownership = self.ownership_map()

        entries = tuple(
            entry
            for entry in ownership.entries
            if entry.primary == node_id
        )

        return ownership.version, entries