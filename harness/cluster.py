# Section 5.2 Cluster Configuration - defines the configuration for the cluster of parameter servers.

from dataclasses import dataclass
from parameter_server.models.keys import KeyRange

# Define NodeId as an alias for int to represent the ID of a node in the cluster.
NodeId = int

@dataclass(frozen=True)
class OwnershipEntry:
    key_range: KeyRange
    master: NodeId
    replicas: list[NodeId]

class ClusterHandle:
    def start(self, servers: int, replication: int, opts: object = None) -> "ClusterHandle": ...
    def kill(self, node: NodeId) -> None: ...           # Abrupt termination (SIGKILL)
    def add_server(self) -> NodeId: ...                 # Live join under load (Part E1)
    def remove_server(self, node: NodeId) -> None: ...  # Graceful leave (Part E2)
    def link(self, a: NodeId, b: NodeId, delay_ms: float = 0.0, jitter_ms: float = 0.0, drop_p: float = 0.0) -> None: ...
    def ownership_map(self) -> list[OwnershipEntry]: ...
    def shutdown(self) -> None: ...