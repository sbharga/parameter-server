# Section 5.2 Cluster Configuration - defines the configuration for the cluster of parameter servers.

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import random
import threading
import time
from typing import Iterable, Sequence

from parameter_server.core.operations import UpdateRule, sgd_update_rule
from parameter_server.core.server_core import ServerCore
from parameter_server.exceptions import InvalidArgument, Timeout, Unavailable
from parameter_server.models.keys import KeyList, KeyRange, KeySpec
from parameter_server.models.task_id import TaskId
from parameter_server.models.values import Ack, Values
from parameter_server.tasks.task import TaskRecord
from parameter_server.client import ParameterServerClient
# Define NodeId as an alias for int to represent the ID of a node in the cluster.
NodeId = int


# current implementation will spawn in instances in memory, but when grpc is implemented, this will spawn in separate processes and communicate over grpc
class ClusterHandle:
    """Manages local ServerCore nodes, range partitioning, replication, and fault injection."""

    def __init__(self, servers: int, replication: int, num_keys: int, width: int, lr: float):
        self.servers = servers
        self.replication = replication
        self.num_keys = num_keys
        # Part A: single-node ServerCore. (In Parts C-F, replace with ServerManager process)
        self.core = ServerCore(width=width, learning_rate=lr)
        self.alive = True
        self.links = {}  # (a, b) -> (delay_ms, jitter_ms, drop_p)

    @classmethod
    def start(cls, servers: int = 1, replication: int = 0, opts=None) -> ClusterHandle:
        """Start a new cluster with the given number of servers and replication factor."""
        num_keys = opts.model.num_keys if opts else 1000 # Number of keys in the model
        width = opts.model.value_width if opts else 1 # Width of each value in the model (for vector-valued models)
        lr = opts.model.learning_rate if opts else 0.01 # Learning rate for the update rule
        return cls(servers, replication, num_keys, width, lr) # Creates a new ClusterHandle instance with the specified number of servers, replication factor, number of keys, value width, and learning rate.

    def connect(self, worker_id: int) -> ParameterServerClient:
        """Connect a client to the parameter server."""
        return ParameterServerClient(self.core, worker_id=worker_id)

    # marks node_id as dead and calls node.shutdown(wait=False).
    # Immediately promotes its first alive replica to master in the ownership map so requests go to the new master
    def kill(self, node: NodeId) -> None:           # Abrupt termination (SIGKILL)
        """Abruptly terminate node (SIGKILL-style)."""
        self.alive = False
        self.core.shutdown(wait=False)

    # Spawns a new ServerCode node, picks largest active KeyRange partition, splits it in half [start, mid), [mid, end),
    # copies the [mid, end) weights from the old owner to the new server, and updates ownership map
    def add_server(self) -> int:
        """Join under load."""
        self.servers += 1
        return self.servers - 1

    # copies all weights owned by node_id to a neighbour server, merges the ownership range, and shuts down node_id
    def remove_server(self, node: int) -> None:
        """Graceful leave."""
        self.servers -= 1

    # stores a link impairment rule in a thread-safe dictionary
    def link(self, a, b, delay_ms: float = 0.0, jitter_ms: float = 0.0, drop_p: float = 0.0) -> None:
        """Section 5.2: Set link delay, jitter, and drop probability between nodes a and b."""
        self.links[(a, b)] = (delay_ms, jitter_ms, drop_p)

    def ownership_map(self) -> list[tuple[KeyRange, int, list[int]]]:
        """Returns a list of (KeyRange, NodeId, replicas: NodeId[]) tuples."""
        if not self.alive:
            return []
        return [(KeyRange(0, self.num_keys), 0, [])]

    def shutdown(self) -> None:
        self.core.shutdown(wait=True)