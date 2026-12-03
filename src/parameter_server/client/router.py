"""Client-side routing over a range-partitioned cluster (C1) with a cached ownership map (C2).

A request spanning several servers is split into one sub-request per owner and the
results are merged. Atomicity of a push is therefore per server, not cluster-wide.
"""

import bisect
import itertools
import threading
import time
import weakref

from parameter_server.exceptions import DependencyFailed, ParameterServerError, NotOwner, StaleMap
from parameter_server.models.gradient_batch import GradientBatch
from parameter_server.models.keys import MAX_UINT64, KeyList, KeyRange
from parameter_server.models.task_id import TaskId
from parameter_server.models.values import Ack, Values

KEY_SPACE_END = MAX_UINT64 + 1  # exclusive end of the last partition
RETRY_SEQ_BASE = 1 << 63        # see ManagedRouter._retry_id


class RoutedTask:
    """One logical task made of one sub-task per owning server."""

    def __init__(self, task_id, keys, parts):
        self.task_id = task_id
        self.keys = keys
        self.servers = {srv for srv, _ in parts}   # server objects: stable across map refreshes
        self._records = [rec for _, rec in parts]
        self.retries = 0  # stale-map retries ManagedRouter needed to submit it (ops.csv)

    def done(self):
        """True once every sub-task has finished."""
        return all(r.done() for r in self._records)

    # A timeout does not cancel the sub-tasks, so wait() can be called again.
    def wait(self, timeout_ms=None):
        """Wait for all sub-tasks and merge their results.

        Ack: duplicate only if every part was. Values: returned in the caller's key order.
        The clock is the element-wise max of the parts' clocks (C3).
        """

        deadline = None if timeout_ms is None else time.monotonic() + timeout_ms / 1000
        results = []
        for rec in self._records:
            remaining = None if deadline is None else max(0, int((deadline - time.monotonic()) * 1000))
            results.append(rec.wait(remaining))
        if len(results) == 1:
            return results[0]

        # Only so the merged result carries the Part A clock field (per-range clocks are C3).
        clock = {}
        for r in results:
            for w, t in r.clock.items():
                clock[w] = max(clock.get(w, t), t)

        if isinstance(results[0], Ack):
            return Ack(task_id=self.task_id, clock=clock, duplicate=all(a.duplicate for a in results))

        if isinstance(self.keys, KeyRange):
            # Parts are in ascending key order.
            data = [x for v in results for x in v.data]
        else:
            rows = {}
            for v in results:
                rows.update(v.to_dict())
            data = [x for k in self.keys for x in rows[k]]  # caller's order and duplicates
        return Values(keys=self.keys.to_keys(), data=data, width=results[0].width, clock=clock)


class RangeRouter:
    def __init__(self, partitions, width=1, tasks=None):
        self._starts = [s for s, _ in partitions]
        self._servers = [srv for _, srv in partitions]
        self._width = width
        # Weak so routed pull results are not kept alive after the caller drops its handle.
        self._tasks = tasks if tasks is not None else weakref.WeakValueDictionary()

    def _split(self, keys, values):
        """Return ``[(partition, sub_keys, sub_values_or_None)]``."""
        w = self._width
        parts = []
        if isinstance(keys, KeyRange):
            for i, lo_b in enumerate(self._starts):
                hi_b = self._starts[i + 1] if i + 1 < len(self._starts) else KEY_SPACE_END
                lo, hi = max(keys.start, lo_b), min(keys.end, hi_b)
                if lo < hi:
                    sub = None if values is None else values[(lo - keys.start) * w : (hi - keys.start) * w]
                    parts.append((i, KeyRange(lo, hi), sub))
        else:
            groups = {}
            for pos, k in enumerate(keys):
                ks, vs = groups.setdefault(bisect.bisect_right(self._starts, k) - 1, ([], []))
                ks.append(k)
                if values is not None:
                    vs.extend(values[pos * w : (pos + 1) * w])
            for i in sorted(groups):
                ks, vs = groups[i]
                parts.append((i, KeyList(ks), vs if values is not None else None))
        # Empty range / empty list: partition 0 answers it as the single-node server did.
        return parts or [(0, keys, values)]

    def _deps_for(self, server, dep_ids):
        """Dependencies this server can see; others are waited on here."""
        out = []
        for dep in dep_ids:
            task = self._tasks.get(dep)
            if task is None or server in task.servers:
                out.append(dep)  # the server validates it as before
                continue
            # Rare (the harness pushes to the keys it pulled, so deps are local); keeps A3 correct across servers.
            try:
                task.wait()
            except ParameterServerError as exc:
                raise DependencyFailed(f"dependency {dep} failed: {exc}") from exc
        return out

    def submit_pull(self, task_id, keys, dep_ids):
        """Split a pull by owner and submit each part under the same TaskId."""
        parts = []
        for i, sub, _ in self._split(keys, None):
            srv = self._servers[i]
            parts.append((srv, srv.submit_pull(task_id, sub, self._deps_for(srv, dep_ids))))
        task = RoutedTask(task_id, keys, parts)
        self._tasks[task_id] = task
        return task

    def submit_push(self, task_id, keys, values, dep_ids, iteration=0):
        """Validate the whole push, then split it by owner and submit the parts one after another."""

        batch = GradientBatch(task_id=task_id, keys=keys, values=values, width=self._width, iteration=iteration)
        parts = []
        for i, sub, sub_vals in self._split(keys, batch.values):
            srv = self._servers[i]
            parts.append((srv, srv.submit_push(task_id, sub, sub_vals, self._deps_for(srv, dep_ids), iteration)))
        task = RoutedTask(task_id, keys, parts)
        self._tasks[task_id] = task
        return task

    def register_update_rule(self, rule):
        """Set the update rule on every server."""
        for server in self._servers:
            server.register_update_rule(rule)



class ManagedRouter:
    """RangeRouter that follows the manager's ownership map (C2).

    On StaleMap or NotOwner it refreshes the map and retries, up to max_retries attempts,
    with no backoff.
    """

    def __init__(self, manager, server_proxies, width=1, max_retries=3, links=None):
        self._manager = manager
        self._links = links  # delay_link settings, passed to proxies created on refresh
        self._server_proxies = dict(server_proxies)   # node_id -> GrpcServerProxy
        self._width = width
        self._max_retries = max_retries
        self._tasks = weakref.WeakValueDictionary()   # one registry across refreshes (see C1)
        self._router = None
        self._retry_seq = itertools.count()
        self._retry_lock = threading.Lock()
        self.refresh_map()

    def refresh_map(self):
        """Fetch the manager's map, connect to any new server and rebuild the RangeRouter."""

        from parameter_server.grpc.client import GrpcServerProxy  # local import: avoids a cycle
        ownership = self._manager.ownership_map()
        addresses = self._manager.addresses
        for entry in ownership.entries:
            if entry.primary not in self._server_proxies:
                self._server_proxies[entry.primary] = GrpcServerProxy(
                    addresses[entry.primary], node_id=entry.primary, links=self._links
                )
        for proxy in self._server_proxies.values():
            proxy.map_version = ownership.version
        partitions = [(e.key_range.start, self._server_proxies[e.primary]) for e in ownership.entries]
        self._router = RangeRouter(partitions, width=self._width, tasks=self._tasks)


    def submit_pull(self, task_id, keys, dep_ids):
        """Pull with retry. Each retry uses a fresh TaskId, which is safe because a pull changes nothing."""

        for attempt in range(self._max_retries):
            try:
                task = self._router.submit_pull(task_id, keys, dep_ids)
                task.retries = attempt
                return task
            except (NotOwner, StaleMap):
                if attempt == self._max_retries - 1:
                    raise
                self.refresh_map()
                task_id = self._retry_id(task_id.worker_id)

    def submit_push(self, task_id, keys, values, dep_ids, iteration=0):
        """Push with retry under the same TaskId, so a server that already applied its part ignores it.

        This relies on range boundaries being unchanged: a part with different keys under the
        same id is rejected as InvalidArgument.
        """

        for attempt in range(self._max_retries):
            try:
                task = self._router.submit_push(task_id, keys, values, dep_ids, iteration)
                task.retries = attempt
                return task
            except (NotOwner, StaleMap):
                if attempt == self._max_retries - 1:
                    raise
                self.refresh_map()

    def _retry_id(self, worker_id):
        """New TaskId for a pull retry, from the top half of the sequence space (never used by clients)."""

        # Retry ids use the top half of the sequence-number space, which a client never reaches.
        with self._retry_lock:
            return TaskId(worker_id, RETRY_SEQ_BASE + next(self._retry_seq))

    def register_update_rule(self, rule):
        """Set the update rule on every server."""

        self._router.register_update_rule(rule)