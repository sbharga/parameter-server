"""Client for interacting with the parameter server."""

import time

from parameter_server.client.handle import TaskHandle
from parameter_server.client.progress import ProgressClock
from parameter_server.client.validation import normalize_deps, normalize_target
from parameter_server.exceptions import DependencyFailed, ParameterServerError
from parameter_server.models.options import ConsistencyMode, required_iteration
from parameter_server.models.task_id import TaskIdGenerator


class ParameterServerClient:
    """A client for interacting with the parameter server, used by workers."""

    def __init__(self, server, worker_id=0, progress=None):
        """Initialize the client with a server and a worker ID."""
        self._server = server
        self.worker_id = worker_id
        self._ids = TaskIdGenerator(worker_id)
        self.progress = progress if progress is not None else ProgressClock()
        self.progress.join(worker_id)
        self._pushes: dict[int, list[TaskHandle]] = {}  # iteration -> push handles
        self._completed = 0  # pushes of iterations 1.._completed are all acknowledged

    def pull(self, target, deps=(), iteration=0, consistency=ConsistencyMode.EVENTUAL, tau=0):
        """Start an asynchronous pull of target and return a handle.

        Under sequential or bounded consistency this call first blocks until every worker
        has completed iterations up to iteration - tau - 1 (C4). Eventual never blocks.
        """
        keys = normalize_target(target)
        dep_ids = normalize_deps(deps)

        required = required_iteration(iteration, consistency, tau)
        if required >= 1:
            # 1. Depend on my own push of iteration t - tau - 1 ...
            dep_ids += [h.task_id for h in self._pushes.get(required, [])]
            self._update_progress(wait_up_to=required)
            # 2. ... and use the vector clock to wait for every other worker to get there.
            self.progress.wait_until(self.worker_id, required)
        else:
            self._update_progress()

        sent = time.perf_counter_ns()
        record = self._server.submit_pull(self._ids.next_id(), keys, dep_ids)
        return TaskHandle(record, keys, submitted_ns=sent)

    def push(self, target, values, deps=(), iteration=0, task_id=None):
        """Start an asynchronous gradient push and return a handle.

        target may be an earlier pull handle, to reuse its keys. To retry a push, pass the
        TaskId of the first attempt: a server applies it only once (Part A, exactly-once).
        """
        keys = normalize_target(target)
        if task_id is None:
            task_id = self._ids.next_id()
        sent = time.perf_counter_ns()
        record = self._server.submit_push(task_id, keys, values, normalize_deps(deps), iteration)
        handle = TaskHandle(record, keys, submitted_ns=sent)
        if iteration >= 1:
            self._pushes.setdefault(iteration, []).append(handle)
        return handle

    def wait(self, handle, timeout_ms=None):
        """Block until the handle's task finishes and return its result (Values or Ack)."""
        return handle.wait(timeout_ms)

    def flush(self):
        """Wait for every push this client has made, then publish its progress."""
        self._update_progress(wait_up_to=max(self._pushes, default=0))

    def leave(self):
        """Stop counting this worker in the consistency bound (it finished, or was killed)."""
        self.progress.leave(self.worker_id)

    def register_update_rule(self, rule):
        """Register a custom update rule with the server."""
        self._server.register_update_rule(rule)

    def _update_progress(self, wait_up_to=0):
        """Move my clock entry forward over every iteration whose pushes are all acknowledged."""
        t = self._completed + 1
        while True:
            handles = self._pushes.get(t, [])
            if t > wait_up_to and (not handles or not all(h.done() for h in handles)):
                break
            for h in handles:
                try:
                    h.wait()
                except ParameterServerError as exc:
                    raise DependencyFailed(f"push of iteration {t} failed: {exc}") from exc
            self._completed = t
            t += 1
        self.progress.publish(self.worker_id, self._completed)
