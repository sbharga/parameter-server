# Provides the high-level ParameterServerClient interface used by workers to execute 
# ergonomic, asynchronous pull and push operations with minimal boilerplate.
import threading

from parameter_server.client.handle import TaskHandle
from parameter_server.client.validation import normalize_deps, normalize_target
from parameter_server.models.task_id import TaskIdGenerator
from collections.abc import Mapping

class ParameterServerClient:
    """One worker's view of the server (section 5.2).

    ``pull`` and ``push`` return a ``TaskHandle`` at once, without waiting.
    ``deps`` is a list of handles that must finish before this call runs.
    """

    def __init__(self, server, worker_id=0):
        self._server = server
        self._ids = TaskIdGenerator(worker_id)

    # iteration is accepted so pull and push take the same arguments; the server does not use it for pulls yet.
    def pull(self, target, deps=(), iteration=0):
        keys = normalize_target(target)
        task_id = self._ids.next_id()
        record = self._server.submit_pull(
            task_id,
            keys,
            normalize_deps(deps),
        )
        return TaskHandle(record, keys)

    # To retry a push, pass the TaskId of the first attempt. The server applies it only once.
    def push(self, target, values, deps=(), iteration=0, task_id=None):
        keys = normalize_target(target)
        if task_id is None:
            task_id = self._ids.next_id()
        record = self._server.submit_push(task_id, keys, values, normalize_deps(deps), iteration)
        return TaskHandle(record, keys)

    def wait(self, handle, timeout_ms=None):
        return handle.wait(timeout_ms)

    def register_update_rule(self, rule):
        self._server.register_update_rule(rule)