"""gRPC client side: a proxy with the same submit interface as ServerCore."""


import random
import threading
import time

import grpc

from parameter_server import (
    DependencyFailed,
    InvalidArgument,
    ParameterServerError,
    Timeout,
    Unavailable, NotOwner, StaleMap,
)
from parameter_server.grpc import parameter_server_pb2, parameter_server_pb2_grpc
from parameter_server.grpc.conversion import (
    ack_from_proto,
    key_spec_to_proto,
    task_id_to_proto,
    values_from_proto,
    ownership_map_to_proto,
    ownership_map_from_proto,
)

# The observer pulls the whole model (~11 MB at 1e6 keys); gRPC's default receive limit is 4 MB.
GRPC_OPTIONS = [("grpc.max_send_message_length", -1), ("grpc.max_receive_message_length", -1)]


def map_rpc_error(error: grpc.RpcError) -> ParameterServerError:
    """Translate a gRPC status into the matching ParameterServerError."""

    status = error.code()
    details = error.details() or str(error)

    if status is grpc.StatusCode.INVALID_ARGUMENT:
        return InvalidArgument(details)
    if status is grpc.StatusCode.DEADLINE_EXCEEDED:
        return Timeout(details)
    if status is grpc.StatusCode.UNAVAILABLE:
        return Unavailable(details)
    if status is grpc.StatusCode.PERMISSION_DENIED:
        return NotOwner(details)
    if status is grpc.StatusCode.FAILED_PRECONDITION:
        if "STALE_MAP" in details:
            return StaleMap(details)
        return DependencyFailed(details)
    if status is grpc.StatusCode.ABORTED:
        return StaleMap(details)
    if status is grpc.StatusCode.NOT_FOUND:
        return InvalidArgument(f"unknown task (never submitted, or its result was already collected): {details}")

    return ParameterServerError(details)

class GrpcTaskHandle:
    """Client-side view of a task running on a remote server."""

    def __init__(self, stub, task_id, keys):
        self._stub = stub
        self.task_id = task_id
        self.keys = keys
        self._done = False
        self._result = None
        # The server forgets a task once one Wait has returned its result, so concurrent
        # waiters (e.g. the harness ack collector and the client's progress check) must
        # share a single Wait RPC: the second one reads the cached result.
        self._wait_lock = threading.Lock()

    def wait(self, timeout_ms: int | None = None):
        """Return the result, sharing one Wait RPC between concurrent waiters.

        The server forgets a task once its result is collected, so the result is cached here.
        """

        if self._done:
            return self._result
        deadline = None if timeout_ms is None else time.monotonic() + timeout_ms / 1000
        if not self._wait_lock.acquire(timeout=-1 if timeout_ms is None else timeout_ms / 1000):
            raise Timeout(f"task {self.task_id} did not finish within {timeout_ms} ms; wait() may be called again")
        try:
            if deadline is not None:
                timeout_ms = max(0, int((deadline - time.monotonic()) * 1000))
            return self._wait_locked(timeout_ms)
        finally:
            self._wait_lock.release()

    def _wait_locked(self, timeout_ms: int | None):
        """Send the Wait RPC and cache the result. Caller holds the lock."""

        if self._done:
            return self._result

        request = parameter_server_pb2.WaitRequest(
            task_id=task_id_to_proto(self.task_id),
        )
        if timeout_ms is not None:
            request.timeout_ms.value = timeout_ms

        try:
            response = self._stub.Wait(request)
        except grpc.RpcError as exc:
            raise map_rpc_error(exc) from exc

        result_kind = response.WhichOneof("result")
        if result_kind == "values":
            self._result = values_from_proto(response.values)
        elif result_kind == "ack":
            self._result = ack_from_proto(response.ack)
        else:
            raise ParameterServerError("WaitResponse contained neither values nor ack.")

        self._done = True
        return self._result


    def done(self) -> bool:
        """Ask the server whether the task has finished."""

        if self._done:
            return True

        request = parameter_server_pb2.StatusRequest(
            task_id=task_id_to_proto(self.task_id)
        )
        try:
            response = self._stub.Status(request)
        except grpc.RpcError as exc:
            if exc.code() is grpc.StatusCode.NOT_FOUND:
                return True  # the server forgets a task only after a Wait collected it
            raise map_rpc_error(exc) from exc

        return response.status.upper() in {"COMPLETED", "SUCCEEDED", "FAILED", "CANCELLED"}


class GrpcServerProxy:
    def __init__(self, address: str, node_id: int | None = None, links: dict | None = None):
        self.address = address
        self.node_id = node_id
        self.channel = grpc.insecure_channel(address, options=GRPC_OPTIONS)
        self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)
        self.map_version = 0  # C2: track the current ownership map version
        # Section 5.6 delay_link: {node_id: (delay_ms, jitter_ms)}, shared with the ClusterHandle.
        self._links = links if links is not None else {}

    def _delay(self) -> None:
        """Add the configured link latency (plus or minus jitter) before a request to this server."""
        delay_ms, jitter_ms = self._links.get(self.node_id, (0.0, 0.0))
        ms = delay_ms + random.uniform(-jitter_ms, jitter_ms)
        if ms > 0:
            time.sleep(ms / 1000)

    def submit_pull(self, task_id, keys, dep_ids):
        """Send a pull with the cached map version; return a handle."""

        self._delay()
        # convert python models to protobuf messages
        request = parameter_server_pb2.PullRequest(
            task_id=task_id_to_proto(task_id),
            keys=key_spec_to_proto(keys),
            dependencies=[task_id_to_proto(dep) for dep in dep_ids],
            map_version=self.map_version,
        )
        # call stub.SubmitPull with the protobuf messages and return the response
        try:
            self.stub.SubmitPull(request)
        except grpc.RpcError as exc:
            raise map_rpc_error(exc) from exc

        # Return a GrpcTaskRecord or GrpcTaskHandle object
        return GrpcTaskHandle(self.stub, task_id, keys)

    def submit_push(self, task_id, keys, values, dep_ids, iteration):
        """Send a push with the cached map version; return a handle."""

        self._delay()
        # convert python models to protobuf messages
        request = parameter_server_pb2.PushRequest(
            task_id=task_id_to_proto(task_id),
            keys=key_spec_to_proto(keys),
            values=list(values),
            dependencies=[task_id_to_proto(dep) for dep in dep_ids],
            iteration=iteration,
            map_version=self.map_version,
        )
        # call stub.SubmitPush with the protobuf messages and return the response
        try:
            self.stub.SubmitPush(request)
        except grpc.RpcError as exc:
            raise map_rpc_error(exc) from exc

        # Return a GrpcTaskRecord or GrpcTaskHandle object
        return GrpcTaskHandle(self.stub, task_id, keys)

    def update_assignment(self, node_id: int, ownership_map) -> None: # C2
        """Give the server a new ownership map (C2)."""

        request = parameter_server_pb2.UpdateAssignmentRequest(
            node_id=node_id,
            ownership_map=ownership_map_to_proto(ownership_map),
        )
        try:
            self.stub.UpdateAssignment(request)
        except grpc.RpcError as exc:
            raise map_rpc_error(exc) from exc

    def get_ownership_map(self): # C2
        """Read the map the server currently holds (C2)."""

        try:
            response = self.stub.GetOwnershipMap(parameter_server_pb2.GetOwnershipMapRequest())
        except grpc.RpcError as exc:
            raise map_rpc_error(exc) from exc
        return ownership_map_from_proto(response)

    def register_update_rule(self, rule):
        raise NotImplementedError(
            "Update rules cannot be sent over gRPC; choose one when the server starts "
            "(--update-rule sgd|add, or model.update_rule in the experiment config)."
        )

    def close(self) -> None:
        """Close the channel."""

        self.channel.close()