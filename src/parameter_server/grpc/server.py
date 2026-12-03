"""gRPC server for one node: a thin layer over ServerCore, plus the ownership check (C2).

usage: python -m parameter_server.grpc.server --address HOST:PORT [--update-rule sgd|add]
"""

import threading
from concurrent import futures

import grpc
from google.protobuf import empty_pb2

from parameter_server import (
    Ack,
    DependencyFailed,
    InvalidArgument,
    TaskId,
    TaskRecord,
    Timeout,
    Unavailable,
    Values,
)
from parameter_server.core.operations import add_update_rule, sgd_update_rule
from parameter_server.core.server_core import ServerCore
from parameter_server.grpc import parameter_server_pb2, parameter_server_pb2_grpc
from parameter_server.grpc.conversion import (
    ack_to_proto,
    key_spec_from_proto,
    key_spec_to_proto,
    values_from_proto,
    task_id_from_proto,
    task_id_to_proto,
    values_to_proto, ownership_map_to_proto, ownership_map_from_proto,
)
from parameter_server.models import OwnershipMap
from parameter_server import NotOwner, StaleMap

# Update rules a server can be started with (A1).  A Python function cannot be sent over
# gRPC, so the rule is chosen by name when the server process starts.
UPDATE_RULES = {"sgd": sgd_update_rule, "add": add_update_rule}


class ParameterServerServicer(parameter_server_pb2_grpc.ParameterServerServicer):
    """RPC handlers. Submit returns as soon as the task is scheduled; Wait returns its result."""

    def __init__(self, core: ServerCore, node_id: int = 0, grpc_server: grpc.Server | None = None):
        self.core = core
        self.node_id = node_id # added for C2
        self._grpc_server = grpc_server
        self.records: dict[TaskId, TaskRecord] = {}
        self.records_lock = threading.Lock()
        self.assignment = None
        self.assignment_lock = threading.Lock()

    def SubmitPull(self, request, context):
        """Check ownership and schedule a pull."""

        try:
            # convert protobuf messages to python models
            task_id = task_id_from_proto(request.task_id)
            keys = key_spec_from_proto(request.keys)
            self.validate_request(request, keys)  # Part C2 - validate ownership before submitting the pull request
            dependencies = [task_id_from_proto(dep) for dep in request.dependencies]
            record = self.core.submit_pull(task_id, keys, dependencies)
        # handle exceptions and abort the gRPC call with appropriate status codes
        except StaleMap as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, exc.message)
        except NotOwner as exc:
            context.abort(grpc.StatusCode.PERMISSION_DENIED, exc.message)
        except InvalidArgument as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, exc.message)
        except Unavailable as exc:
            context.abort(grpc.StatusCode.UNAVAILABLE, exc.message)
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

        # store the record in the records dictionary with thread safety
        with self.records_lock:
            self.records[task_id] = record

        # return a SubmitResponse with the task_id converted to protobuf
        return parameter_server_pb2.SubmitResponse(
            task_id=task_id_to_proto(task_id)
        )

    def SubmitPush(self, request, context):
        """Check ownership and schedule a push."""

        try:
            # convert protobuf messages to python models
            task_id = task_id_from_proto(request.task_id)
            keys = key_spec_from_proto(request.keys)
            self.validate_request(request, keys)  # Part C2 - validate ownership before submitting the push request
            values_list = list(request.values)
            dependencies = [task_id_from_proto(dep) for dep in request.dependencies]
            record = self.core.submit_push(
                task_id, keys, values_list, dependencies, request.iteration
            )
        # handle exceptions and abort the gRPC call with appropriate status codes
        except StaleMap as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, exc.message)
        except NotOwner as exc:
            context.abort(grpc.StatusCode.PERMISSION_DENIED, exc.message)
        except InvalidArgument as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, exc.message)
        except Unavailable as exc:
            context.abort(grpc.StatusCode.UNAVAILABLE, exc.message)
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

        # store the record in the records dictionary with thread safety
        with self.records_lock:
            self.records[task_id] = record

        # return a SubmitResponse with the task_id converted to protobuf
        return parameter_server_pb2.SubmitResponse(
            task_id=task_id_to_proto(task_id)
        )

    def Wait(self, request, context):
        """Block until a task finishes. The record is dropped once a result is returned."""

        # convert protobuf messages to python models
        task_id = task_id_from_proto(request.task_id)

        # retrieve the TaskRecord from the records dictionary with thread safety
        with self.records_lock:
            record = self.records.get(task_id)

        # if the record is not found, abort the gRPC call with NOT_FOUND status
        if record is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f"unknown task id {task_id}")

        # determine the timeout in milliseconds, if specified in the request
        timeout_ms = (
            request.timeout_ms.value
            if request.HasField("timeout_ms")
            else None
        )

        # wait for the task to complete and handle exceptions, aborting the gRPC call with appropriate status codes
        try:
            result = record.wait(timeout_ms)
        except Timeout as exc:
            context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, exc.message)
        except DependencyFailed as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, exc.message)
        except InvalidArgument as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, exc.message)
        except Unavailable as exc:
            context.abort(grpc.StatusCode.UNAVAILABLE, exc.message)
        except Exception as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))

        # The client caches the result and deps use the scheduler's own table, so forget it.
        with self.records_lock:
            self.records.pop(task_id, None)

        # convert the result to a protobuf message and return a WaitResponse
        if isinstance(result, Values):
            return parameter_server_pb2.WaitResponse(values=values_to_proto(result))
        if isinstance(result, Ack):
            return parameter_server_pb2.WaitResponse(ack=ack_to_proto(result))

        # if the result type is unexpected, abort the gRPC call with INTERNAL status
        context.abort(
            grpc.StatusCode.INTERNAL,
            f"unexpected task result type: {type(result).__name__}",
        )

    # Status and Shutdown methods are added to the ParameterServerServicer class to handle status queries and server shutdown requests.

    def Status(self, request, context):
        """Report a task's status without blocking."""

        task_id = task_id_from_proto(request.task_id)

        with self.records_lock:
            record = self.records.get(task_id)

        if record is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f"unknown task id {task_id}")

        status_str = (
            record.status.name
            if hasattr(record.status, "name")
            else str(record.status)
        )
        return parameter_server_pb2.StatusResponse(status=status_str)

    def Shutdown(self, request, context):
        """Stop the core and then the gRPC server."""

        self.core.shutdown(wait=True)
        if self._grpc_server is not None:
            self._grpc_server.stop(grace=1)
        return empty_pb2.Empty()


    def GetOwnershipMap(self, request, context):
        """Return the map this server holds."""

        with self.assignment_lock:
            assignment = self.assignment

        if assignment is None:
            assignment = OwnershipMap(0, ())
        return ownership_map_to_proto(assignment)

    def UpdateAssignment(self, request, context):
        """Store the map published by the manager."""

        assignment = ownership_map_from_proto(request.ownership_map)
        with self.assignment_lock:
            self.assignment = assignment
        return empty_pb2.Empty()

    def Heartbeat(self, request, context):
        """Does nothing: failure detection (Part F) is not implemented."""

        return empty_pb2.Empty()

    def validate_request(self, request, keys):
        """Raise StaleMap if the client's map version differs, NotOwner if a key is not ours (C2)."""

        with self.assignment_lock:
            assignment = self.assignment

        if assignment is None:
            return

        if request.map_version != assignment.version:
            raise StaleMap("STALE_MAP")

        for entry in assignment.entries_for(keys):
            if entry.primary != self.node_id:
                raise NotOwner("NOT_OWNER")
# The `serve` function initializes and starts the gRPC server, setting up the `ParameterServerServicer` to handle incoming
# requests. It listens on the specified address and waits for termination, ensuring that the server core is properly
# shut down when the server stops.
def serve(
    address: str = "127.0.0.1:50051",
    core: ServerCore | None = None,
    node_id: int = 0,
) -> None:
    """Run a server on address until it is terminated."""

    # 32 threads: each worker and the observer hold one while blocked in Wait.
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=32),
        options=[("grpc.max_send_message_length", -1), ("grpc.max_receive_message_length", -1)],
    )
    server_core = core or ServerCore()

    parameter_server_pb2_grpc.add_ParameterServerServicer_to_server(
        ParameterServerServicer(server_core, node_id=node_id, grpc_server=server),
        server,
    )

    server.add_insecure_port(address)
    server.start()
    print(f"Parameter server started on {address}")

    try:
        server.wait_for_termination()
    finally:
        server_core.shutdown(wait=True)
        server.stop(grace=5)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run a gRPC Parameter Server node.")
    parser.add_argument("--address", default="127.0.0.1:50051")
    parser.add_argument("--width", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--node-id", type=int, default=0)
    parser.add_argument("--update-rule", choices=sorted(UPDATE_RULES), default="sgd")
    args = parser.parse_args()

    core = ServerCore(
        width=args.width,
        learning_rate=args.learning_rate,
        update_rule=UPDATE_RULES[args.update_rule],
    )
    serve(address=args.address, core=core, node_id=args.node_id)