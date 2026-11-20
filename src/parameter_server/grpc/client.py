import grpc

from parameter_server import (
    DependencyFailed,
    InvalidArgument,
    ParameterServerError,
    Timeout,
    Unavailable,
)
from parameter_server.grpc import parameter_server_pb2, parameter_server_pb2_grpc
from parameter_server.grpc.conversion import (
    ack_from_proto,
    key_spec_to_proto,
    task_id_to_proto,
    values_from_proto,
)
def map_rpc_error(error: grpc.RpcError) -> ParameterServerError:
    status = error.code()
    details = error.details() or str(error)

    if status is grpc.StatusCode.INVALID_ARGUMENT:
        return InvalidArgument(details)

    if status is grpc.StatusCode.DEADLINE_EXCEEDED:
        return Timeout(details)

    if status is grpc.StatusCode.UNAVAILABLE:
        return Unavailable(details)

    if status is grpc.StatusCode.FAILED_PRECONDITION:
        return DependencyFailed(details)

    return ParameterServerError(details)


class GrpcTaskHandle:
    def __init__(self, stub, task_id, keys):
        self._stub = stub
        self.task_id = task_id
        self.keys = keys
        self._done = False
        self._result = None

    def wait(self, timeout_ms: int | None = None):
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
        if self._done:
            return True

        request = parameter_server_pb2.StatusRequest(
            task_id=task_id_to_proto(self.task_id)
        )
        try:
            response = self._stub.Status(request)
        except grpc.RpcError as exc:
            raise map_rpc_error(exc) from exc

        return response.status.upper() in {"COMPLETED", "SUCCEEDED", "FAILED", "CANCELLED"}


class GrpcServerProxy:
    def __init__(self, address: str):
        self.address = address
        self.channel = grpc.insecure_channel(address)
        self.stub = parameter_server_pb2_grpc.ParameterServerStub(self.channel)

    def submit_pull(self, task_id, keys, dep_ids):
        # convert python models to protobuf messages
        request = parameter_server_pb2.PullRequest(
            task_id=task_id_to_proto(task_id),
            keys=key_spec_to_proto(keys),
            dependencies=[task_id_to_proto(dep) for dep in dep_ids],
        )
        # call stub.SubmitPull with the protobuf messages and return the response
        try:
            self.stub.SubmitPull(request)
        except grpc.RpcError as exc:
            raise map_rpc_error(exc) from exc

        # Return a GrpcTaskRecord or GrpcTaskHandle object
        return GrpcTaskHandle(self.stub, task_id, keys)

    def submit_push(self, task_id, keys, values, dep_ids, iteration):
        # convert python models to protobuf messages
        request = parameter_server_pb2.PushRequest(
            task_id=task_id_to_proto(task_id),
            keys=key_spec_to_proto(keys),
            values=list(values),
            dependencies=[task_id_to_proto(dep) for dep in dep_ids],
            iteration=iteration,
        )
        # call stub.SubmitPush with the protobuf messages and return the response
        try:
            self.stub.SubmitPush(request)
        except grpc.RpcError as exc:
            raise map_rpc_error(exc) from exc

        # Return a GrpcTaskRecord or GrpcTaskHandle object
        return GrpcTaskHandle(self.stub, task_id, keys)

    def register_update_rule(self, rule):
        raise NotImplementedError(
            "Update rules cannot be sent over gRPC; configure them on the server side."
        )

    def close(self) -> None:
        self.channel.close()