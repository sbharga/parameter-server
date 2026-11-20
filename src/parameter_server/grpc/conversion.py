from parameter_server import (
    Ack,
    InvalidArgument,
    KeyList,
    KeyRange,
    KeySpec,
    TaskId,
    Values,
)
from parameter_server.grpc import parameter_server_pb2


def task_id_to_proto(task_id: TaskId) -> parameter_server_pb2.TaskId:
    return parameter_server_pb2.TaskId(
        worker_id=task_id.worker_id,
        sequence_number=task_id.sequence_number,
    )


def task_id_from_proto(proto_task_id: parameter_server_pb2.TaskId) -> TaskId:
    return TaskId(
        worker_id=proto_task_id.worker_id,
        sequence_number=proto_task_id.sequence_number,
    )


def key_spec_from_proto(message: parameter_server_pb2.KeySpec) -> KeySpec:
    kind = message.WhichOneof("kind")
    if kind == "range":
        return KeyRange(start=message.range.start, end=message.range.end)
    if kind == "list":
        return KeyList(list(message.list.keys))
    raise InvalidArgument("Invalid KeySpec: must have either 'range' or 'list' set.")


def key_spec_to_proto(keys: KeySpec) -> parameter_server_pb2.KeySpec:
    if isinstance(keys, KeyRange):
        return parameter_server_pb2.KeySpec(
            range=parameter_server_pb2.KeyRange(start=keys.start, end=keys.end)
        )
    if isinstance(keys, KeyList):
        return parameter_server_pb2.KeySpec(
            list=parameter_server_pb2.KeyList(keys=list(keys.keys))
        )
    if isinstance(keys, (list, tuple)):
        return parameter_server_pb2.KeySpec(
            list=parameter_server_pb2.KeyList(keys=list(keys))
        )
    raise InvalidArgument(f"Unsupported KeySpec type: {type(keys).__name__}")


def values_to_proto(values: Values) -> parameter_server_pb2.Values:
    return parameter_server_pb2.Values(
        keys=list(values.keys),
        data=list(values.data),
        width=values.width,
        clock=dict(values.clock) if values.clock else {},
    )


def values_from_proto(proto_values: parameter_server_pb2.Values) -> Values:
    return Values(
        keys=list(proto_values.keys),
        data=list(proto_values.data),
        width=proto_values.width,
        clock=dict(proto_values.clock),
    )


def ack_to_proto(ack: Ack) -> parameter_server_pb2.Ack:
    return parameter_server_pb2.Ack(
        task_id=task_id_to_proto(ack.task_id),
        clock=dict(ack.clock) if ack.clock else {},
        duplicate=ack.duplicate,
    )


def ack_from_proto(proto_ack: parameter_server_pb2.Ack) -> Ack:
    return Ack(
        task_id=task_id_from_proto(proto_ack.task_id),
        clock=dict(proto_ack.clock),
        duplicate=proto_ack.duplicate,
    )