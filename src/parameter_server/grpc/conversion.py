"""Conversion between the Python data types and protobuf messages."""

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
from parameter_server.models.ownership import (
    KEY_SPACE_END,
    OwnershipEntry,
    OwnershipMap,
)


def task_id_to_proto(task_id: TaskId) -> parameter_server_pb2.TaskId:
    """Encode a TaskId."""

    return parameter_server_pb2.TaskId(
        worker_id=task_id.worker_id,
        sequence_number=task_id.sequence_number,
    )


def task_id_from_proto(proto_task_id: parameter_server_pb2.TaskId) -> TaskId:
    """Decode a TaskId."""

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


def key_range_to_proto(key_range):
    """Encode a KeyRange. An end of 2^64 does not fit in uint64, so it is sent as 0."""

    return parameter_server_pb2.KeyRange(
        start=key_range.start,
        end=0 if key_range.end == KEY_SPACE_END else key_range.end,
    )


def key_range_from_proto(proto):
    """Decode a KeyRange, reading an end of 0 as 2^64."""

    return KeyRange(
        start=proto.start,
        end=KEY_SPACE_END if proto.end == 0 else proto.end,
    )


def ownership_map_to_proto(ownership):
    return parameter_server_pb2.OwnershipMapProto(
        version=ownership.version,
        entries=[
            parameter_server_pb2.OwnershipEntryProto(
                key_range=key_range_to_proto(entry.key_range),
                primary=entry.primary,
                replicas=list(entry.replicas),
            )
            for entry in ownership.entries
        ],
    )


def ownership_map_from_proto(proto):
    entries = tuple(
        OwnershipEntry(
            key_range=key_range_from_proto(entry.key_range),
            primary=entry.primary,
            replicas=tuple(entry.replicas),
        )
        for entry in proto.entries
    )
    return OwnershipMap(version=proto.version, entries=entries)
