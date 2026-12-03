"""Converts the forms a caller may pass as keys and dependencies into KeySpec and TaskId values."""

from parameter_server.client.handle import TaskHandle
from parameter_server.exceptions import InvalidArgument
from parameter_server.models.keys import KeyList, KeyRange, KeySpec


# Turns whatever the worker passed into a KeyRange or KeyList. Bad bounds raise InvalidArgument here.
def normalize_target(target):
    """Turn target into a KeySpec.

    Accepts a KeySpec, an earlier handle (reuses its keys), a single int, a (begin, end)
    tuple, a range or a list. Raises InvalidArgument otherwise.
    """
    if isinstance(target, KeySpec):
        return target

    # Reuse the keys of an earlier pull.
    if isinstance(target, TaskHandle):
        return target.keys

    # A single key is an ordinary key-value access.
    if isinstance(target, int):
        return KeyRange(target, target + 1)

    # (begin, end) means the range [begin, end).
    if isinstance(target, tuple) and len(target) == 2:
        return KeyRange(target[0], target[1])

    if isinstance(target, range):
        if target.step == 1:
            return KeyRange(target.start, target.stop)
        return KeyList(target)

    if isinstance(target, list):
        return KeyList(target)

    raise InvalidArgument(
        f"Unsupported target {target!r}: expected (begin, end), range, list of keys, int or TaskHandle"
    )


# Replaces each handle with its TaskId. TaskRecord rejects anything that is not a TaskId.
def normalize_deps(deps):
    """Replace each handle in deps with its TaskId."""
    task_ids = []
    for dep in deps:
        if isinstance(dep, TaskHandle):
            task_ids.append(dep.task_id)
        else:
            task_ids.append(dep)
    return task_ids
