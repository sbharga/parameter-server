"""GradientBatch: one push, validated and copied at submission time."""

from dataclasses import dataclass
import math
from typing import Sequence

from parameter_server.exceptions import InvalidArgument
from parameter_server.models.keys import KeySpec
from parameter_server.models.task_id import TaskId


@dataclass(frozen=True)
class GradientBatch:
    """Keys, a flat list of len(keys) * width gradient values, and the worker's iteration."""

    task_id: TaskId
    keys: KeySpec
    values: list[float]
    width: int = 1
    iteration: int = 0

    def __post_init__(self) -> None:
        """Validate types, width, iteration and length; copy the values as finite floats."""

        # Validate that task_id is a TaskId and keys is a KeySpec.
        if not isinstance(self.task_id, TaskId):
            raise InvalidArgument(
                f"task_id must be a TaskId, got {type(self.task_id).__name__}"
            )
        if not isinstance(self.keys, KeySpec):
            raise InvalidArgument(
                f"keys must be a KeyRange or KeyList, got {type(self.keys).__name__}"
            )

        # Validate that the width is a positive integer and that the values list matches the expected length.
        if (
            isinstance(self.width, bool)
            or not isinstance(self.width, int)
            or self.width < 1
        ):
            raise InvalidArgument(
                f"GradientBatch width must be an integer >= 1, got {self.width!r}"
            )

        # Validate that the iteration is a non-negative integer.
        if (
            isinstance(self.iteration, bool)
            or not isinstance(self.iteration, int)
            or self.iteration < 0
        ):
            raise InvalidArgument(
                f"GradientBatch iteration must be a non-negative integer, got {self.iteration!r}"
            )

        if isinstance(self.values, (str, bytes)) or not isinstance(
            self.values, Sequence
        ):
            raise InvalidArgument("GradientBatch values must be a sequence of floats")

        # Validate that the length of the values list matches the expected length based on the number of keys and the width.
        expected_len = len(self.keys) * self.width
        actual_len = len(self.values)
        if actual_len != expected_len:
            raise InvalidArgument(
                f"Push length mismatch: received {actual_len} floats, but target has "
                f"{len(self.keys)} keys with width={self.width} (expected {expected_len} floats)"
            )

        # Convert to float64 and reject non-numeric or NaN/Inf values
        clean_values: list[float] = []
        for idx, val in enumerate(self.values):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise InvalidArgument(
                    f"Gradient value at index {idx} is not a number: {val!r}, must be finite"
                )
            f_val = float(val)
            if not math.isfinite(f_val):
                raise InvalidArgument(
                    f"Gradient value at index {idx} must be finite (got {f_val}), must be finite"
                )
            clean_values.append(f_val)

        object.__setattr__(self, "values", clean_values)  # Store the cleaned values

    def aggregate_by_key(self) -> dict[int, list[float]]:
        """Return {key: gradient vector}, summing the vectors of duplicate keys."""

        aggregated: dict[int, list[float]] = {}
        w = self.width
        vals = self.values

        for i, key in enumerate(self.keys):
            start = i * w
            g_vec = vals[start : start + w]
            existing = aggregated.get(key)
            if existing is None:
                aggregated[key] = list(g_vec)
            else:
                for d in range(w):
                    existing[d] += g_vec[d]

        return aggregated
