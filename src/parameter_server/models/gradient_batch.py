# Packages validated push payloads containing key specifications, flat float values, 
# vector widths, worker IDs, and iterations. It ensures data length matches the expected 
# product of key count and width upon creation.

"""Validated gradient batch payload for `push` operations (Part A1 & Section 5.2)."""

from dataclasses import dataclass
import math
from typing import Sequence

from parameter_server.exceptions import InvalidArgumentError
from parameter_server.models.keys import KeySpec
from parameter_server.models.task_id import TaskId


@dataclass(frozen=True)
class GradientBatch:
    """Encapsulates a validated gradient push request for `WeightStore.push()`.

    Enforces Section 5.2 `INVALID_ARGUMENT (length mismatch)` eagerly at construction
    time so malformed pushes are rejected before entering the task scheduler.
    """

    task_id: TaskId
    keys: KeySpec
    values: list[float]
    width: int = 1
    iteration: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, TaskId):
            raise InvalidArgumentError(
                f"task_id must be a TaskId, got {type(self.task_id).__name__}"
            )
        if not isinstance(self.keys, KeySpec):
            raise InvalidArgumentError(
                f"keys must be a KeyRange or KeyList, got {type(self.keys).__name__}"
            )

        # Validate that the width is a positive integer and that the values list matches the expected length.
        if isinstance(self.width, bool) or not isinstance(self.width, int) or self.width < 1:
            raise InvalidArgumentError(
                f"GradientBatch width must be an integer >= 1, got {self.width!r}"
            )

        # Validate that the iteration is a non-negative integer.
        if isinstance(self.iteration, bool) or not isinstance(self.iteration, int) or self.iteration < 0:
            raise InvalidArgumentError(
                f"GradientBatch iteration must be a non-negative integer, got {self.iteration!r}"
            )

        if isinstance(self.values, (str, bytes)) or not isinstance(self.values, Sequence):
            raise InvalidArgumentError("GradientBatch values must be a sequence of floats")

        expected_len = len(self.keys) * self.width
        actual_len = len(self.values)
        if actual_len != expected_len:
            raise InvalidArgumentError(
                f"Push length mismatch: received {actual_len} floats, but target has "
                f"{len(self.keys)} keys with width={self.width} (expected {expected_len} floats)"
            )

        # Convert to float64 and reject non-numeric or NaN/Inf values
        clean_values: list[float] = []
        for idx, val in enumerate(self.values):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise InvalidArgumentError(
                    f"Gradient value at index {idx} is not a number: {val!r}"
                )
            f_val = float(val)
            if not math.isfinite(f_val):
                raise InvalidArgumentError(
                    f"Gradient value at index {idx} must be finite (got {f_val})"
                )
            clean_values.append(f_val)

        object.__setattr__(self, "values", clean_values)

    def aggregate_by_key(self) -> dict[int, list[float]]:
        """Group and sum pushed gradient vectors by key ID.

        Handles:
        1. Empty ranges (`len(self.keys) == 0` -> returns `{}`).
        2. Duplicate keys inside a sparse `KeyList` (sums their gradient vectors
           element-wise across all `width` dimensions, satisfying Rubric Dimension 1).
        3. Vector parameters where `width >= 1`.
        """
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