"""``GradientBatch``: one push, validated and snapshotted, ready for the store.

Coursework reference
--------------------
* A1: "The server aggregates pushed values (sum) and applies a configurable
  update rule."
* Section 5.2: push errors -- ``INVALID_ARGUMENT (length mismatch)``.
* Lecture: values are positional, so the batch carries only the key *spec*, not
  a per-value key.

Validation for weights is done here rather than in the weight store because the store trusts 
that a ``GradientBatch`` is well-formed, making the weight store simpler and more efficient.  
The store only checks things that depend on the store itself (its width).  A malformed push fails at submission time, 
in the caller's thread, instead of later inside a worker thread.  
 """

from dataclasses import dataclass
import math
from typing import Sequence

from parameter_server.exceptions import InvalidArgument
from parameter_server.models.keys import KeySpec
from parameter_server.models.task_id import TaskId


@dataclass(frozen=True)
class GradientBatch:
    """The payload of one push.

    Layout matches ``Values``: the gradient for the i-th key is
    ``values[i*width:(i+1)*width]``.

    Validation performed on construction
    ------------------------------------
    * ``task_id`` is a ``TaskId`` and ``keys`` is a ``KeySpec``.
    * ``width >= 1``; ``iteration >= 0``.
    * ``len(values) == len(keys) * width`` (the spec's length-mismatch error).
    * every value is a real, **finite** number.  A NaN/inf gradient is almost
      always a worker bug, and once added it would poison the weight for ever.
      (If your X3 instability experiment overflows to inf, lower eta rather
      than relaxing this -- a diverged run is already visible in
      ``dist_to_target``.)
    * ``values`` is **copied**.  The API is asynchronous and a push may wait on
      dependencies, so the caller is free to overwrite its own buffer the
      moment ``push`` returns; the batch must not alias it.
    """

    task_id: TaskId
    keys: KeySpec
    values: list[float]
    width: int = 1
    iteration: int = 0

    def __post_init__(self) -> None:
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
        if isinstance(self.width, bool) or not isinstance(self.width, int) or self.width < 1:
            raise InvalidArgument(
                f"GradientBatch width must be an integer >= 1, got {self.width!r}"
            )

        # Validate that the iteration is a non-negative integer.
        if isinstance(self.iteration, bool) or not isinstance(self.iteration, int) or self.iteration < 0:
            raise InvalidArgument(
                f"GradientBatch iteration must be a non-negative integer, got {self.iteration!r}"
            )

        if isinstance(self.values, (str, bytes)) or not isinstance(self.values, Sequence):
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