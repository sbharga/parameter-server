"""``WeightStore``: the in-memory weight table of one parameter-server node."""

import math
import threading
from parameter_server.core.operations import UpdateRule, sgd_update_rule
from parameter_server.exceptions import InvalidArgument
from parameter_server.models.gradient_batch import GradientBatch
from parameter_server.models.keys import KeySpec
from parameter_server.storage.range_clocks import RangeClocks
from parameter_server.models.values import Ack, Values

from parameter_server.core.operations import (
    UpdateRule,
    require_update_rule,
    sgd_update_rule,
)
from collections.abc import Mapping
from parameter_server.exceptions import DependencyFailed, InvalidArgument

class WeightStore:
    # From section 5.3
    DEFAULT_MAX_KEYS_PER_REQUEST = 10_000_000
    DEFAULT_DEDUP_CAPACITY = 100_000


    def __init__(
            self,
            width: int = 1,
            learning_rate: float = 0.01,
            default_value: float = 0.0,
            update_rule: UpdateRule = sgd_update_rule,
            max_keys: int = DEFAULT_MAX_KEYS_PER_REQUEST
    ) -> None:
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise InvalidArgument(f"WeightStore width must be an int >= 1, got {width!r}")
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)):
            raise InvalidArgument(f"learning_rate must be numeric, got {learning_rate!r}")
        if not math.isfinite(float(learning_rate)):
            raise InvalidArgument(f"learning_rate must be finite, got {learning_rate}")
        if isinstance(default_value, bool) or not isinstance(default_value, (int, float)):
            raise InvalidArgument(f"default_value must be numeric, got {default_value!r}")
        if not math.isfinite(float(default_value)):
            raise InvalidArgument(f"default_value must be finite, got {default_value}")
        if isinstance(max_keys, bool) or not isinstance(max_keys, int) or max_keys < 1:
            raise InvalidArgument(f"max_keys must be an int >= 1, got {max_keys!r}")

        """Initializes the WeightStore with the specified parameters."""
        self._width = width
        self._learning_rate = learning_rate
        self._default_value = default_value
        self._update_rule = update_rule
        self._weights: dict[int, list[float]] = {} # e.g.
        self._clocks = RangeClocks()  # Part C3: per-range vector clocks
        self._max_keys = max_keys
        # allows the same thread to acquire the lock multiple times without causing a deadlock
        self._lock = threading.RLock() # used to protect access to the weights, clock, and applied pushes



    # config

    @property
    def width(self) -> int:
        """Return the width of each weight vector."""
        return self._width

    @property
    def learning_rate(self) -> float:
        """Return the learning rate."""
        return self._learning_rate

    @property
    def default_value(self) -> float:
        """Return the default value."""
        return self._default_value

    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        checked = self._check_learning_rate(value)
        with self._lock: # only one thread can change the learning rate at a time
            self._learning_rate = checked

    @staticmethod
    def _check_learning_rate(value: float) -> float:
        # check value is a float and > 0.0
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidArgument(f"learning_rate must be numeric, got {value!r}")
        lr = float(value)
        if not math.isfinite(lr):
            raise InvalidArgument(f"learning_rate must be finite, got {lr}")
        if lr <= 0.0:
            raise InvalidArgument(f"learning_rate must be > 0, got {lr}")
        return lr

    def set_update_rule(self, rule: UpdateRule) -> None:
        """Replace the update rule (A1: "a way to register the server-side update rule").

        Takes effect for pushes that *start applying* after this call returns;
        a push already inside its critical section finishes with the old rule.
        """
        checked = require_update_rule(rule)
        with self._lock:
            self._update_rule = checked


    # ------------------------------------------------------------------
    # Introspection (tests, harness observer, debugging)
    # ------------------------------------------------------------------
    @property
    def stored_key_count(self) -> int:
        """Number of keys that have actually been written (not the key-space size)."""
        with self._lock: # only one thread can read the weights at a time
            return len(self._weights)

    def clock_count(self) -> int:
        """Number of per-range vector clocks kept (C3)."""
        with self._lock:
            return len(self._clocks)

    # ------------------------------------------------------------------
    # Request validation
    # ------------------------------------------------------------------
    def _check_keys(self, keys: object) -> KeySpec:
        if not isinstance(keys, KeySpec):
            raise InvalidArgument(
                f"keys must be a KeyRange or KeyList, got {type(keys).__name__}"
            )
        if keys.size > self._max_keys:
            raise InvalidArgument(
                f"request covers {keys.size} keys, above max_keys_per_request="
                f"{self._max_keys}; split it into smaller ranges"
            )
        return keys

    # used for idempotent check of applied pushes
    def _applied_pushes(self) -> dict[tuple[int, int], tuple[KeySpec, int]]:
        """Return a copy of the applied pushes table.

        The key is (worker_id, iteration), the value is (keys, width).
        """
        with self._lock:
            return dict(self._applied_pushes)

    # ------------------------------------------------------------------
    # init_weights
    # ------------------------------------------------------------------
        


# pull ===========================================
    def pull(self, keys: KeySpec) -> Values:
        """Return the current weights for keys, in the order given
        
        Absent keys are filled with the default value (5.2: "Absent keys read as the initial value").
        A pull never grows the table
        Result is an independent copy of the weights plus snapshot of the clock, so the caller can mutate it without affecting the store.
        """

        keys = self._check_keys(keys)
        key_list = keys.to_keys()
        default_row = [self._default_value] * self._width
        data: list[float] = []
        with self._lock:
            # for each key in the requested keys, get the current weights from the store, or use the default row if the key is absent
            for key in key_list:
                row = self._weights.get(key)
                data.extend(default_row if row is None else row)
            clock_snapshot = self._clocks.get(keys)
        return Values(keys=key_list, data=data, width=self._width, clock=clock_snapshot)

# push ==========================================

    def push(self, batch: GradientBatch) -> Ack:
        """Apply a gradient batch to the weights.

        Returns an Ack with a snapshot of the clock *after* the push is applied.
        If the task id is a duplicate, returns the original ack with duplicate=True.

        Have removed idempotent check in this method
        """
        if not isinstance(batch, GradientBatch):
            raise InvalidArgument(
                f"batch must be a GradientBatch, got {type(batch).__name__}"
            )

        # Check batch's width matches stores width
        if batch.width != self._width:
            raise InvalidArgument(
                f"GradientBatch width {batch.width} does not match WeightStore width {self._width}"
            )

        keys = self._check_keys(batch.keys)
        # Apply the update rule to each key and value in the batch

        aggregated_gradients = batch.aggregate_by_key()

        with self._lock: # only one thread can apply a push at a time
            # 1. Idempotent check: if the task id has already been applied, return the original ack with duplicate=True
           # if batch.task_id in self._applied_pushes():
            #    original_ack = self._applied_pushes()[batch.task_id]
             #   return Ack(task_id=batch.task_id, clock=original_ack[1], duplicate=True)

            # 2. All or nothing: computing new rows without touching self._weights, so if the 
            # update rule raises, nothing is applied
            new_rows = {}
            for key, gradient in aggregated_gradients.items():
                # Absent keys read as the initial value (5.2)
                current_weights = self._weights.get(key, [self._default_value] * self._width)

                # Compute using the configured update rule
                updated_weights = self._update_rule(current_weights, gradient, self._learning_rate)
                new_rows[key] = updated_weights

            # 3. Commit the new rows to the store
            self._weights.update(new_rows) # big update for atomicity, instead of one row at a time


            # Part C3: advance the clocks of the pushed ranges only (splitting at the push boundaries)
            self._clocks.update(keys, batch.task_id.worker_id, batch.iteration)
            ack_clock_snapshot = self._clocks.get(keys)
            # Return fresh Ack; duplicate tracking belongs in ServerCore (D2)
            return Ack(task_id=batch.task_id, clock=ack_clock_snapshot, duplicate=False)
        