# Manages the core vector of 64-bit floats per key, lazily initializes absent keys, 
# and performs atomic updates under a reentrant lock. It aggregates gradients by key 
# first to safely handle duplicate keys in sparse lists.

import math
import threading
from parameter_server.core.operations import UpdateRule, sgd_update_rule
from parameter_server.exceptions import InvalidArgumentError
from parameter_server.models.gradient_batch import GradientBatch
from parameter_server.models.keys import KeySpec
from parameter_server.models.values import Ack, Values

class WeightStore:
    def __init__(
            self,
            width: int = 1,
            learning_rate: float = 0.01,
            default_value: float = 0.0,
            update_rule: UpdateRule = sgd_update_rule
    ) -> None:
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise InvalidArgumentError(f"WeightStore width must be an int >= 1, got {width!r}")
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)):
            raise InvalidArgumentError(f"learning_rate must be numeric, got {learning_rate!r}")
        if not math.isfinite(float(learning_rate)):
            raise InvalidArgumentError(f"learning_rate must be finite, got {learning_rate}")
        if isinstance(default_value, bool) or not isinstance(default_value, (int, float)):
            raise InvalidArgumentError(f"default_value must be numeric, got {default_value!r}")
        if not math.isfinite(float(default_value)):
            raise InvalidArgumentError(f"default_value must be finite, got {default_value}")

        
        self.width = width
        self.learning_rate = learning_rate
        self.default_value = default_value
        self._update_rule = update_rule
        self._weights: dict[int, list[float]] = {}
        self._clock: dict[int, int] = {}  # worker_id -> latest iteration applied - not sure about this
        self._lock = threading.RLock() # not sure about this

    