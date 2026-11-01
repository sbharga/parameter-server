"""``WeightStore``: the in-memory weight table of one parameter-server node.

This is the heart of Part A.  Everything above it (scheduler, ServerCore,
client) exists to call ``pull`` and ``push`` at the right time; everything
that makes the system *correct* lives here.

Coursework references
---------------------
A1  "a vector of 64-bit floats per key (keys are 64-bit integers; value width >= 1)"
A1  "Concurrent pushes to one key must not be lost or corrupted."
A1  "applies a configurable update rule (default SGD)"
5.2 "Absent keys read as the initial value."          -> lazy table + default_value
5.2 push is "Idempotent per TaskId."                  -> duplicate suppression
5.2 push error INVALID_ARGUMENT (length mismatch)     -> validated, nothing applied
5.5 oracle: measured distance must match the formula "to numerical precision"
Rubric 1 (Correctness): "Edge cases (empty ranges, duplicate keys, width > 1)
    handled and tested."

Concurrency model
-----------------
One ``RLock`` guards the weights, the clock and the duplicate table.  A push
holds it for its whole apply phase, and a pull holds it while copying, so:

* concurrent pushes to the same key are serialised -> none lost, none torn;
* a pull sees a *consistent snapshot*: it can never observe half of a
  multi-key push (this matters once you compare weights against the oracle).

Coarse locking is deliberately the simplest thing that is obviously correct.
In Part C each server owns only a slice of the key space, which already splits
the contention; finer striping is an optimisation you can *measure* in X2.

All-or-nothing pushes
---------------------
``push`` first computes every new row *without touching the table*, then
commits them in a separate loop that cannot fail.  If the update rule raises
(or returns the wrong width) on the 4,000th key, the store is exactly as it
was before the call -- no half-applied gradient, no clock bump, and the task id
is not recorded, so a corrected retry is not mistaken for a duplicate.

Exactly-once pushes
-------------------
Each applied ``TaskId`` is remembered (with a fingerprint of its keys) and a
repeat returns the *original* ack with ``duplicate=True`` without applying
again.  This single check is what lets a client retry after a timeout safely
(Figure 8).  The dedup check and the apply are inside the same critical
section, which is why the check lives here rather than in ``ServerCore``:
two separate locks would leave a window in which two copies of one retry both
pass the check.
"""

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

        """Initializes the WeightStore with the specified parameters."""
        self.width = width
        self.learning_rate = learning_rate
        self.default_value = default_value
        self._update_rule = update_rule
        self._weights: dict[int, list[float]] = {}
        self._clock: dict[int, int] = {}  # worker_id -> latest iteration applied - not sure about this
        self._lock = threading.RLock() # not sure about this

    