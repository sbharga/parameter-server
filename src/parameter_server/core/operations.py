# Defines the UpdateRule callable signature and provides the default 
# stochastic gradient descent (SGD) implementation (w <- w - n * g).

from typing import Callable
from parameter_server.exceptions import InvalidArgumentError

# Signature: (w_vec, g_vec, learning_rate) -> new_w_vec
UpdateRule = Callable[[list[float], list[float], float], list[float]]

# Default SGD update rule implementation.
def sgd_update_rule(w_vec: list[float], g_vec: list[float], lr: float) -> list[float]:
    """Plain stochastic gradient descent: ``w <- w - lr * g`` element-wise."""
    return [w - lr * g for w, g in zip(w_vec, g_vec)]


# Alternative additive update rule implementation.
def add_update_rule(w_vec: list[float], g_vec: list[float], lr: float) -> list[float]:
    """Additive update rule: ``w <- w + lr * g`` element-wise."""
    if len(w_vec) != len(g_vec):
        raise InvalidArgumentError(
            f"add_update_rule: weight width {len(w_vec)} != gradient width {len(g_vec)}"
        )
    return [w + lr * g for w, g in zip(w_vec, g_vec)]