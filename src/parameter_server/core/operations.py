# Defines the UpdateRule callable signature and provides the default 
# stochastic gradient descent (SGD) implementation (w <- w - n * g).

from typing import Callable
from parameter_server.exceptions import InvalidArgument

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
        raise InvalidArgument(
            f"add_update_rule: weight width {len(w_vec)} != gradient width {len(g_vec)}"
        )
    return [w + lr * g for w, g in zip(w_vec, g_vec)]

def require_update_rule(rule: object) -> UpdateRule:
    """Return ``rule`` if it is callable, else raise ``InvalidArgumentError``.

    Called when a rule is *registered*, so the mistake (e.g. passing the result
    of a call instead of the function) surfaces immediately rather than on the
    first push.
    """
    if not callable(rule):
        raise InvalidArgument(
            f"update rule must be callable (w_vec, g_vec, lr) -> new_w_vec, got "
            f"{type(rule).__name__}"
        )
    return rule  # type: ignore[return-value]