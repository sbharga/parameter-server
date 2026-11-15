import math
from parameter_server.models.keys import KeySpec

# Calculates the L2 distance between two vectors w and w_star. (Euclid distance)
def l2_distance(w: list[float], w_star: list[float]) -> float: ...

# formula for section 5.5? i think
def expected_target_diff_distance(w0_dist: float, lr: float, m_workers: int, t: int) -> float: ...

# there is more