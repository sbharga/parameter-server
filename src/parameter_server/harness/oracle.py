# Section B3: closed-form expectations the measured results are checked against.

import math

from parameter_server.harness.config import ExperimentConfig
from parameter_server.harness.workload import WorkloadGenerator, fixed_gradient


def l2_distance(w: list[float], w_star: list[float]) -> float:
    """Euclidean distance between two flat weight vectors."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(w, w_star)))


def expected_target_diff_distance(w0_dist: float, lr: float, m_workers: int, t: int) -> float:
    """||w(t) - w*|| = |1 - lr*m|^t * ||w(0) - w*|| for m workers pushing (w - w*) each step."""
    return abs(1.0 - lr * m_workers) ** t * w0_dist


def expected_fixed_weights(config: ExperimentConfig, workload: WorkloadGenerator) -> list[float]:
    """Final weights after every worker's T pushes of the `fixed` gradient, applied exactly once.

    w = w(0) - lr * sum over (worker, iteration) of g. Replays each worker's key stream.
    """
    m = config.model
    width = m.value_width
    total = [0.0] * (m.num_keys * width)  # init == "zeros"
    for w_id in range(1, config.workers.count + 1):
        rng = workload.worker_rng(w_id)
        for t in range(1, config.workers.iterations + 1):
            for k in workload.sample_keys(rng):
                for j in range(width):
                    total[k * width + j] += fixed_gradient(w_id, t, k, j)
    return [-m.learning_rate * g for g in total]
