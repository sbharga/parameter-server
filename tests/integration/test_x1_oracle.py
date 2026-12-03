"""X1 (Section 5.5): in sequential mode the measured distance must match the formula
||w(t) - w*|| = |1 - eta*m|^t * ||w(0) - w*||  to numerical precision.

Runs a tiny experiment end to end: real server processes, the manager, routing over two
servers, the worker threads and the observer.
"""

import csv

import pytest

from parameter_server.harness.config import (
    AccessConfig,
    ClusterConfig,
    ComputeDistConfig,
    ConsistencyConfig,
    ExperimentConfig,
    ModelConfig,
    OutputConfig,
    WorkersConfig,
)
from parameter_server.harness.driver import run_experiment
from parameter_server.harness.oracle import expected_target_diff_distance


def test_sequential_distance_matches_the_oracle(tmp_path):
    lr, workers = 0.05, 2
    config = ExperimentConfig(
        experiment="x1_test",
        cluster=ClusterConfig(servers=2),
        consistency=ConsistencyConfig(mode="sequential"),
        model=ModelConfig(num_keys=200, learning_rate=lr),
        workers=WorkersConfig(
            count=workers, iterations=10, compute_ms=ComputeDistConfig(dist="constant", median=0)
        ),
        # Every worker pushes the whole key range each iteration, so m = number of workers.
        access=AccessConfig(mode="dense", range_size=200),
        output=OutputConfig(dir=str(tmp_path), observer_every=2),
    )

    summary = run_experiment(config)

    points = sorted((r["iteration"], r["dist"]) for r in _read_convergence(tmp_path))
    d0 = points[0][1]
    assert len(points) >= 5
    for t, dist in points:
        assert dist == pytest.approx(expected_target_diff_distance(d0, lr, workers, t), rel=1e-9)
    assert summary["max_lag"] == 0


def _read_convergence(out_dir):
    with (out_dir / "convergence.csv").open() as f:
        return [
            {"iteration": int(r["iteration"]), "dist": float(r["dist_to_target"])}
            for r in csv.DictReader(f)
        ]
