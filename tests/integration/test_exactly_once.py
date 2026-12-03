"""End-to-end correctness under concurrency and relaxed consistency (Sections 5.5 and 2.6).

* gradient: fixed -> the final weights do not depend on timing, so any lost or duplicated push
  changes the answer.  Run over 3 servers, value width 2, sparse Zipf keys (requests split
  across servers), several concurrent workers, and every consistency model.
* bounded delay -> no worker ever starts iteration t before every worker finished t - tau - 1.
"""

import csv

import pytest

from parameter_server.harness.config import (
    AccessConfig,
    ClusterConfig,
    ComputeDistConfig,
    ConsistencyConfig,
    ExperimentConfig,
    GradientConfig,
    ModelConfig,
    OutputConfig,
    StragglerConfig,
    WorkersConfig,
)
from parameter_server.harness.driver import run_experiment
from parameter_server.harness.oracle import expected_fixed_weights, l2_distance
from parameter_server.harness.workload import WorkloadGenerator


@pytest.mark.parametrize("mode,tau", [("eventual", 0), ("bounded", 2), ("sequential", 0)])
def test_fixed_gradients_are_applied_exactly_once(tmp_path, mode, tau):
    config = ExperimentConfig(
        experiment="exactly_once",
        seed=7,
        cluster=ClusterConfig(servers=3),
        consistency=ConsistencyConfig(mode=mode, tau=tau),
        model=ModelConfig(num_keys=600, value_width=2, learning_rate=0.5),
        workers=WorkersConfig(
            count=4, iterations=8, compute_ms=ComputeDistConfig(dist="lognormal", median=1, sigma=0.5)
        ),
        access=AccessConfig(mode="sparse", keys_per_iter=60, zipf_s=1.1, scatter=True),
        gradient=GradientConfig(type="fixed"),
        output=OutputConfig(dir=str(tmp_path), observer_every=0),
    )
    workload = WorkloadGenerator(config)

    summary = run_experiment(config)

    expected = l2_distance(expected_fixed_weights(config, workload), workload.w_star)
    assert summary["final_dist_to_target"] == pytest.approx(expected, rel=1e-12)
    with (tmp_path / "ops.csv").open() as f:
        pushes = [r for r in csv.DictReader(f) if r["op"] == "push"]
    assert len(pushes) == 4 * 8
    assert all(r["status"] == "OK" for r in pushes)


def test_bounded_delay_never_runs_more_than_tau_ahead(tmp_path):
    tau = 2
    config = ExperimentConfig(
        experiment="bounded",
        cluster=ClusterConfig(servers=2),
        consistency=ConsistencyConfig(mode="bounded", tau=tau),
        model=ModelConfig(num_keys=400, learning_rate=0.1),
        workers=WorkersConfig(
            count=4,
            iterations=12,
            compute_ms=ComputeDistConfig(dist="constant", median=2),
            stragglers=StragglerConfig(fraction=0.25, slowdown=10),  # one slow worker
        ),
        access=AccessConfig(mode="dense", range_size=100),
        output=OutputConfig(dir=str(tmp_path), observer_every=0),
    )

    summary = run_experiment(config)

    assert summary["iterations"] == 4 * 12
    assert summary["max_lag"] <= tau
    assert summary["max_lag"] >= 1  # the fast workers really did run ahead of the straggler
