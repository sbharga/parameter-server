"""C3 evidence: how many vector clocks one server keeps under different workloads.

Feeds the harness's key streams into a WeightStore that owns the whole key space.

    uv run python scripts/clock_counts.py

Aligned dense ranges keep a small, fixed number of clocks. Dense ranges at random offsets
and sparse keys keep splitting ranges, so the count keeps growing. It is limited by the
number of distinct boundaries, since clocks are never merged.
"""

import dataclasses

from parameter_server.harness.config import AccessConfig, ExperimentConfig, ModelConfig, WorkersConfig
from parameter_server.models.gradient_batch import GradientBatch
from parameter_server.models.keys import KeyRange
from parameter_server.models.task_id import TaskId
from parameter_server.harness.workload import WorkloadGenerator
from parameter_server.storage.weight_store import WeightStore

NUM_KEYS = 10_000
WORKERS = 8
ITERATIONS = 200
CHECKPOINTS = (1, 10, 50, 100, 200)

WORKLOADS = {
    "dense, aligned ranges": AccessConfig(mode="dense", range_size=1000),
    "dense, random offsets": AccessConfig(mode="dense", range_size=1000),
    "sparse, zipf single keys": AccessConfig(mode="sparse", keys_per_iter=100, zipf_s=1.1),
}


def keys_for(name, workload, rng):
    """Sample keys, snapping to block boundaries for the aligned workload."""

    keys = workload.sample_keys(rng)
    if name.startswith("dense, aligned"):
        # Snap the range to a multiple of its size, so pushes always cover the same blocks.
        size = len(keys)
        start = keys.start // size * size
        keys = KeyRange(start, start + size)
    return keys


def run(name, access):
    """Return the clock count at each checkpoint and the number of distinct keys touched."""

    config = ExperimentConfig(
        model=ModelConfig(num_keys=NUM_KEYS),
        workers=WorkersConfig(count=WORKERS, iterations=ITERATIONS),
        access=access,
    )
    workload = WorkloadGenerator(config)
    store = WeightStore(width=1)
    rngs = {w: workload.worker_rng(w) for w in range(1, WORKERS + 1)}
    touched = set()
    counts = []
    seq = 0
    for t in range(1, ITERATIONS + 1):
        for w, rng in rngs.items():
            keys = keys_for(name, workload, rng)
            touched.update(keys)
            seq += 1
            store.push(GradientBatch(TaskId(w, seq), keys, [0.0] * len(keys), width=1, iteration=t))
        if t in CHECKPOINTS:
            counts.append(store.clock_count())
    return counts, len(touched)


def main():
    header = f"{'workload':<26}" + "".join(f"{'t=' + str(t):>9}" for t in CHECKPOINTS) + f"{'keys touched':>14}"
    print(f"Clocks kept by one server ({WORKERS} workers, {NUM_KEYS} keys)")
    print(header)
    print("-" * len(header))
    for name, access in WORKLOADS.items():
        counts, touched = run(name, dataclasses.replace(access))
        print(f"{name:<26}" + "".join(f"{c:>9}" for c in counts) + f"{touched:>14}")


if __name__ == "__main__":
    main()
