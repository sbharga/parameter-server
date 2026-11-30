# Read YAML config, initialise CLusterHandle, WorkloadGenerator, MetricsCollector, Observer, WorkerEmulator threads and ScenarioEngine thread, and run the experiment.



# Loads configs


# Starts CLusterHandle



# Spawns workers and servers

# start ScenarioEngine Thread (when grpc is implemented, this will spawn in separate processes and communicate over grpc)


# Writes CSV/JSON files for the scenario

import argparse
from concurrent.futures import ThreadPoolExecutor
import time

from parameter_server.harness.cluster import ClusterHandle
from parameter_server.harness.config import ExperimentConfig, load_config
from parameter_server.harness.metrics import MetricsCollector # MetricsCollector needs to be implemented
from parameter_server.harness.progress import ProgressClock
from parameter_server.harness.scenario import ScenarioEngine
from parameter_server.harness.worker import Observer, WorkerEmulator
from parameter_server.harness.workload import WorkloadGenerator # WorkloadGenerator needs to be implemented


def run_experiment(config: ExperimentConfig) -> dict:
    """Section 5.1 Driver: launches cluster, spawns workers, runs scenario, writes results."""
    workload = WorkloadGenerator(config)
    metrics = MetricsCollector()

    # 1. Launch cluster
    cluster = ClusterHandle.start(
        servers=config.cluster.servers,
        replication=config.cluster.replication,
        opts=config,
    )

    try:
        # 2. Setup Observer and record initial distance at iteration 0
        observer = Observer(cluster.connect(worker_id=0), config, workload, metrics)
        observer.observe(iteration=0)

        # 3. Create emulated workers (1 .. count), passing observer to worker 1.  They share the
        # C4 progress clocks, and all join them here, before any worker thread starts.
        progress, pulled = ProgressClock(), ProgressClock()
        workers = {
            w_id: WorkerEmulator(
                worker_id=w_id,
                client=cluster.connect(worker_id=w_id),
                config=config,
                workload=workload,
                metrics=metrics,
                observer=observer if w_id == 1 else None,
                progress=progress,
                pulled=pulled,
            )
            for w_id in range(1, config.workers.count + 1)
        }

        # 4. Start Scenario Engine and Worker threads
        scenario = ScenarioEngine(config.scenario, cluster, workers, metrics)
        t0 = time.perf_counter()
        scenario.start()

        with ThreadPoolExecutor(max_workers=config.workers.count) as pool:
            futures = [pool.submit(w.run) for w in workers.values()]
            for f in futures:
                f.result()

        run_duration_s = time.perf_counter() - t0
        scenario.stop()

        # 5. Final observation after workers finish
        observer.observe(iteration=config.workers.iterations)
    finally:
        cluster.shutdown()

    # 6. Write ops.csv, iterations.csv, convergence.csv, events.csv, summary.json
    return metrics.write_all(config.output.dir, run_duration_s)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part B Harness")
    parser.add_argument(
        "--config",
        default="C:\\Users\\alasd\\OneDrive\\Desktop\\1. University\\Fourth Year\\Distributed Systems\\Coursework\\parameter-server\\configs\\x1_aggregation_correctness.yaml",
        help="Path to the experiment configuration file"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    summary = run_experiment(config)
    print(f"Done! Results written to {config.output.dir}")
    print(summary)


if __name__ == "__main__":
    main()