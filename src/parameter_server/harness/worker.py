import queue
import threading
import time
from parameter_server.client import ParameterServerClient
from parameter_server.exceptions import ParameterServerError
from parameter_server.harness.config import ExperimentConfig
from parameter_server.harness.metrics import (
    ConvergenceRecord,
    IterationRecord,
    MetricsCollector,
    OpRecord,
    estimate_wire_bytes,
)
from parameter_server.harness.oracle import l2_distance
from parameter_server.client.progress import ProgressClock
from parameter_server.harness.workload import WorkloadGenerator
from parameter_server.models.keys import KeyRange


class Observer:
    """Dedicated read-only client that periodically pulls the whole model."""

    def __init__(
        self,
        client: ParameterServerClient,
        config: ExperimentConfig,
        workload: WorkloadGenerator,
        metrics: MetricsCollector,
    ):
        self.client = client
        self.full_range = KeyRange(0, config.model.num_keys)
        self.workload = workload
        self.metrics = metrics

    def observe(self, iteration: int) -> float:
        """Pull the whole model, record its distance to w* and return it."""

        hp = self.client.pull(self.full_range, iteration=iteration)
        w = hp.wait()
        dist = l2_distance(w.data, self.workload.w_star)
        self.metrics.record_convergence(
            ConvergenceRecord(
                ts_ns=time.time_ns(), iteration=iteration, dist_to_target=dist
            )
        )
        return dist


class WorkerEmulator:
    def __init__(
        self,
        worker_id: int,
        client: ParameterServerClient,
        config: ExperimentConfig,
        workload: WorkloadGenerator,
        metrics: MetricsCollector,
        observer: Observer | None = None,
        pulled: ProgressClock
        | None = None,  # shared by all workers, for sequential lock-step
    ):
        """Set up the worker's client, key stream and the shared sequential barrier (pulled)."""

        self.worker_id = worker_id
        self.client = client
        self.config = config
        self.workload = workload
        self.metrics = metrics
        self.observer = observer
        self.rng_k = workload.worker_rng(worker_id)

        self.current_iteration = 0
        self.killed = False

        # Sequential lock-step for the X1 oracle: nobody pushes iteration t until every worker
        # has pulled it.  Workers must join before any thread starts.
        self.pulled = pulled if pulled is not None else ProgressClock()
        self.pulled.join(worker_id)

        # Push latency is the round trip to the acknowledgement, not just the submit call.
        # A collector thread waits for each push's Ack so the training loop never blocks on it
        # (which would turn eventual consistency into sequential).  Pushes are collected in
        # order, so a push that is acked before an earlier one is recorded slightly late.
        self._acks: queue.Queue = queue.Queue()

    def _collect_acks(self) -> None:
        while True:
            item = self._acks.get()
            if item is None:
                return
            t, hq, n_keys, q_out, q_in = item
            try:
                ack = hq.wait()
                status = "DUPLICATE" if ack.duplicate else "OK"
            except ParameterServerError as exc:
                status = type(exc).__name__
            latency_ms = (time.perf_counter_ns() - hq.submitted_ns) / 1e6
            self.metrics.record_op(
                OpRecord(
                    time.time_ns(),
                    self.worker_id,
                    t,
                    "push",
                    n_keys,
                    q_out,
                    q_in,
                    latency_ms,
                    status,
                    hq.retries,
                )
            )

    def leave(self) -> None:
        """Stop counting this worker in the bound (finished, or killed)."""

        self.client.leave()
        self.pulled.leave(self.worker_id)

    def run(self) -> None:
        """Run the training loop with an Ack collector, then leave the progress clocks."""

        T = self.config.workers.iterations
        mode = self.config.consistency.mode
        tau = self.config.consistency.tau
        width = self.config.model.value_width

        collector = threading.Thread(target=self._collect_acks, daemon=True)
        collector.start()
        try:
            self._loop(T, mode, tau, width)
        finally:
            self._acks.put(None)
            collector.join()
            self.leave()  # even after a crash, so the others are not blocked by the bound

    def _loop(self, T, mode, tau, width) -> None:
        """The iterations: pull, compute, push, record."""

        for t in range(1, T + 1):
            if self.killed:
                break
            t_start = time.time_ns()

            # 1. K = sample_keys(access, rng_k)
            K = self.workload.sample_keys(self.rng_k)

            # 2 + 3. wait_for_bound(t - tau - 1), then hp = client.pull(K, iteration=t)
            hp = self.client.pull(K, iteration=t, consistency=mode, tau=tau)
            slowest = (
                self.client.progress.min_clock()
            )  # slowest worker when the pull was sent
            W = hp.wait()
            pull_ms = (time.perf_counter_ns() - hp.submitted_ns) / 1e6
            if self.killed:
                break

            # 3. observer.observe(t - 1) if configured and every obs_every iterations
            obs_every = self.config.output.observer_every
            if (
                self.observer is not None
                and obs_every > 0
                and t > 1
                and (t - 1) % obs_every == 0
            ):
                self.observer.observe(iteration=t - 1)

            # 4. sleep(sample(compute_ms) * (slowdown if straggler else 1))
            delay_s = self.workload.sample_compute_delay_s(self.worker_id, self.rng_k)
            if delay_s > 0:
                time.sleep(delay_s)

            # 5. G = (W - w_star[K]) + N(0, noise_std)
            G = self.workload.compute_gradients(self.worker_id, t, W, self.rng_k)

            # 6. hq = client.push(K, G, iteration=t, deps=[hp])
            # Sequential = lock-step: nobody pushes t until everyone has pulled t, so every worker
            # computes on the same w(t), which the X1 oracle (1 - eta*m)^t assumes.
            if mode == "sequential":
                self.pulled.publish(self.worker_id, t)
                self.pulled.wait_until(self.worker_id, t)
            hq = self.client.push(hp, G, deps=[hp], iteration=t)
            q_out, q_in = estimate_wire_bytes("push", K, width)
            self._acks.put((t, hq, len(K), q_out, q_in))  # latency recorded at the Ack

            # 7. record(t, hp, hq)
            self._record(t, t_start, K, width, pull_ms, hp.retries, W, slowest)
            self.current_iteration = t

        if not self.killed:
            self.client.flush()  # make sure every push is applied before leaving

    def _record(self, t, t_start, K, width, pull_ms, pull_retries, W, slowest) -> None:
        """Record the pull and the iteration, including staleness and lag."""

        now = time.time_ns()
        p_out, p_in = estimate_wire_bytes("pull", K, width)

        self.metrics.record_op(
            OpRecord(
                now,
                self.worker_id,
                t,
                "pull",
                len(K),
                p_out,
                p_in,
                pull_ms,
                "OK",
                pull_retries,
            )
        )

        # Calculate staleness and lag.
        others = [it for w, it in W.clock.items() if w != self.worker_id]
        staleness = max(0, (t - 1) - max(others, default=0))
        # How far behind the slowest worker was: what the consistency bound limits (<= tau).
        lag = max(0, (t - 1) - slowest)
        self.metrics.record_iteration(
            IterationRecord(self.worker_id, t, t_start, now, staleness, lag)
        )
