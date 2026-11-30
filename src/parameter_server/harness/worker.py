# Based of pseudocode from Section 5.4 Worker Emulation

# define a wait_for_bound function wait_for_bound(t - tau - 1)
# wait_for_bound(j): if j >= 1 wait for the push of iteration j
# tau = 0 -> previous iteration; tau = inf -> never waits

# put the worker iteration loop in a run function: the loop from section 5.4 is
"""
for t in 1..T:
    K = sample_keys(access, rng_k) # sorted, unique
    wait_for_bound(t - tau - 1) # consistency: see below t=0,t>0,t=inf
    hp = client.pull(K, iteration=t)
    W = hp.wait()
    sleep(sample(compute_ms) * (slowdown if straggler else 1))
    G = (W - w_star[K]) + N(0, noise_std) # gradient_type = target_diff
    hq = client.push(K, G, iteration=t, deps=[hp])
    record(t, hp, hq)
"""

# Currently, each worker is a single thread, but in the future, we will spawn each worker in a separate process and communicate over grpc

# workers execute T iterations of pull -> simulated compute sleep -> push, enforcing consistency delay bound tau and retry-on-failure semantics

# This file will also implement the Observer from Section 5.1 - being "a dedicated read-only client that periodically pulls the whole model
# to measure convergence without disturbing the workers"


import time
from parameter_server.client import ParameterServerClient, TaskHandle
from parameter_server.harness.config import ExperimentConfig
from parameter_server.harness.metrics import (
    ConvergenceRecord,
    IterationRecord,
    MetricsCollector,
    OpRecord,
    estimate_wire_bytes,
)
from parameter_server.harness.oracle import l2_distance
from parameter_server.harness.progress import ProgressClock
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
        hp = self.client.pull(self.full_range, iteration=iteration)
        w = hp.wait()
        dist = l2_distance(w.data, self.workload.w_star)
        self.metrics.record_convergence(
            ConvergenceRecord(ts_ns=time.time_ns(), iteration=iteration, dist_to_target=dist)
        )
        return dist


class WorkerEmulator:
    """Runs T iterations of pull -> sleep -> push."""

    def __init__(
            self,
            worker_id: int,
            client: ParameterServerClient,
            config: ExperimentConfig,
            workload: WorkloadGenerator,
            metrics: MetricsCollector,
            observer: Observer | None = None,
            progress: ProgressClock | None = None, # Clock shared by all workers, for C4 consistency bound
            pulled: ProgressClock | None = None, # Clock shared by all workers, for sequential lock-step
    ):
        self.worker_id = worker_id
        self.client = client
        self.config = config
        self.workload = workload
        self.metrics = metrics
        self.observer = observer
        self.rng_k = workload.worker_rng(worker_id)

        self.push_handles: dict[int, TaskHandle] = {}
        self.current_iteration = 0
        self.killed = False

        self.clock: dict[int, int] = {worker_id: 0}    # C4: clock[me] = c  <=> pushes 1..c acked
        self._acked_out_of_order: set[int] = set()     # acked, but an earlier push is still pending

        # C4 (SSP): shared by all workers.  progress = pushes completed, pulled = iteration pulled
        # (the latter only for sequential lock-step).  Workers must join before any thread starts.
        self.progress = progress if progress is not None else ProgressClock()
        self.pulled = pulled if pulled is not None else ProgressClock()
        self.progress.join(worker_id)
        self.pulled.join(worker_id)

    def leave(self) -> None:
        """Stop counting this worker in the bound (finished, or killed: F4)."""
        self.progress.leave(self.worker_id)
        self.pulled.leave(self.worker_id)

    def _advance_clock(self) -> None:
        """Drop finished pushes and move clock[me] forward over every contiguous acked iteration."""
        for i, hq in list(self.push_handles.items()):
            if hq.done():
                hq.wait()  # raises if the push failed, like a failed dependency would
                self._acked_out_of_order.add(i)
                del self.push_handles[i]
        c = self.clock[self.worker_id]
        while c + 1 in self._acked_out_of_order:
            c += 1
            self._acked_out_of_order.remove(c)
        self.clock[self.worker_id] = c

    def _wait_for_bound(self, iteration: int, mode: str, tau: int) -> None:
        """C4 (SSP): iteration t starts only once EVERY worker has completed iterations 1..t-tau-1.

        1. My own pushes up to t-tau-1 are waited on directly (a dependency resolved client-side,
           as RangeRouter._deps_for does), then my progress is published.  Publishing before
           waiting is what rules out deadlock.
        2. The shared vector clock detects when everyone else has caught up.
        """
        required = iteration - tau - 1    # run() already sets tau = 0 for sequential
        must_wait = mode != "eventual" and required >= 1
        if must_wait:
            for i in sorted(i for i in self.push_handles if i <= required):
                self.push_handles.pop(i).wait()  # raises if the push failed
                self._acked_out_of_order.add(i)
        self._advance_clock()                    # also picks up later pushes that are already done
        self.progress.publish(self.worker_id, self.clock[self.worker_id])
        if must_wait:
            self.progress.wait_until(self.worker_id, required)


    def run(self) -> None:
        """Main loop for the worker emulator."""
        T = self.config.workers.iterations
        mode = self.config.consistency.mode.lower()
        tau = 0 if mode == "sequential" else self.config.consistency.tau
        width = self.config.model.value_width

        for t in range(1, T + 1):
            if self.killed:
                break

            t_start = time.time_ns()

            # 1. K = sample_keys(access, rng_k)
            K = self.workload.sample_keys(self.rng_k)



            # 2. wait_for_bound(t - tau - 1), across all workers (SSP)
            self._wait_for_bound(t, mode, tau)
            if self.killed:
                break
            # Slowest worker whose updates are guaranteed to be in this pull (for staleness).
            oldest = self.progress.min_clock()

            # Observer (Section 5.3 observer_every) snapshots w(t-1) here: in sequential mode every
            # push of t-1 is applied and nobody can push t before this worker pulls t, so the
            # snapshot is exact.  The driver takes the final snapshot after iteration T.
            obs_every = self.config.output.observer_every
            if self.observer is not None and obs_every > 0 and t > 1 and (t - 1) % obs_every == 0:
                self.observer.observe(iteration=t - 1)

            # 3. hp = client.pull(K, iteration=t)
            t0 = time.perf_counter_ns()
            hp = self.client.pull(K, iteration=t)
            W = hp.wait()
            pull_ms = (time.perf_counter_ns() - t0) / 1e6

            # 4. sleep(sample(compute_ms) * (slowdown if straggler else 1))
            delay_s = self.workload.sample_compute_delay_s(self.worker_id, self.rng_k)
            if delay_s > 0:
                time.sleep(delay_s)

            # 5. G = (W - w_star[K]) + N(0, noise_std)
            G = self.workload.compute_gradients(self.worker_id, t, W, self.rng_k)

            # 6. hq = client.push(K, G, iteration=t, deps=[hp])
            # Sequential = lock-step: nobody pushes t until everyone has pulled t, so every worker
            # computes on the same w(t) -- what the X1 oracle (1 - eta*m)^t assumes (5.5).
            if mode == "sequential":
                self.pulled.publish(self.worker_id, t)
                self.pulled.wait_until(self.worker_id, t)
            t1 = time.perf_counter_ns()
            hq = self.client.push(hp, G, deps=[hp], iteration=t)
            self.push_handles[t] = hq
            push_ms = (time.perf_counter_ns() - t1) / 1e6

            # 7. record(t, hp, hq)
            self._record(t, t_start, K, width, pull_ms, push_ms, oldest)
            self.current_iteration = t

        # Ensure all async pushes finish before worker exits
        for hq in self.push_handles.values():
            if not self.killed:
                hq.wait()
        self.leave()

    def _record(self, t: int, t_start: int, K, width: int, pull_ms: float, push_ms: float, oldest: int) -> None:
        now = time.time_ns()
        p_out, p_in = estimate_wire_bytes("pull", K, width, reused_handle=False)
        q_out, q_in = estimate_wire_bytes("push", K, width, reused_handle=True)

        self.metrics.record_op(
            OpRecord(now, self.worker_id, t, "pull", len(K), p_out, p_in, pull_ms, "OK", 0)
        )
        self.metrics.record_op(
            OpRecord(now, self.worker_id, t, "push", len(K), q_out, q_in, push_ms, "OK", 0)
        )

        # Section 5.7 staleness, measured against the slowest worker: how many iterations behind
        # is the oldest progress guaranteed to be in this pull.  0 = sequential, <= tau = bounded.
        # (The newest data seen would include this worker's own last push, so it is ~always 0.)
        staleness = max(0, (t - 1) - oldest)
        self.metrics.record_iteration(
            IterationRecord(self.worker_id, t, t_start, now, staleness)
        )