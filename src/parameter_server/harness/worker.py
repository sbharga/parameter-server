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
from parameter_server.harness.workload import WorkloadGenerator
from parameter_server.models.keys import KeyRange
from parameter_server.models.vector_clock import dominates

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

    # Returns the list of dependencies for a given iteration based on the consistency mode and tau.`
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

    def _bound_dependencies(self, iteration: int, mode: str, tau: int) -> list[TaskHandle]:
        """C4: iteration t may start once this worker's pushes 1..t-tau-1 have completed (5.4).

        The vector clock detects an already-satisfied bound (no deps sent); otherwise the
        outstanding pushes become task dependencies (A3) and the scheduler does the waiting.
        """
        if mode == "eventual":            # tau = infinity: never waits
            return []
        required = iteration - tau - 1    # run() already sets tau = 0 for sequential
        if required < 1:
            return []
        self._advance_clock()
        if dominates(self.clock, {self.worker_id: required}):
            return []
        return [hq for i, hq in self.push_handles.items() if i <= required]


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



            # 2. Determine the dependencies for the pull operation
            pull_deps = self._bound_dependencies(t, mode, tau)

            # 3. hp = client.pull(K, iteration=t)
            t0 = time.perf_counter_ns()
            hp = self.client.pull(K, deps=pull_deps, iteration=t)
            W = hp.wait()
            pull_ms = (time.perf_counter_ns() - t0) / 1e6

            # 4. sleep(sample(compute_ms) * (slowdown if straggler else 1))
            delay_s = self.workload.sample_compute_delay_s(self.worker_id, self.rng_k)
            if delay_s > 0:
                time.sleep(delay_s)

            # 5. G = (W - w_star[K]) + N(0, noise_std)
            G = self.workload.compute_gradients(self.worker_id, t, W, self.rng_k)

            # 6. hq = client.push(K, G, iteration=t, deps=[hp])
            t1 = time.perf_counter_ns()
            hq = self.client.push(hp, G, deps=[hp], iteration=t)
            self.push_handles[t] = hq
            push_ms = (time.perf_counter_ns() - t1) / 1e6

            # 7. record(t, hp, hq)
            self._record(t, t_start, K, W, width, pull_ms, push_ms)
            self.current_iteration = t

            # Periodically trigger observer every `observer_every` iterations (Section 5.3)
            obs_every = self.config.output.observer_every
            if self.observer is not None and obs_every > 0 and t % obs_every == 0:
                self.observer.observe(iteration=t)

        # Ensure all async pushes finish before worker exits
        for hq in self.push_handles.values():
            if not self.killed:
                hq.wait()

    def _record(self, t: int, t_start: int, K, W, width: int, pull_ms: float, push_ms: float) -> None:
        now = time.time_ns()
        p_out, p_in = estimate_wire_bytes("pull", K, width, reused_handle=False)
        q_out, q_in = estimate_wire_bytes("push", K, width, reused_handle=True)

        self.metrics.record_op(
            OpRecord(now, self.worker_id, t, "pull", len(K), p_out, p_in, pull_ms, "OK", 0)
        )
        self.metrics.record_op(
            OpRecord(now, self.worker_id, t, "push", len(K), q_out, q_in, push_ms, "OK", 0)
        )

        # Section 5.7: staleness = current iteration minus freshest iteration seen in pull
        staleness = max(0, (t - 1) - W.freshest_iteration())
        self.metrics.record_iteration(
            IterationRecord(self.worker_id, t, t_start, now, staleness)
        )