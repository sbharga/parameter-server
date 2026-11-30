# Functions from Section 5.6 of the coursework specification
# kill_server, kill_worker, add_server, add_worker, remove_server, delay_link, drop_link, partition

# This reads the scenario list from the YAML config and fires faults or elasticity actions to either a wall-clock timestamp
# (at: { time_s: 20 }) or when the slowest active worker reaches a target iteration (at: { iteration: 1000 }).
# This is recording every event in events.csv

# ScenarioEngine is a thread that runs in the background and executes the scenario events at the right time, while the main thread runs the workers and servers.

import threading
import time

from parameter_server.harness.cluster import ClusterHandle
from parameter_server.harness.config import ScenarioEvent
from parameter_server.harness.metrics import MetricsCollector, EventRecord
from parameter_server.harness.worker import WorkerEmulator


class ScenarioEngine:
    """Fires timed or iteration-triggered events against the cluster (Section 5.6)."""

    def __init__(
        self,
        events: list[ScenarioEvent],
        cluster: ClusterHandle,
        workers: dict[int, WorkerEmulator],
        metrics: MetricsCollector,
    ):
        self.events = events
        self.cluster = cluster
        self.workers = workers
        self.metrics = metrics
        self.stopped = False
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.events:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def stop(self) -> None:
        self.stopped = True
        if self.thread:
            self.thread.join(timeout=1.0)

    def _slowest_iteration(self) -> int:
        active = [w.current_iteration for w in self.workers.values() if not w.killed]
        return min(active) if active else 0

    def _run(self) -> None:
        t0 = time.perf_counter()
        pending = list(self.events)

        while pending and not self.stopped:
            elapsed_s = time.perf_counter() - t0
            slowest_iter = self._slowest_iteration()

            for ev in list(pending):
                time_hit = ev.at.time_s is not None and elapsed_s >= ev.at.time_s
                iter_hit = ev.at.iteration is not None and slowest_iter >= ev.at.iteration

                if time_hit or iter_hit:
                    self._fire(ev)
                    pending.remove(ev)

            time.sleep(0.01)

    def _fire(self, ev: ScenarioEvent) -> None:
        action = ev.action.lower()
        outcome = "OK"
        try:
            if action == "kill_server":
                self.cluster.kill(int(ev.target))  # type: ignore[arg-type]
            elif action == "kill_worker":
                worker = self.workers[int(ev.target)]  # type: ignore[arg-type]
                worker.killed = True
                worker.leave()  # F4: a dead worker must not block the consistency bound forever
            elif action == "add_server":
                for _ in range(max(1, ev.count)):
                    self.cluster.add_server()
            elif action == "add_worker":
                for _ in range(max(1, ev.count)):
                    new_id = max(self.workers.keys(), default=0) + 1
                    existing = next(iter(self.workers.values()))
                    # Part E3 (not handled yet): the newcomer starts at iteration 1, so under a
                    # finite tau it holds the others back until it catches up.
                    w = WorkerEmulator(
                        worker_id=new_id,
                        client=self.cluster.connect(worker_id=new_id),
                        config=existing.config,
                        workload=existing.workload,
                        metrics=self.metrics,
                        progress=existing.progress,
                        pulled=existing.pulled,
                    )
                    self.workers[new_id] = w
                    threading.Thread(target=w.run, daemon=True).start()
            elif action == "remove_server":
                self.cluster.remove_server(int(ev.target))  # type: ignore[arg-type]
            elif action == "delay_link":
                self.cluster.link(ev.a, ev.b, delay_ms=ev.ms, jitter_ms=ev.jitter_ms)
            elif action == "drop_link":
                self.cluster.link(ev.a, ev.b, drop_p=ev.p)
            elif action == "partition" and ev.groups and len(ev.groups) >= 2:
                for a in ev.groups[0]:
                    for b in ev.groups[1]:
                        self.cluster.link(a, b, drop_p=1.0)

                def _heal() -> None:
                    for a in ev.groups[0]:  # type: ignore[index]
                        for b in ev.groups[1]:  # type: ignore[index]
                            self.cluster.link(a, b, drop_p=0.0)

                threading.Timer(ev.duration_s, _heal).start()
        except Exception as e:
            outcome = f"ERROR: {e}"


        self.metrics.record_event(
            EventRecord(
                ts_ns=time.time_ns(),
                action=action,
                args=str(ev.target or ""),
                outcome=outcome,
            )
        )