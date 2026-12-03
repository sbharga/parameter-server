"""Measurement records and output files (spec 5.7); the source of the X1-X3 numbers."""


import csv
from bisect import bisect_right
from dataclasses import dataclass, field, fields
import json
from pathlib import Path
import threading

from parameter_server.models.keys import KeyRange, KeySpec

@dataclass(frozen=True)
class OpRecord:
    ts_ns: int
    worker: int
    iteration: int
    op: str  # "push" | "pull"
    n_keys: int
    bytes_out: int
    bytes_in: int
    latency_ms: float
    status: str  # "OK" | "DUPLICATE" | "TIMEOUT" | "ERROR"
    retries: int


@dataclass(frozen=True)
class IterationRecord:
    """One worker iteration (iterations.csv)."""

    worker: int
    iteration: int
    t_start: int
    t_end: int
    staleness: int  # 5.7: current iteration minus iteration of the freshest data in the pull
    lag: int        # iterations behind the slowest worker when the pull was sent (<= tau)


@dataclass(frozen=True)
class ConvergenceRecord:
    """Distance to the target at one iteration (convergence.csv)."""

    ts_ns: int
    iteration: int
    dist_to_target: float


@dataclass(frozen=True)
class EventRecord:
    """An event in the experiment (events.csv)."""

    ts_ns: int
    action: str
    args: str
    outcome: str

# Calculate the p-th percentile of a list of values.
def _pct(vals: list[float], p: float) -> float:
    """p-th percentile (nearest rank); 0 for an empty list."""

    if not vals:
        return 0.0
    s = sorted(vals)
    idx = int(round((len(s) - 1) * (p / 100.0)))
    return s[idx]


# Wire-size model for ops.csv (Part D optimisations are measured against this baseline).
HEADER_BYTES = 16  # task id + op tag per message
KEY_BYTES = 8      # uint64 per explicit key
RANGE_BYTES = 16   # [start, end) of a dense range
VALUE_BYTES = 8    # float64


def estimate_wire_bytes(op: str, keys: KeySpec, width: int) -> tuple[int, int]:
    """(bytes_out, bytes_in) for one pull or push.  Keys are sent with every request."""
    n = len(keys)
    key_bytes = RANGE_BYTES if isinstance(keys, KeyRange) else KEY_BYTES * n
    values = VALUE_BYTES * n * width
    if op == "pull":
        return HEADER_BYTES + key_bytes, HEADER_BYTES + values
    return HEADER_BYTES + key_bytes + values, HEADER_BYTES


def _write_csv(path: Path, rows: list, cls) -> None:
    """Write dataclass records as CSV, with a header row."""

    names = [f.name for f in fields(cls)]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(names)
        for r in rows:
            w.writerow([getattr(r, n) for n in names])


class MetricsCollector:
    """Aggregate the records.

    throughput_all_active counts only the period before the first worker finishes, so a
    straggler's tail does not hide the effect of the consistency model (X3).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.ops: list[OpRecord] = []
        self.iterations: list[IterationRecord] = []
        self.convergence: list[ConvergenceRecord] = []
        self.events: list[EventRecord] = []

    def record_op(self, r: OpRecord) -> None:
        with self._lock:
            self.ops.append(r)

    def record_iteration(self, r: IterationRecord) -> None:
        with self._lock:
            self.iterations.append(r)

    def record_convergence(self, r: ConvergenceRecord) -> None:
        with self._lock:
            self.convergence.append(r)

    def record_event(self, r: EventRecord) -> None:
        with self._lock:
            self.events.append(r)

    def t_rec_s(self, window_s: float = 1.0, frac: float = 0.9) -> float | None:
        """Recovery time after the first kill_* event.

        Baseline = iterations completed in the window_s before the kill. T_rec = delay from the
        kill to the start of the first window_s window that completes >= frac * baseline.
        None if there was no kill, no baseline, or throughput never recovered.
        """
        kills = [e.ts_ns for e in self.events if e.action.startswith("kill")]
        if not kills:
            return None
        t_kill = min(kills)
        ends = sorted(r.t_end for r in self.iterations)
        w = int(window_s * 1e9)

        def count(lo: int, hi: int) -> int:  # iterations ending in (lo, hi]
            return bisect_right(ends, hi) - bisect_right(ends, lo)

        baseline = count(t_kill - w, t_kill)
        if baseline == 0:
            return None
        step = max(w // 10, 1)
        s = t_kill
        while ends and s + w <= ends[-1]:
            if count(s, s + w) >= frac * baseline:
                return (s - t_kill) / 1e9
            s += step
        return None

    def summary(self, run_duration_s: float) -> dict:
        def lat(op: str) -> dict:
            v = [r.latency_ms for r in self.ops if r.op == op]
            return {"p50": _pct(v, 50), "p99": _pct(v, 99)}

        stale = [r.staleness for r in self.iterations]
        lag = [r.lag for r in self.iterations]
        last = max(self.convergence, key=lambda r: r.ts_ns, default=None)

        # Throughput while every worker is still running: once the first worker finishes only
        # the stragglers are left, and the whole-run average hides the consistency effect (C5).
        ends: dict[int, int] = {}
        for r in self.iterations:
            ends[r.worker] = max(ends.get(r.worker, 0), r.t_end)
        t0 = min((r.t_start for r in self.iterations), default=0)
        t1 = min(ends.values(), default=0)
        n_active = sum(1 for r in self.iterations if r.t_end <= t1)

        return {
            "duration_s": run_duration_s,
            "iterations": len(self.iterations),
            "throughput_iters_per_s": len(self.iterations) / run_duration_s if run_duration_s > 0 else 0.0,
            "throughput_all_active_iters_per_s": n_active / ((t1 - t0) / 1e9) if t1 > t0 else 0.0,
            "max_staleness": max(stale, default=0),
            "bytes_out": sum(r.bytes_out for r in self.ops),
            "bytes_in": sum(r.bytes_in for r in self.ops),
            "pull_latency_ms": lat("pull"),
            "push_latency_ms": lat("push"),
            "mean_staleness": sum(stale) / len(stale) if stale else 0.0,
            "max_lag": max(lag, default=0),
            "mean_lag": sum(lag) / len(lag) if lag else 0.0,
            "final_dist_to_target": last.dist_to_target if last else None,
            "t_rec_s": self.t_rec_s(),
        }

    def write_all(self, out_dir: str | Path, run_duration_s: float) -> dict:
        """Write ops/iterations/convergence/events CSVs and summary.json; return the summary."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with self._lock:
            _write_csv(out / "ops.csv", self.ops, OpRecord)
            _write_csv(out / "iterations.csv", self.iterations, IterationRecord)
            _write_csv(out / "convergence.csv", self.convergence, ConvergenceRecord)
            _write_csv(out / "events.csv", self.events, EventRecord)
            summary = self.summary(run_duration_s)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary