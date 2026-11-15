
from dataclasses import dataclass, field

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
    worker: int
    iteration: int
    t_start: int
    t_end: int
    staleness: int


@dataclass(frozen=True)
class ConvergenceRecord:
    ts_ns: int
    iteration: int
    dist_to_target: float


@dataclass(frozen=True)
class EventRecord:
    ts_ns: int
    action: str
    args: str
    outcome: str

# Calculate the p-th percentile of a list of values.
def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = int(round((len(s) - 1) * (p / 100.0)))
    return s[idx]


class MetricsCollector:
    """Section 5.7: Collects records and writes CSVs + summary.json."""

    