"""Per-range vector clocks (Part C3, Figure 4).

Disjoint ranges cover the whole key space [0, 2^64).  Range i is
[starts[i], starts[i+1]) (the last one ends at 2^64) and has clock clocks[i]:
{worker_id: latest iteration that worker pushed to the range}.  The table
starts as one range, so one clock covers the server's whole partition (a server
only receives keys it owns).  A push splits ranges only at its own boundaries,
so the number of clocks follows the number of distinct pushed ranges, not keys.
Not thread-safe: the WeightStore lock guards it.
"""

import bisect

from parameter_server.models.keys import KeyRange, KeySpec
from parameter_server.models.ownership import KEY_SPACE_END


class RangeClocks:
    def __init__(self) -> None:
        self._starts: list[int] = [0]
        self._clocks: list[dict[int, int]] = [{}]

    def __len__(self) -> int:
        """Number of clocks (ranges) currently kept."""
        return len(self._starts)

    def _split(self, key: int) -> int:
        """Make ``key`` a range boundary; return the index of the range starting there."""
        i = bisect.bisect_right(self._starts, key) - 1
        if self._starts[i] != key:
            i += 1
            self._starts.insert(i, key)
            self._clocks.insert(i, dict(self._clocks[i - 1]))
        return i

    def update(self, keys: KeySpec, worker_id: int, iteration: int) -> None:
        """Record that ``worker_id`` pushed ``iteration`` to ``keys`` (never moves a clock backwards)."""
        for start, end in _runs(keys):
            lo = self._split(start)
            hi = self._split(end) if end < KEY_SPACE_END else len(self._starts)
            for clock in self._clocks[lo:hi]:
                clock[worker_id] = max(clock.get(worker_id, 0), iteration)

    def get(self, keys: KeySpec) -> dict[int, int]:
        """Clock carried by a message about ``keys``: element-wise max over the ranges they touch."""
        merged: dict[int, int] = {}
        for start, end in _runs(keys):
            lo = bisect.bisect_right(self._starts, start) - 1
            hi = bisect.bisect_left(self._starts, end)
            for clock in self._clocks[lo:hi]:
                for worker_id, iteration in clock.items():
                    if iteration > merged.get(worker_id, -1):
                        merged[worker_id] = iteration
        return merged

    def satisfies(self, keys: KeySpec, required: dict[int, int]) -> bool:
        """Whether every range touched by keys dominates the required clock."""
        for start, end in _runs(keys):
            lo = bisect.bisect_right(self._starts, start) - 1
            hi = bisect.bisect_left(self._starts, end)
            for clock in self._clocks[lo:hi]:
                if any(clock.get(worker_id, 0) < iteration
                       for worker_id, iteration in required.items()):
                    return False
        return True


def _runs(keys: KeySpec) -> list[tuple[int, int]]:
    """``keys`` as half-open runs of contiguous keys; a key list becomes one run per gap-free block."""
    if isinstance(keys, KeyRange):
        return [(keys.start, keys.end)] if keys.start < keys.end else []
    runs: list[tuple[int, int]] = []
    for k in sorted(set(keys)):
        if runs and runs[-1][1] == k:
            runs[-1] = (runs[-1][0], k + 1)
        else:
            runs.append((k, k + 1))
    return runs
