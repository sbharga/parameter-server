"""Per-range vector clocks (C3).

One clock per contiguous key range instead of one per key. Ranges split at the
boundaries of each push and are never merged.
"""


import bisect

from parameter_server.models.keys import KeyRange, KeySpec
from parameter_server.models.ownership import KEY_SPACE_END


class RangeClocks:
    """Sorted range starts, each with a clock {worker_id: latest iteration pushed}.

    Not thread-safe on its own; WeightStore calls it under its lock.
    """

    def __init__(self) -> None:
        """Begin with one range covering the whole key space and an empty clock."""
        self._starts: list[int] = [0] # start of each range (last one is KEY_SPACE_END)
        self._clocks: list[dict[int, int]] = [{}] # clock for each range

    def __len__(self) -> int:
        """Number of clocks (ranges) currently kept."""
        return len(self._starts)

    def _split(self, key: int) -> int:
        """Make key a range boundary (the new range copies its parent's clock); return its index."""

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
        """Whether every range touched by keys is at least required.

        Not used by C4, which waits on the client-side ProgressClock.
        """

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
