"""Comparison of vector clocks, used by the progress clock."""

from collections.abc import Mapping


def dominates(actual: Mapping[int, int], required: Mapping[int, int]) -> bool:
    """Return whether actual is at least required in every worker component."""

    return all(
        actual.get(worker_id, 0) >= iteration
        for worker_id, iteration in required.items()
    )
