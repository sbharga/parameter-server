import random

from parameter_server.models.gradient_batch import GradientBatch
from parameter_server.models.keys import KeyList, KeyRange
from parameter_server.models.task_id import TaskId
from parameter_server.storage.range_clocks import RangeClocks
from parameter_server.storage.weight_store import WeightStore


def test_figure_4_split():
    c = RangeClocks()
    c.update(KeyRange(0, 100), 1, 4)
    c.update(KeyRange(0, 100), 2, 4)
    c.update(KeyRange(20, 60), 1, 5)
    c.update(KeyRange(40, 80), 2, 5)

    assert c.get(KeyRange(0, 20)) == {1: 4, 2: 4}
    assert c.get(KeyRange(20, 40)) == {1: 5, 2: 4}
    assert c.get(KeyRange(40, 60)) == {1: 5, 2: 5}
    assert c.get(KeyRange(60, 80)) == {1: 4, 2: 5}
    assert c.get(KeyRange(80, 100)) == {1: 4, 2: 4}
    assert c.get(KeyRange(100, 200)) == {}
    # The figure's 5 ranges plus the untouched [100, 2^64).
    assert len(c) == 6


def test_key_list_becomes_contiguous_runs():
    c = RangeClocks()
    c.update(KeyList([5, 3, 4]), 1, 1)
    assert len(c) == 3
    assert c.get(KeyRange(3, 6)) == {1: 1}


def test_clock_count_range_heavy_vs_random_single_key():
    ranged = WeightStore(width=1)
    for t in range(1, 51):
        for w in range(4):
            ranged.push(
                GradientBatch(
                    TaskId(w, t), KeyRange(0, 1000), [0.0] * 1000, width=1, iteration=t
                )
            )
    assert ranged.clock_count() == 2

    scattered = WeightStore(width=1)
    # Odd keys are never adjacent and never 0, so each push adds exactly 2 boundaries.
    for t, key in enumerate(
        random.Random(0).sample(range(1, 100_000, 2), 500), start=1
    ):
        scattered.push(
            GradientBatch(TaskId(1, t), KeyList([key]), [0.0], width=1, iteration=t)
        )
    assert scattered.clock_count() == 1 + 2 * 500


def test_messages_carry_clock_of_touched_keys():
    store = WeightStore(width=1)
    store.push(
        GradientBatch(TaskId(1, 1), KeyRange(0, 10), [0.0] * 10, width=1, iteration=3)
    )
    ack = store.push(
        GradientBatch(TaskId(2, 1), KeyRange(10, 20), [0.0] * 10, width=1, iteration=7)
    )

    assert ack.clock == {2: 7}
    assert store.pull(KeyRange(0, 10)).clock == {1: 3}
    assert store.pull(KeyList([5, 15])).clock == {1: 3, 2: 7}
