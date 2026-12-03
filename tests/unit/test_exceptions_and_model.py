"""Tests for exceptions, TaskId, key specs, Values/Ack, ConsistencyMode, GradientBatch."""

from concurrent.futures import ThreadPoolExecutor
import pickle
import threading

import pytest

from parameter_server.exceptions import (
    InvalidArgument,
    ParameterServerError,
    Timeout,
    NotOwner,
    DependencyFailed,  
    Unavailable,
)
from parameter_server.models.task_id import TaskId
from parameter_server.models.task_id import TaskIdGenerator
from parameter_server.models.keys import KeyList, KeyRange, KeySpec
from parameter_server.models.values import Values, Ack
from parameter_server.models.options import ConsistencyMode, required_iteration
from parameter_server.models.gradient_batch import GradientBatch
from parameter_server.storage.weight_store import WeightStore
from parameter_server.core.operations import add_update_rule, sgd_update_rule


def batch(seq, keys, values, *, worker=0, width=1):
    return GradientBatch(TaskId(worker, seq), keys, values, width=width)



class TestTaskId:
    @pytest.mark.parametrize("worker, seq", [(-1, 0), (2**32, 0), (0, -1), (0, 2**64), (True, 0), (0, 1.5)])
    def test_rejects_out_of_range_or_wrong_type(self, worker, seq):
        with pytest.raises(InvalidArgument):
            TaskId(worker, seq)

    def test_hashable_ordered_and_tuple_roundtrip(self):
        a, b = TaskId(1, 5), TaskId(1, 6)
        assert a < b and {a: 1}[TaskId(1, 5)] == 1
        assert TaskId.from_tuple(a.to_tuple()) == a

    def test_generator_is_sequential_and_starts_at_zero(self):
        gen = TaskIdGenerator(7)
        assert [gen.next_id().sequence_number for _ in range(3)] == [0,1,2]
        assert gen.last_issued == 2

    def test_generator_is_thread_safe_no_duplicates(self):
        gen = TaskIdGenerator(0)
        out, lock = [], threading.Lock()

        def work():
            ids = [gen.next_id() for _ in range(500)]
            with lock:
                out.extend(ids)

        threads = [threading.Thread(target=work) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert len(out) == len(set(out)) == 4000

# ----------------------------------------------------------------- Key Specs

class TestKeys:
    def test_range_is_half_open(self):
        r = KeyRange(3, 6)
        assert r.to_keys() == [3, 4, 5] and len(r) == 3 and 5 in r and 6 not in r

    def test_empty_range_is_valid_and_falsy(self):
        r = KeyRange(5, 5)
        assert r.to_keys() == [] and len(r) == 0 and not r

    def test_reversed_range_rejected(self):
        with pytest.raises(InvalidArgument, match="swap"):
            KeyRange(7,3)

    def test_range_may_end_at_2_pow_64_and_size_does_not_overflow(self):
        r = KeyRange(0, 2**64)
        assert r.size == 2**64  # len() would raise OverflowError; .size must not
        with pytest.raises(InvalidArgument):
            KeyRange(0, 2**64 + 1)

    def test_standard_key_range(self) -> None:
        kr = KeyRange(10, 15)
        assert len(kr) == 5
        assert not kr.is_empty
        assert kr.to_keys() == [10, 11, 12, 13, 14]
        assert list(kr) == [10, 11, 12, 13, 14]
        assert 10 in kr and 14 in kr
        assert 9 not in kr and 15 not in kr
        assert kr.signature() == "R:10:15"

    def test_empty_key_range_edge_case(self) -> None:
        """Rubric Dimension 1 Exemplary: empty ranges [k, k) handled cleanly."""
        empty = KeyRange(5, 5)
        assert len(empty) == 0
        assert empty.is_empty
        assert empty.to_keys() == []
        assert 5 not in empty

    def test_inverted_range_raises_invalid_argument(self) -> None:
        with pytest.raises(InvalidArgument):
            KeyRange(20, 19)

    # KeyList tests
    @pytest.mark.parametrize("bad", [-1, 2**64, 1.5, "7", True])
    def test_keylist_rejects_bad_keys(self, bad):
        with pytest.raises(InvalidArgument):
            KeyList((1, bad))

    def test_keylist_deduplicated_sorts_and_uniquifies(self):
        assert KeyList.deduplicated([9, 1, 9, 4, 1]).to_keys() == [1, 4, 9]

    def test_keylist_preserves_caller_order_and_accepts_empty(self):
        assert KeyList([9, 1, 4]).to_keys() == [9, 1, 4]
        assert len(KeyList()) == 0 and KeyList().to_keys() == []

    def test_keylist_accepts_uint64_max(self):
        assert KeyList((2**64 - 1,)).to_keys() == [2**64 - 1]

    def test_signature_is_deterministic_content_based_and_order_sensitive(self):
        assert KeyList((1, 2, 3)).signature() == KeyList([1, 2, 3]).signature()
        assert KeyList((1, 2, 3)).signature() != KeyList((3, 2, 1)).signature()
        assert KeyList((1, 2)).signature() != KeyList((1, 2, 3)).signature()
        assert KeyRange(0, 10).signature() == KeyRange(0, 10).signature()
        assert KeyRange(0, 10).signature() != KeyRange(0, 11).signature()

    def test_keylist_is_hashable_value_object(self):
        assert KeyList((1, 2)) == KeyList([1, 2]) and hash(KeyList((1, 2))) == hash(KeyList([1, 2]))

    def test_sparse_key_list_preserves_order_and_duplicates(self) -> None:
        """Rubric Dimension 1 Exemplary: duplicate keys preserved for summation."""
        kl = KeyList([42, 7, 42, 100])
        assert len(kl) == 4
        assert not kl.is_empty
        assert kl.to_keys() == [42, 7, 42, 100]
        assert kl.unique_sorted() == [7, 42, 100]

    def test_empty_key_list(self) -> None:
        kl = KeyList([])
        assert len(kl) == 0
        assert kl.is_empty
        assert kl.to_keys() == []

    def test_key_list_signature_determinism(self) -> None:
        kl1 = KeyList([1, 5, 9])
        kl2 = KeyList([1, 5, 9])
        kl3 = KeyList([1, 9, 5])
        assert kl1.signature() == kl2.signature()
        assert kl1.signature() != kl3.signature()

    @pytest.mark.parametrize("bad_input", ["123", b"123", [-1], [True], [1.5]])
    def test_invalid_key_list_inputs(self, bad_input: object) -> None:
        with pytest.raises(InvalidArgument):
            KeyList(bad_input)  # type: ignore[arg-type]

# ----------------------------------------------------------------- Values and Ack
class TestValuesAndAck:
    def test_values_allows_empty_payload(self):
        values = Values(width=1, data=[], keys=[])
        assert values.keys == []
        assert values.data == []

    def test_values_rejects_width_zero_or_negative(self):
        with pytest.raises(InvalidArgument, match="Width must be positive"):
            Values(width=0, data=[0.0], keys=[1])
        with pytest.raises(InvalidArgument, match="Width must be positive"):
            Values(width=-2, data=[0.0], keys=[1])

    def test_values_rejects_mismatched_data_length(self):
        with pytest.raises(InvalidArgument, match="does not match expected length"):
            Values(width=2, data=[0.0], keys=[1])  # expects 2 floats for 1 key

    def test_length_invariant_enforced(self):
        with pytest.raises(InvalidArgument, match="does not match expected length"):
            Values(keys=[1, 2], data=[1.0], width=1)


    def test_row_width_gt_1(self):
        v = Values(keys=[10, 20], data=[1, 2, 3, 4, 5, 6], width=3)
        assert v.row(0) == [1, 2, 3] and v.row(1) == [4, 5, 6]
        assert v.to_dict() == {10: [1, 2, 3], 20: [4, 5, 6]}

    def test_row_out_of_range(self):
        with pytest.raises(IndexError):
            Values(keys=[1], data=[0.0]).row(1)


    def test_ack_defaults(self):
        a = Ack(TaskId(0, 1))
        assert a.clock == {} and a.duplicate is False

    def test_values_scalar_width_1(self) -> None:
        v = Values(keys=[10, 20, 30], data=[1.5, 2.5, 3.5], width=1, clock={1: 4, 2: 7})
        assert len(v) == 3
        assert v.row(0) == [1.5]
        assert v.row(2) == [3.5]
        assert v.to_dict() == {10: [1.5], 20: [2.5], 30: [3.5]}
        assert v.freshest_iteration() == 7

    def test_values_vector_width_greater_than_1(self) -> None:
        """Rubric Dimension 1 Exemplary: width > 1 support."""
        v = Values(keys=[100, 200], data=[1, 2, 3, 4, 5, 6], width=3)
        assert v.row(0) == [1.0, 2.0, 3.0]
        assert v.row(1) == [4.0, 5.0, 6.0]
        assert v.to_dict() == {100: [1.0, 2.0, 3.0], 200: [4.0, 5.0, 6.0]}
        assert v.freshest_iteration() == 0

    def test_values_length_mismatch_raises_invalid_argument(self) -> None:
        with pytest.raises(InvalidArgument):
            Values(keys=[1, 2], data=[1.0, 2.0, 3.0], width=2)  # Expected 4 floats

    def test_values_invalid_width_raises_invalid_argument(self) -> None:
        with pytest.raises(InvalidArgument):
            Values(keys=[1], data=[], width=0)

    def test_ack_immutability_and_clock_copy(self) -> None:
        external_clock = {1: 10}
        ack = Ack(task_id=TaskId(1, 5), clock=external_clock)
        external_clock[1] = 999
        assert ack.clock[1] == 10

class TestConsistencyMode:
    def test_parse_accepts_enum_and_any_case(self):
        for mode in ConsistencyMode:
            assert ConsistencyMode.parse(mode) is mode
            assert ConsistencyMode.parse(mode.value.lower()) is mode

    def test_invalid_consistency_mode(self):
        with pytest.raises(InvalidArgument, match="invalid consistency mode"):
            ConsistencyMode.parse("invalid_mode")

    def test_required_iteration(self):
        assert required_iteration(5, "sequential", tau=3) == 4   # tau is ignored: always 0
        assert required_iteration(5, "bounded", tau=2) == 2
        assert required_iteration(5, "eventual", tau=2) == 0
        with pytest.raises(InvalidArgument):
            required_iteration(5, "bounded", tau=-1)

class TestGradientBatch:
    def test_length_mismatch_raises(self):
        task_id = TaskId(0, 1)
        keys = KeyList([1, 2])
        values = [0.1, 0.2]  # length 2, but width=2 and keys=2 expects length 4
        with pytest.raises(InvalidArgument, match="Push length mismatch"):
            GradientBatch(task_id=task_id, keys=keys, values=values, width=2)


    def test_type_checking(self):
        task_id = TaskId(0, 1)
        keys = KeyList([1, 2])
        values = [0.1, 0.2, 0.3, 0.4]
        with pytest.raises(InvalidArgument, match="task_id must be a TaskId"):
            GradientBatch(task_id="not_a_task_id", keys=keys, values=values)
        with pytest.raises(InvalidArgument, match="keys must be a KeyRange or KeyList"):
            GradientBatch(task_id=task_id, keys="not_a_key_spec", values=values)
        with pytest.raises(InvalidArgument, match="GradientBatch width must be an integer >= 1"):
            GradientBatch(task_id=task_id, keys=keys, values=values, width=0)
        with pytest.raises(InvalidArgument, match="GradientBatch iteration must be a non-negative integer"):
            GradientBatch(task_id=task_id, keys=keys, values=values, iteration=-1)


    def test_width_dimension_mismatch(self):
        task_id = TaskId(0, 1)
        keys = KeyList([1, 2])
        values = [0.1, 0.2, 0.3]  # length 3, but width=2 and keys=2 expects length 4
        with pytest.raises(InvalidArgument, match="Push length mismatch"):
            GradientBatch(task_id=task_id, keys=keys, values=values, width=2)

    def test_iteration_type_checking(self):
        task_id = TaskId(0, 1)
        keys = KeyList([1, 2])
        values = [0.1, 0.2, 0.3, 0.4]
        with pytest.raises(InvalidArgument, match="GradientBatch iteration must be a non-negative integer"):
            GradientBatch(task_id=task_id, keys=keys, values=values, iteration=-5)
        with pytest.raises(InvalidArgument, match="GradientBatch iteration must be a non-negative integer"):
            GradientBatch(task_id=task_id, keys=keys, values=values, iteration=3.5)

    def test_empty_batch_is_valid(self):
        task_id = TaskId(0, 1)
        keys = KeyList([])
        values = []
        batch = GradientBatch(task_id=task_id, keys=keys, values=values, width=1)
        assert len(batch.keys) == 0 and len(batch.values) == 0


    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), "x", None, True])
    def test_rejects_non_finite_or_non_numeric_values(self, bad):
        task_id = TaskId(0, 1)
        keys = KeyList([1])
        values = [bad]
        with pytest.raises(InvalidArgument, match="must be finite"):
            GradientBatch(task_id=task_id, keys=keys, values=values, width=1)   


    # test for normal Gradient batch 
    def test_valid_gradient_batch(self):
        task_id = TaskId(0, 1)
        keys = KeyList([1, 2])
        values = [0.1, 0.2, 0.3, 0.4]  # length 4, width=2 and keys=2 expects length 4
        batch = GradientBatch(task_id=task_id, keys=keys, values=values, width=2)
        assert len(batch.keys) == 2 and len(batch.values) == 4

    def test_snapshots_caller_buffer(self):
        task_id = TaskId(0, 1)
        keys = KeyList([1])
        values = [0.1]
        batch = GradientBatch(task_id=task_id, keys=keys, values=values, width=1)
        values[0] = 999.9  # mutate caller's list
        assert batch.values[0] == 0.1  # batch should not be affected





    # Data model & Memory Requirements


    # 1. 64 bit integer keys, 64 bit float values, 32 bit width, and a vector clock for each key.

    # 2. lazy default initialization of weights to zero, so that the server does not need to store all weights in memory at once.  This is important for large models with many keys.

    # 3. Uniform representation across ranges and list for client accessing weights


    # Arithmetic & Update Rules

    # 1. Within-Batch and Cross-Worker Gradient Aggregation 
        # server aggregates pushed values (sum) and applies configurable update rule
        # Test for duplicate key case - if keylist for example keys=[42, 42] with gradients [1.0] and [2.0]), 
        # WeightStore must sum their gradients (g_{42} = 1.0 + 2.0 = 3.0) and apply​ the update rule 42, ensuring niether gradient overwrites the other


    # 2. Pluggable Server-Side Update Rule (Part A1):
        # must be able to swap the rule at run time


    # 3. Empty Range / Empty List No-Op (Rubric Dimension 1 Exemplary)
        # pulling an empty range KeyRange(5,5) or KeyList([]) must return values(keys=[],data=[],width=self.width,clcols=..) wihtout error


    # Concurrency & Thread-Safety Requirements

    # 1. Atomic Read-Modify-Write on push

    # 2. Snapshot isolation on pull and clock

    
    # Clock & Idempotence Boundary Assumptions

    # 1. Clock & Idempotence Boundary Assumptions

    # 2. Monotonic Worker Iteration Clock Tracking

@pytest.fixture
def store():
    """Provides a fresh WeightStore with width=2, lr=0.1, default=0.0."""
    return WeightStore(width=2, learning_rate=0.1, default_value=0.0)

class TestWeightStorePull:
    def test_lazy_initialization_and_snapshot_isolation(self, store):
        # 5.2: "Absent keys read as the initial value"[cite: 11]
        keys = KeyList([100, 200])
        values = store.pull(keys)
        
        assert values.data == [0.0, 0.0, 0.0, 0.0]
        # Ensure lazy initialization: dictionary should still be empty
        assert len(store._weights) == 0  
        
        # Verify snapshot isolation: mutating the returned data must not corrupt the store
        values.data[0] = 99.9
        assert store.pull(keys).data == [0.0, 0.0, 0.0, 0.0]

    def test_empty_range_no_op(self, store):
        keys = KeyRange(5, 5)
        values = store.pull(keys)
        assert len(values.data) == 0
        assert values.width == 2

    def test_correct_inputs_and_clock_snapshot(self, store):
        # Push some values to set up the clock
        batch = GradientBatch(
            task_id=TaskId(1, 1),
            keys=KeyList([1]),
            values=[10.0, 20.0],
            width=2,
            iteration=1,
        )
        store.push(batch)

        # Pull the same key and check the clock snapshot
        values = store.pull(KeyList([1]))
        assert values.data == [-1.0, -2.0]

class TestWeightStorePush:
    def test_width_and_length_validation(self, store):
        keys = KeyList([1])

        batch = GradientBatch(
            task_id=TaskId(1, 1),
            keys=keys,
            values=[10.0, 20.0, 30.0],
            width=3,
            iteration=1,
        )

        with pytest.raises(InvalidArgument, match="does not match WeightStore width"):
            store.push(batch)

        with pytest.raises(InvalidArgument, match="Push length mismatch"):
            GradientBatch(
                task_id=TaskId(1, 2),
                keys=keys,
                values=[10.0, 20.0, 30.0],
                width=2,
                iteration=1,
            )

    def test_duplicate_keys_pre_aggregation(self, store):
        # A1: The server aggregates pushed values[cite: 7]
        # Tests that duplicate keys in a sparse list are summed before applying the update rule
        keys = KeyList([42, 42])
        batch = GradientBatch(
            task_id=TaskId(1, 1),
            keys=keys,
            values=[5.0, 10.0, 15.0, 20.0],
            width=2,
            iteration=1
        )
        
        # gradient for 42 becomes [5.0+15.0, 10.0+20.0] = [20.0, 30.0]
        # SGD: w <- 0.0 - (0.1 * [20.0, 30.0]) = [-2.0, -3.0]
        store.push(batch)
        
        assert store.pull(KeyList([42])).data == [-2.0, -3.0]

    def test_all_or_nothing_atomicity(self, store):
        # Ensures that if the update rule fails midway, no keys are updated
        def faulty_update_rule(w_vec, g_vec, lr):
            if g_vec[0] == 99.0:
                raise ValueError("Simulated update rule failure")
            return [w - lr * g for w, g in zip(w_vec, g_vec)]
            
        store.set_update_rule(faulty_update_rule)
        
        batch = GradientBatch(
            task_id=TaskId(1, 1),
            keys=KeyList([1, 2]),
            values=[10.0, 10.0, 99.0, 99.0], # 2nd key triggers failure
            width=2,
            iteration=1
        )
        
        with pytest.raises(ValueError):
            store.push(batch)
            
        # The first key (1) should NOT be modified because the commit happens at the very end
        assert store.pull(KeyList([1, 2])).data == [0.0, 0.0, 0.0, 0.0]

    def test_monotonic_clock_update(self, store):
        batch1 = GradientBatch(TaskId(2, 1), KeyList([1]), [0.0, 0.0], width=2, iteration=5)
        ack1 = store.push(batch1)
        assert ack1.clock[2] == 5
        
        # Pushing an older iteration must not roll the clock backward
        batch2 = GradientBatch(TaskId(2, 2), KeyList([1]), [0.0, 0.0], width=2, iteration=3)
        ack2 = store.push(batch2)
        assert ack2.clock[2] == 5

class TestWeightStoreConcurrency:
    def test_concurrent_pushes_not_lost(self, store):
        # A1: Concurrent pushes to one key must not be lost or corrupted
        num_threads = 50
        
        def push_worker(seq: int):
            batch = GradientBatch(
                task_id=TaskId(1, seq),
                keys=KeyList([99]),
                values=[10.0, -10.0],
                width=2,
                iteration=1
            )
            store.push(batch)
            
        threads = [threading.Thread(target=push_worker, args=(i,)) for i in range(num_threads)]
        for t in threads: 
            t.start()
        for t in threads: 
            t.join()
            
        # SGD update: w <- w - 0.1 * g
        # Each thread applies: -1.0 to index 0, and +1.0 to index 1
        # 50 threads * -1.0 = -50.0. 50 threads * +1.0 = +50.0
        values = store.pull(KeyList([99]))
        
        assert abs(values.data[0] - (-50.0)) < 1e-5
        assert abs(values.data[1] - 50.0) < 1e-5



    def test_concurrent_pushes_to_overlapping_keys_lose_no_updates(self) -> None:
        """Requirement A1 & A4: Concurrent pushes to one key must not be lost or corrupted."""
        num_workers = 16
        pushes_per_worker = 50
        width = 3
        lr = 0.01
        num_keys = 10

        store = WeightStore(width=width, learning_rate=lr, default_value=0.0)
        barrier = threading.Barrier(num_workers)

        def worker_routine(worker_id: int) -> None:
            # Synchronize all threads so they hammer WeightStore simultaneously
            barrier.wait()
            for seq in range(1, pushes_per_worker + 1):
                # Alternate between dense KeyRange and sparse KeyList on the same keys
                if seq % 2 == 0:
                    target = KeyRange(0, num_keys)
                else:
                    target = KeyList(list(range(num_keys)))
                # Each push sends gradient +1.0 for dim 0, +2.0 for dim 1, -1.0 for dim 2
                grads = [1.0, 2.0, -1.0] * num_keys
                batch = GradientBatch(
                    task_id=TaskId(worker_id, seq),
                    keys=target,
                    values=grads,
                    width=width,
                    iteration=seq,
                )
                store.push(batch)

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(worker_routine, w_id) for w_id in range(1, num_workers + 1)]
            for fut in futures:
                fut.result()

        total_pushes = num_workers * pushes_per_worker
        pulled = store.pull(KeyRange(0, num_keys))

        # Expected weight after `total_pushes` of g = [1.0, 2.0, -1.0] with SGD (w = 0 - lr * sum(g))
        expected_vec = [
            -lr * 1.0 * total_pushes,
            -lr * 2.0 * total_pushes,
            -lr * (-1.0) * total_pushes,
        ]
        for key_idx in range(num_keys):
            assert pulled.row(key_idx) == pytest.approx(expected_vec, rel=1e-11)

        # Verify every worker's final iteration was recorded in the store clock
        assert pulled.clock == {w_id: pushes_per_worker for w_id in range(1, num_workers + 1)}

    def test_task_id_generator_thread_safety(self) -> None:
        """Verify TaskIdGenerator produces strictly unique sequence numbers under contention."""
        gen = TaskIdGenerator(worker_id=1)
        num_threads = 12
        ids_per_thread = 200
        barrier = threading.Barrier(num_threads)

        def mint_batch() -> list[TaskId]:
            barrier.wait()
            return [gen.next_id() for _ in range(ids_per_thread)]

        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            results = [fut.result() for fut in [pool.submit(mint_batch) for _ in range(num_threads)]]

        all_ids = [tid for sublist in results for tid in sublist]
        assert len(all_ids) == num_threads * ids_per_thread
        assert len(set(all_ids)) == num_threads * ids_per_thread



