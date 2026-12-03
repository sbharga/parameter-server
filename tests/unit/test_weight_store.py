import pytest
import threading
from parameter_server.storage.weight_store import WeightStore
from parameter_server.models.keys import KeyList, KeyRange
from parameter_server.models.gradient_batch import GradientBatch
from parameter_server.models.task_id import TaskId
from parameter_server.exceptions import InvalidArgument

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

class TestWeightStorePush:
    def test_width_and_length_validation(self, store):
        # 5.2: push error INVALID_ARGUMENT (length mismatch)[cite: 11]
        keys = KeyList([1])
        
        # Test width mismatch: a valid width-3 batch pushed to a width-2 store
        batch = GradientBatch(
            task_id=TaskId(1, 1), keys=keys, values=[10.0, 20.0, 30.0], width=3, iteration=1
        )
        with pytest.raises(InvalidArgument, match="does not match WeightStore width"):
            store.push(batch)
            
        # Test length mismatch
        with pytest.raises(InvalidArgument, match="Push length mismatch"):
            # store width is 2, keys is 1, expected length is 2. Passing 3 floats.
            GradientBatch(
                task_id=TaskId(1, 2), keys=keys, values=[10.0, 20.0, 30.0], width=2, iteration=1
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
        # A1: Concurrent pushes to one key must not be lost or corrupted[cite: 7]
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