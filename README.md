# Parameter Server

A parameter server written in Python (with gRPC between processes) for the INFR11022 Distributed
Systems coursework. The design follows Li et al., "Scaling Distributed Machine Learning with the
Parameter Server" (OSDI 2014).

We implemented Parts A-C:

- A: single-node server with an async push/pull API and task dependencies
- B: a test harness that emulates distributed SGD workers
- C: range partitioning over several server processes, a server manager, per-range vector clocks,
  and sequential / bounded-delay / eventual consistency

Parts D-F (communication optimisations, elasticity, fault tolerance) were not attempted.

## Setup

You need Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run python -m pytest
uv run python examples/quickstart.py
```

Without uv: create a venv, activate it, run `pip install -e . pytest matplotlib`, then run the same
commands without `uv run`.

To start a single server by hand:

```
uv run python -m parameter_server.grpc.server --address 127.0.0.1:50051 --width 1 --learning-rate 0.01 --node-id 0 --update-rule sgd
```

## Quick start

`examples/quickstart.py` starts a 2-server cluster and trains towards a hidden target vector. The
training loop is:

```python
cluster = ClusterHandle(servers=2, replication=0, num_keys=NUM_KEYS, width=1, lr=LR)
client = cluster.connect(worker_id=1)
for t in range(1, 21):
    hp = client.pull((0, NUM_KEYS), iteration=t)  # dense range [0, NUM_KEYS)
    w = hp.wait().data  # wait() blocks
    grad = [wi - si for wi, si in zip(w, w_star)]  # "compute"
    client.push(hp, grad, deps=[hp], iteration=t).wait()  # same keys as the pull
cluster.shutdown()
```

Run the example from the repository root with:

```bash
uv run python examples/quickstart.py
```
The worker doesn't need to know which server owns which key - the client splits requests across
servers and merges the results.

For a single node (Part A, no gRPC) you can use the server object directly:

```python
from parameter_server import ParameterServerClient, ServerCore

client = ParameterServerClient(ServerCore(width=1, learning_rate=0.1))
client.push([3, 7], [1.0, 2.0]).wait()
print(client.pull([3, 7]).wait().data)  # [-0.1, -0.2]
```

## API

`ParameterServerClient` (from `cluster.connect(worker_id)`, or wrapping a `ServerCore`):

- `pull(target, deps=(), iteration=0, consistency="eventual", tau=0)` - read current weights.
  Keys that were never written read as 0.0. Returns a `TaskHandle`.
- `push(target, values, deps=(), iteration=0, task_id=None)` - add gradients to the target keys;
  the server applies the update rule (SGD by default). Pushes are idempotent per TaskId, so to
  retry pass the original `task_id`. Returns a `TaskHandle`.
- `wait(handle, timeout_ms=None)` - same as `handle.wait(timeout_ms)`.
- `flush()` - wait for all pushes this client has made.
- `leave()` - stop counting this worker in the consistency bound.
- `register_update_rule(fn)` - set the rule `fn(w, g, lr) -> new_w`. This works for an in-process
  `ServerCore`; on a cluster the rule is picked by name at server start (`sgd` or `add`).

Targets can be a range `(begin, end)` (half-open), a key list `[k1, k2, ...]`, a single int key, or
an earlier `TaskHandle` (reuses its keys). Keys are uint64 and each key holds `width` float64
values, so a push has `len(keys) * width` values.

`deps` is a list of earlier handles; the task only runs once they have all completed. If one of
them failed, the task fails with `DependencyFailed` and never runs.

Consistency is chosen with `consistency` ("sequential", "bounded" or "eventual") plus `tau` and
`iteration=t`. Iteration t can only start once every worker has finished iterations up to
t - tau - 1. Sequential is tau = 0, bounded is a finite tau >= 1, eventual never waits.

`TaskHandle.wait(timeout_ms=None)` returns `Values` for a pull or an `Ack` for a push. On timeout it
raises `Timeout` but the task keeps running and you can call `wait()` again. `done()` checks
without blocking.

Errors all subclass `ParameterServerError` and stay distinct over gRPC:

- `InvalidArgument` - bad key, length mismatch, NaN/Inf, unknown dependency, or a reused TaskId
- `NotOwner` / `StaleMap` - wrong server or old ownership map; the client refreshes and retries
  automatically (up to three attempts)
- `DependencyFailed` - a dependency failed so this task didn't run
- `Unavailable` - server down or shutting down
- `Timeout` - `wait(timeout_ms)` ran out

## Running the experiments

All experiments use seed 42. The configs are in `configs/`. Results are written to `results/`,
which already holds our results, so re-running an experiment overwrites them.

Any single config can be run with:

```
uv run python -m parameter_server.harness.driver --config <config file>
```

Each run writes `ops.csv`, `iterations.csv`, `convergence.csv`, `events.csv` and `summary.json`.

### X1: is aggregation correct?

```
uv run python -m parameter_server.harness.driver --config configs/x1_aggregation_correctness.yaml
uv run python scripts/plot_results.py results/x1
```

4 servers, 4 workers, sequential, all 10,000 keys pushed every iteration, 50 iterations,
eta = 0.05. The distance to the target should shrink by exactly `|1 - 0.05 * 4| = 0.8` each
iteration. The same check runs automatically in `tests/integration/test_x1_oracle.py`.

### X2: does it scale?

```
uv run python scripts/run_x2.py configs/x2_scaling.yaml
```

The same workload on 1, 2, 4 and 8 servers: 8 workers, 100 iterations each, 2,000 sparse keys per
iteration out of 100,000, eventual consistency, about 5 ms compute time. Throughput and p50/p99
latency go to `results/x2/summary.csv`. Throughput varies noticeably between runs, so expect different numbers

### X3 / C5: consistency models

```
uv run python scripts/run_c5.py configs/c5_base.yaml
```

4 servers, 8 workers, 100 iterations, dense access to 2,000 keys. It runs:

- sequential, bounded (tau = 1, 2, 4, 8) and eventual, without stragglers
- the same six with one of the 8 workers 5x slower
- a large learning rate (eta * m = 1.92) for sequential, bounded 2, bounded 8 and eventual

The table goes to `results/c5/summary.csv`.

### X2 and X3 plots

Run both experiments above first, then:

```
uv run python scripts/plot_experiments.py
```

This writes `results/x2/x2.png` and `results/c5/x3.png`.

### X3: instability

```
uv run python -m parameter_server.harness.driver --config configs/x3_instability_sequential.yaml
uv run python -m parameter_server.harness.driver --config configs/x3_instability_eventual.yaml
uv run python scripts/plot_results.py results/x3_instability/sequential
uv run python scripts/plot_results.py results/x3_instability/eventual
```

Here eta * m = 2.08, just past the stability limit of 2, so sequential mode should diverge. In our run eventual mode still converged.

### C3: number of vector clocks

```
uv run python scripts/clock_counts.py
```

Prints how many clocks one store keeps for aligned dense ranges, dense ranges at random offsets
and sparse keys (8 workers, 200 iterations, 10,000 keys). No servers are started.

### X4 to X7

Not run, as they need Parts D-F. Exactly-once pushes without failures are tested with fixed
gradients in `tests/integration/test_exactly_once.py`.

## Code layout

- `core/`, `storage/`, `tasks/` - the single-node server: weights, aggregation, update rule,
  dependency scheduler, per-range vector clocks
- `models/` - keys, values, task ids, ownership map, vector clocks, consistency clock, exceptions

- `client/` - worker API, request splitting/merging and map caching, consistency clock
- `grpc/` - proto file, server process, client proxy
- `manager/` - assigns key ranges and versions the ownership map
- `harness/` - driver, worker emulator, workload generator, oracle, scenarios, metrics

## Design notes

- Partitioning (C1): we used range partitioning with a manager-held table rather than consistent
  hashing. A dense range no larger than one partition touches at most two servers, and the
  `scatter` option spreads hot sparse keys anyway. 
- Stale maps (C2): each request carries the client's map version. Servers reject old versions or
  keys they don't own, and the client re-reads the map and retries. A retried push keeps its TaskId
  so it isn't applied twice.
- Vector clocks (C3): each server starts with one clock for its whole range, and a push only splits
  clocks at its own range boundaries. Aligned dense ranges keep the count small (10 clocks), while
  random single keys end up with roughly one clock per key touched.
- Consistency (C4): before pulling iteration t, the client waits on a per-worker progress clock
  until every worker has finished iteration t - tau - 1. The pull also lists the worker's own push
  of that iteration as a dependency. We did not use the per-range clocks for this, because a worker
  that never touches some keys never shows up in those ranges' clocks. Each entry in the clock records 
the latest iteration for which that worker's pushes have all been acknowledged.
- Exactly-once: each server keeps a table of applied TaskIds. Checking, applying and recording
  happen under one lock, so a duplicate push gets the original Ack back and is only applied once.

## Key assumptions

Environment

- Everything runs on one machine over localhost. There is no encryption or authentication.
- Servers do not crash and messages are not lost.
- The set of servers is fixed during a run.
- Workers are threads in the driver process. The manager and the progress clock live there too,
  so separate worker processes would need these behind an RPC.

Data

- Keys are uint64. The model's keys are `0` to `num_keys - 1`, split evenly between servers. Any
  higher key belongs to the last server.
- Weights are float64, start at zero and are kept in memory only.
- Value width, learning rate and update rule are the same on every server and set at start-up.
  Over gRPC the rule is chosen by name (`sgd` or `add`).
- Gradients containing NaN or infinity are rejected. One request can cover at most 10 million
  keys.

Guarantees

- A push is atomic on each server, but not across servers. A pull that spans servers is not a
  single snapshot.
- Each server remembers the last 100,000 push ids. An older push that is retried could be applied
  again.
- Retries are only applied once while range boundaries stay the same.
- Every worker has a unique id (0 is the observer) and numbers its iterations from 1.
- For the X1 formula, all workers must compute from the same weights. The harness enforces this
  in sequential mode with an extra barrier; `tau = 0` in the client alone does not.

Measurements

- The seed fixes the keys, target, compute times and gradients. Throughput, latency and the
  results of relaxed consistency still depend on timing and will vary between runs.
- `bytes_out` and `bytes_in` are estimated from message contents, not measured on the network.
- Staleness is `t - 1` minus the latest iteration of any other worker seen in the pull's clock.
  `lag` is how far behind the slowest worker was, and is the value the bound limits.

Limitations:

- The progress clock and the manager run inside the driver process. This is fine since workers are
  threads, but separate worker processes would need them behind an RPC.
- Sequential mode in the harness is lock-step, which is what makes the X1 oracle exact.
- Update rules on a cluster are chosen by name (`sgd` or `add`) since a Python function can't be
  sent over gRPC.
- Because E and F weren't done, `kill_server` and `remove_server` lose that server's weights,
  `add_server` gives the new server no range, and `drop_link` / `partition` aren't implemented.
  `delay_link` and `kill_worker` do work.
