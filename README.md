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

## Quick start

`examples/quickstart.py` starts a 2-server cluster and trains towards a hidden target vector. The
training loop is:

```python
cluster = ClusterHandle(servers=2, replication=0, num_keys=NUM_KEYS, width=1, lr=LR)
client = cluster.connect(worker_id=1)
for t in range(1, 21):
    hp = client.pull((0, NUM_KEYS), iteration=t)            # dense range [0, NUM_KEYS)
    w = hp.wait().data                                      # wait() blocks
    grad = [wi - si for wi, si in zip(w, w_star)]           # "compute"
    client.push(hp, grad, deps=[hp], iteration=t).wait()    # same keys as the pull
cluster.shutdown()
```

The worker doesn't need to know which server owns which key - the client splits requests across
servers and merges the results.

For a single node (Part A, no gRPC) you can use the server object directly:

```python
from parameter_server import ParameterServerClient, ServerCore

client = ParameterServerClient(ServerCore(width=1, learning_rate=0.1))
client.push([3, 7], [1.0, 2.0]).wait()
print(client.pull([3, 7]).wait().data)   # [-0.1, -0.2]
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
  automatically
- `DependencyFailed` - a dependency failed so this task didn't run
- `Unavailable` - server down or shutting down
- `Timeout` - `wait(timeout_ms)` ran out

## Running experiments

Each experiment is a YAML config in `configs/` with a seed, so the same file gives the same key
sets, compute times and gradients. To run one:

```
uv run python -m parameter_server.harness.driver --config configs/x1_aggregation_correctness.yaml
```

The driver starts the server processes and the manager, runs one thread per worker plus an
observer, fires any scenario events, and writes `ops.csv`, `iterations.csv`, `convergence.csv`,
`events.csv` and `summary.json` to the `output.dir` in the config.

Experiments we ran:

- X1 (aggregation correctness): the command above, results in `results/x1/`. Also checked by
  `tests/integration/test_x1_oracle.py`.
- X2 (scaling, 1-8 servers): `uv run python scripts/run_x2.py configs/x2_scaling.yaml`, results in
  `results/x2/`.
- X3 / C5 (consistency models, with and without stragglers):
  `uv run python scripts/run_c5.py configs/c5_base.yaml`, results in `results/c5/`.
- X3 instability (eta*m > 2): run the driver with `configs/x3_instability_sequential.yaml` and
  `configs/x3_instability_eventual.yaml`, results in `results/x3_instability/`.
- C3 clock counts: `uv run python scripts/clock_counts.py` (prints a table).
- Plots: `uv run python scripts/plot_experiments.py` for X2/X3, or
  `uv run python scripts/plot_results.py results/x1` for a single run.

Exactly-once pushes under concurrency are tested in `tests/integration/test_exactly_once.py`.

To start a single server by hand:

```
uv run python -m parameter_server.grpc.server --address 127.0.0.1:50051 --width 1 --learning-rate 0.01 --node-id 0 --update-rule sgd
```

## Code layout

- `core/`, `storage/`, `tasks/` - the single-node server: weights, aggregation, update rule,
  dependency scheduler, per-range vector clocks
- `client/` - worker API, request splitting/merging and map caching, consistency clock
- `grpc/` - proto file, server process, client proxy
- `manager/` - assigns key ranges and versions the ownership map
- `harness/` - driver, worker emulator, workload generator, oracle, scenarios, metrics

## Design notes

- Partitioning (C1): we used range partitioning with a manager-held table rather than consistent
  hashing. Dense range requests only touch one or two servers, and the `scatter` option spreads hot
  sparse keys anyway. The downside is that adding/removing servers moves more keys, but that only
  matters for Part E.
- Stale maps (C2): each request carries the client's map version. Servers reject old versions or
  keys they don't own, and the client re-reads the map and retries. A retried push keeps its TaskId
  so it isn't applied twice.
- Vector clocks (C3): each server starts with one clock for its whole range, and a push only splits
  clocks at its own range boundaries. Aligned dense ranges keep the count small (10 clocks), while
  random single keys end up with roughly one clock per key touched.
- Consistency (C4): the bound is implemented as a task dependency - the pull of iteration t depends
  on the worker's push of t - tau - 1 - and a per-worker progress clock tells us when all other
  workers have got there too. We used a per-worker clock because a worker that never touches some
  keys never shows up in those ranges' clocks.
- Exactly-once: each server keeps a table of applied TaskIds. Checking, applying and recording
  happen under one lock, so a duplicate push gets the original Ack back and is only applied once.

## Status and limitations

| Part | Status |
|---|---|
| A | Complete |
| B | Complete for A-C (scenario actions needing E/F not supported) |
| C | Complete |
| D, E, F | Not attempted |

Known limitations:

- The progress clock and the manager run inside the driver process. This is fine since workers are
  threads, but separate worker processes would need them behind an RPC.
- Sequential mode in the harness is lock-step, which is what makes the X1 oracle exact.
- Update rules on a cluster are chosen by name (`sgd` or `add`) since a Python function can't be
  sent over gRPC.
- Because E and F weren't done, `kill_server` and `remove_server` lose that server's weights,
  `add_server` gives the new server no range, and `drop_link` / `partition` aren't implemented.
  `delay_link` and `kill_worker` do work.
