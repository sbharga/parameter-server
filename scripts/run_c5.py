"""C5 / X3: every consistency model, with and without stragglers, from one base config.

usage: uv run python scripts/run_c5.py configs/c5_base.yaml

Also runs a large-learning-rate set (eta*m = 1.92, near the edge of the sequential stability
range 0 < eta*m < 2 of Section 5.5) to test whether a large tau with a large eta destabilises
training.  Here it does not: sequential overshoots (|1 - eta*m| = 0.92 per round, because all 8
pushes of a round are computed on the same weights), while asynchronous pushes see weights that
earlier pushes already moved, which damps the overshoot.
Writes results/c5/<run>/ and a table in results/c5/summary.csv.
"""
import csv
import dataclasses
import json
import sys
from pathlib import Path

from parameter_server.harness.config import ConsistencyConfig, StragglerConfig, load_config
from parameter_server.harness.driver import run_experiment

MODES = [("sequential", 0), ("bounded", 1), ("bounded", 2), ("bounded", 4), ("bounded", 8), ("eventual", 0)]
STRAGGLERS = {"no_stragglers": StragglerConfig(0.0, 1.0), "stragglers": StragglerConfig(0.125, 5.0)}
LARGE_LR = 0.24
LARGE_LR_MODES = [("sequential", 0), ("bounded", 2), ("bounded", 8), ("eventual", 0)]
FIELDS = ("throughput_all_active_iters_per_s", "mean_staleness", "max_staleness",
          "max_lag", "final_dist_to_target")


def run(base, mode, tau, strag, s_name, lr=None):
    name = f"{mode}{tau if mode == 'bounded' else ''}_{s_name}"
    model = base.model if lr is None else dataclasses.replace(base.model, learning_rate=lr)
    cfg = dataclasses.replace(
        base,
        experiment=name,
        consistency=ConsistencyConfig(mode, tau),
        model=model,
        workers=dataclasses.replace(base.workers, stragglers=strag),
        output=dataclasses.replace(base.output, dir=f"results/c5/{name}"),
    )
    s = run_experiment(cfg)
    if mode == "bounded":
        assert s["max_lag"] <= tau, f"{name}: lag {s['max_lag']} exceeds tau {tau}"
    row = {"run": name, "mode": mode, "tau": tau, "stragglers": s_name, "lr": model.learning_rate,
           **{k: s[k] for k in FIELDS}}
    print(json.dumps(row))
    return row


def main() -> None:
    base = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/c5_base.yaml")
    rows = [run(base, m, t, strag, s_name) for s_name, strag in STRAGGLERS.items() for m, t in MODES]
    rows += [run(base, m, t, STRAGGLERS["no_stragglers"], "large_lr", lr=LARGE_LR)
             for m, t in LARGE_LR_MODES]

    out = Path("results/c5/summary.csv")
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
