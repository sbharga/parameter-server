"""C5 / X3: every consistency model, with and without stragglers, from one base config.

usage: uv run python scripts/run_c5.py configs/c5_base.yaml
"""
import dataclasses
import json
import sys

from parameter_server.harness.config import ConsistencyConfig, StragglerConfig, load_config
from parameter_server.harness.driver import run_experiment

MODES = [("sequential", 0), ("bounded", 1), ("bounded", 2), ("bounded", 4), ("bounded", 8), ("eventual", 0)]
STRAGGLERS = {"no_stragglers": StragglerConfig(0.0, 1.0), "stragglers": StragglerConfig(0.125, 5.0)}


def main() -> None:
    base = load_config(sys.argv[1])
    for s_name, strag in STRAGGLERS.items():
        for mode, tau in MODES:
            name = f"{mode}{tau if mode == 'bounded' else ''}_{s_name}"
            cfg = dataclasses.replace(
                base,
                experiment=name,
                consistency=ConsistencyConfig(mode, tau),
                workers=dataclasses.replace(base.workers, stragglers=strag),
                output=dataclasses.replace(base.output, dir=f"results/c5/{name}"),
            )
            s = run_experiment(cfg)
            print(name, json.dumps({k: s[k] for k in
                  ("throughput_iters_per_s", "throughput_all_active_iters_per_s",
                   "mean_staleness", "max_staleness", "final_dist_to_target")}))


if __name__ == "__main__":
    main()