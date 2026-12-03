"""X2: does it scale?  Same workload on 1, 2, 4 and 8 servers.

usage: uv run python scripts/run_x2.py configs/x2_scaling.yaml

Writes one result folder per server count (results/x2/s<N>) and a table in results/x2/summary.csv
with throughput and pull/push latency.  Both latencies are full round trips: pull until the
values come back, push until its Ack comes back.
"""

import csv
import dataclasses
import sys
from pathlib import Path

from parameter_server.harness.config import load_config
from parameter_server.harness.driver import run_experiment

SERVER_COUNTS = [1, 2, 4, 8]


def main() -> None:
    base = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/x2_scaling.yaml")
    rows = []
    for servers in SERVER_COUNTS:
        cfg = dataclasses.replace(
            base,
            experiment=f"x2_s{servers}",
            cluster=dataclasses.replace(base.cluster, servers=servers),
            output=dataclasses.replace(base.output, dir=f"results/x2/s{servers}"),
        )
        s = run_experiment(cfg)
        row = {
            "servers": servers,
            "throughput_iters_per_s": round(s["throughput_all_active_iters_per_s"], 2),
            "pull_p50_ms": round(s["pull_latency_ms"]["p50"], 2),
            "pull_p99_ms": round(s["pull_latency_ms"]["p99"], 2),
            "push_p50_ms": round(s["push_latency_ms"]["p50"], 2),
            "push_p99_ms": round(s["push_latency_ms"]["p99"], 2),
        }
        rows.append(row)
        print(row)

    out = Path("results/x2/summary.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
