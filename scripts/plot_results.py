"""Plot one harness run: convergence, sliding-window throughput (events marked), staleness.

usage: python scripts/plot_results.py results/run1
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

WINDOW_S = 1.0


def read(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def main() -> None:
    d = Path(sys.argv[1])
    conv = read(d / "convergence.csv")
    iters = read(d / "iterations.csv")
    events = read(d / "events.csv")

    fig, (ax_c, ax_t, ax_s) = plt.subplots(3, 1, figsize=(8, 10))

    ax_c.plot(
        [int(r["iteration"]) for r in conv],
        [float(r["dist_to_target"]) for r in conv],
        "o-",
    )
    ax_c.set_yscale("log")
    ax_c.set_xlabel("iteration")
    ax_c.set_ylabel("||w - w*||")

    ends = sorted(int(r["t_end"]) for r in iters)
    t0 = ends[0]
    w_ns = int(WINDOW_S * 1e9)
    ts, theta, lo = [], [], 0
    for hi, e in enumerate(ends):
        while ends[lo] <= e - w_ns:
            lo += 1
        ts.append((e - t0) / 1e9)
        theta.append((hi - lo + 1) / WINDOW_S)
    ax_t.plot(ts, theta)
    for ev in events:
        ax_t.axvline((int(ev["ts_ns"]) - t0) / 1e9, color="red", linestyle=":")
    ax_t.set_xlabel("time (s)")
    ax_t.set_ylabel("iterations/s")

    by_iter: dict[int, list[int]] = {}
    for r in iters:
        by_iter.setdefault(int(r["iteration"]), []).append(int(r["staleness"]))
    xs = sorted(by_iter)
    ax_s.plot(xs, [sum(by_iter[i]) / len(by_iter[i]) for i in xs])
    ax_s.set_xlabel("iteration")
    ax_s.set_ylabel("mean staleness")

    fig.tight_layout()
    fig.savefig(d / "plots.png")


if __name__ == "__main__":
    main()
