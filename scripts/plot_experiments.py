"""Plots for X2 (scaling) and X3/C5 (consistency) from the result folders.

usage: uv run python scripts/plot_experiments.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Categorical slots in fixed order (validated default palette); text stays in neutral inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
MODES = ["sequential", "bounded1", "bounded2", "bounded4", "bounded8", "eventual"]
LABEL = {
    "sequential": "sequential",
    "eventual": "eventual",
    **{f"bounded{t}": f"bounded τ={t}" for t in (1, 2, 4, 8)},
}


def read(path: Path) -> list[dict]:
    """Read a CSV as a list of dictionaries."""

    with path.open() as f:
        return list(csv.DictReader(f))


def style(ax, title, xlabel, ylabel):
    """Apply the shared axis style."""

    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2)


def plot_x2() -> None:
    rows = read(Path("results/x2/summary.csv"))
    servers = [int(r["servers"]) for r in rows]
    fig, (ax_t, ax_l) = plt.subplots(1, 2, figsize=(10, 4))

    ax_t.plot(
        servers,
        [float(r["throughput_iters_per_s"]) for r in rows],
        "o-",
        color=SERIES[0],
        linewidth=2,
        markersize=8,
    )
    style(ax_t, "Throughput (all workers active)", "servers", "iterations / s")
    ax_t.set_ylim(bottom=0)

    for i, (op, key) in enumerate([("pull", "pull_p99_ms"), ("push", "push_p99_ms")]):
        ys = [float(r[key]) for r in rows]
        ax_l.plot(
            servers,
            ys,
            "o-",
            color=SERIES[i],
            linewidth=2,
            markersize=8,
            label=f"{op} p99",
        )
        ax_l.annotate(
            f"{op} p99",
            (servers[-1], ys[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK,
        )
    style(ax_l, "p99 latency (round trip)", "servers", "ms")
    ax_l.set_ylim(bottom=0)
    ax_l.legend(frameon=False)

    for ax in (ax_t, ax_l):
        ax.set_xticks(servers)
    fig.suptitle("X2: same workload on 1–8 servers", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig("results/x2/x2.png", dpi=150)


def convergence(run: str) -> tuple[list[int], list[float]]:
    rows = sorted(
        read(Path(f"results/c5/{run}/convergence.csv")),
        key=lambda r: int(r["iteration"]),
    )
    return [int(r["iteration"]) for r in rows], [
        float(r["dist_to_target"]) for r in rows
    ]


def plot_x3() -> None:
    summary = {r["run"]: r for r in read(Path("results/c5/summary.csv"))}
    workers = 8
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # 1-2. Convergence curves against the sequential oracle (Section 5.5).
    for ax, suffix, title in [
        (axes[0, 0], "no_stragglers", "Convergence, η·m = 0.08"),
        (axes[0, 1], "large_lr", "Convergence, η·m = 1.92 (large η)"),
    ]:
        for i, mode in enumerate(MODES):
            run = f"{mode}_{suffix}"
            if run not in summary:
                continue
            xs, ys = convergence(run)
            ax.plot(
                xs,
                ys,
                "o-",
                color=SERIES[i],
                linewidth=2,
                markersize=4,
                label=LABEL[mode],
            )
        lr = float(next(r["lr"] for k, r in summary.items() if k.endswith(suffix)))
        xs, ys = convergence(f"sequential_{suffix}")
        ax.plot(
            xs,
            [ys[0] * abs(1 - lr * workers) ** t for t in xs],
            "--",
            color=INK_2,
            linewidth=1.5,
            label="oracle |1-ηm|^t",
        )
        ax.set_yscale("log")
        style(ax, title, "iteration", "‖w − w*‖ (log)")
        ax.legend(frameon=False, fontsize=8)

    # 3-4. Throughput and staleness per model, with vs without stragglers (grouped bars).
    xs = range(len(MODES))
    width = 0.38
    for ax, field, title, ylabel in [
        (
            axes[1, 0],
            "throughput_all_active_iters_per_s",
            "Throughput",
            "iterations / s",
        ),
        (axes[1, 1], "mean_staleness", "Mean staleness", "iterations"),
    ]:
        for j, (suffix, name) in enumerate(
            [
                ("no_stragglers", "no stragglers"),
                ("stragglers", "1 straggler, 5× slower"),
            ]
        ):
            vals = [float(summary[f"{m}_{suffix}"][field]) for m in MODES]
            ax.bar(
                [x + (j - 0.5) * width for x in xs],
                vals,
                width - 0.02,
                color=SERIES[j],
                label=name,
            )
        ax.set_xticks(list(xs), [LABEL[m] for m in MODES], rotation=30, ha="right")
        style(ax, title, "", ylabel)
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle(
        "X3: consistency models (8 workers, 4 servers, dense whole-model access)",
        x=0.01,
        ha="left",
        color=INK,
    )
    fig.tight_layout()
    fig.savefig("results/c5/x3.png", dpi=150)


if __name__ == "__main__":
    if Path("results/x2/summary.csv").exists():
        plot_x2()
    if Path("results/c5/summary.csv").exists():
        plot_x3()
