"""Experiment configuration: YAML or JSON parsed into dataclasses."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ClusterConfig:
    """Number of servers and replication factor (replication is unused)."""

    servers: int = 1
    replication: int = 0


@dataclass(frozen=True)
class ConsistencyConfig:
    """Consistency mode and delay bound tau."""

    mode: str = "sequential"  # "sequential" | "eventual" | "bounded"
    tau: int = 0

    def __post_init__(self) -> None:
        """Check the mode and tau are consistent."""

        mode = str(self.mode).lower()
        if mode not in {"sequential", "eventual", "bounded"}:
            raise ValueError(f"unsupported consistency mode: {self.mode!r}")
        if isinstance(self.tau, bool) or not isinstance(self.tau, int) or self.tau < 0:
            raise ValueError(f"tau must be a non-negative integer, got {self.tau!r}")
        if mode == "bounded" and self.tau == 0:
            raise ValueError(
                "bounded consistency needs tau >= 1 (tau = 0 is sequential)"
            )
        object.__setattr__(self, "mode", mode)


@dataclass(frozen=True)
class TargetDistConfig:
    dist: str = "normal"
    mean: float = 0.0
    std: float = 1.0


@dataclass(frozen=True)
class ModelConfig:
    num_keys: int = 1_000_000
    value_width: int = 1
    init: str = "zeros"
    learning_rate: float = 0.01
    update_rule: str = "sgd"  # "sgd" | "add" (server-side update rule)
    target: TargetDistConfig = field(default_factory=TargetDistConfig)


@dataclass(frozen=True)
class ComputeDistConfig:
    dist: str = "lognormal"  # lognormal | constant
    median: float = 20.0
    sigma: float = 0.4


@dataclass(frozen=True)
class StragglerConfig:
    fraction: float = 0.0
    slowdown: float = 1.0


@dataclass(frozen=True)
class WorkersConfig:
    count: int = 1
    iterations: int = 100
    compute_ms: ComputeDistConfig = field(default_factory=ComputeDistConfig)
    stragglers: StragglerConfig = field(default_factory=StragglerConfig)


@dataclass(frozen=True)
class AccessConfig:
    mode: str = "sparse"  # "sparse" | "dense" - this and scatter both relate to \ipf skew for hot and cold nodes
    keys_per_iter: int = 5000  # used when mode == "sparse"
    zipf_s: float = 1.1
    scatter: bool = True  # Spread hot keys across servers
    range_size: int = 100_000  # used when mode == "dense"


@dataclass(frozen=True)
class GradientConfig:
    type: str = "target_diff"  # "target_diff" | "fixed"
    noise_std: float = 0.0


@dataclass(frozen=True)
class ScenarioTrigger:
    time_s: float | None = None
    iteration: int | None = None


@dataclass
class ScenarioEvent:
    at: ScenarioTrigger
    action: str  # kill_server, kill_worker, add_server, add_worker, remove_server, delay_link, drop_link, partition
    target: int | str | None = None
    count: int = 1
    a: int | str | None = None
    b: int | str | None = None
    ms: float = 0.0
    jitter_ms: float = 0.0
    p: float = 0.0
    groups: list | None = None
    duration_s: float = 0.0


@dataclass(frozen=True)
class OutputConfig:
    dir: str = "results/run1"
    observer_every: int = 10


@dataclass
class ExperimentConfig:
    experiment: str = "default"
    seed: int = 42
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    consistency: ConsistencyConfig = field(default_factory=ConsistencyConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    workers: WorkersConfig = field(default_factory=WorkersConfig)
    access: AccessConfig = field(default_factory=AccessConfig)
    gradient: GradientConfig = field(default_factory=GradientConfig)
    scenario: list[ScenarioEvent] = field(default_factory=list)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        m = dict(d.get("model", {}))
        m["target"] = TargetDistConfig(**m.get("target", {}))

        w = dict(d.get("workers", {}))
        w["compute_ms"] = ComputeDistConfig(**w.get("compute_ms", {}))
        w["stragglers"] = StragglerConfig(**w.get("stragglers", {}))

        events = [
            ScenarioEvent(
                at=ScenarioTrigger(**ev["at"]),
                **{k: v for k, v in ev.items() if k != "at"},
            )
            for ev in d.get("scenario", [])
        ]

        return cls(
            experiment=d.get("experiment", "default"),
            seed=d.get("seed", 42),
            cluster=ClusterConfig(**d.get("cluster", {})),
            consistency=ConsistencyConfig(**d.get("consistency", {})),
            model=ModelConfig(**m),
            workers=WorkersConfig(**w),
            access=AccessConfig(**d.get("access", {})),
            gradient=GradientConfig(**d.get("gradient", {})),
            scenario=events,
            output=OutputConfig(**d.get("output", {})),
        )


def load_config(path: str | Path) -> ExperimentConfig:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".json":
        data = json.loads(text)
    else:
        import yaml  # pip install pyyaml (or uv add pyyaml)

        data = yaml.safe_load(text)
    return ExperimentConfig.from_dict(data)
