# Section 5.3 Experiment Configuration - takes in a YAML file and parses it into a dataclass for easy access to the parameters.
# This is used by the harness to configure the experiment.


from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

@dataclass(frozen=True)
class ClusterConfig:
    servers: int = 1
    replication: int = 0

@dataclass(frozen=True)
class ConsistencyConfig:
    mode: str = "sequential" # "sequential" | "eventual" | "bounded"
    tau: int = 0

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
    target: TargetDistConfig = TargetDistConfig()

@dataclass(frozen=True)
class ComputeDistConfig:
    dist: str = "lognormal" # lognormal | constant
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
    compute_ms: ComputeDistConfig = ComputeDistConfig()
    stragglers: StragglerConfig = StragglerConfig()

@dataclass(frozen=True)
class AccessConfig:
    mode: str = "sparse" # "sparse" | "dense" - this and scatter both relate to \ipf skew for hot and cold nodes
    keys_per_iter: int = 5000 # used when mode == "sparse"
    zipf_s: float = 1.1
    scatter: bool = True # Spread hot keys across servers
    range_size: int = 100_000 # used when mode == "dense"

@dataclass(frozen=True)
class GradientConfig:
    type: str = "target_diff" # "target_diff" | "fixed"
    noise_std: float = 0.0

@dataclass(frozen=True)
class ScenarioTrigger:
    time_s: float | None = None
    iteration: int | None = None

@dataclass(frozen=True)
class ScenarioEvent:
    at: ScenarioTrigger
    action: str # kill_server, kill_worker, add_server, add_worker, remove_server, delay_link, drop_link, partition
    target: int | str | None = None

@dataclass(frozen=True)
class OutputConfig:
    dir: str = "results/run1"
    observer_every: int = 10

@dataclass(frozen=True)
class ExperimentConfig:
    experiment: str
    seed: int
    cluster: ClusterConfig
    consistency: ConsistencyConfig
    model: ModelConfig
    workers: WorkersConfig
    access: AccessConfig
    gradient: GradientConfig
    scenario: list[ScenarioEvent]
    output: OutputConfig