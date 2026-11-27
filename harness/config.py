# Experiment config classes from section 5.3

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

# From coursework spec - experiments are described by a single file (e.g. JSON) plus a seed. 
# The same file and seed must repoduce the asme key sets, compute times and gradients

@dataclass(frozen=True)
class ConsistencyConfig:
    mode: str = "sequential"
    tau: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str):
            raise ValueError(f"mode must be a string, got {self.mode!r}")

        mode = self.mode.lower()
        if mode not in {"sequential", "eventual", "bounded"}:
            raise ValueError(f"unsupported consistency mode: {self.mode!r}")

        if (
            isinstance(self.tau, bool)
            or not isinstance(self.tau, int)
            or self.tau < 0
        ):
            raise ValueError(
                f"tau must be a non-negative integer, got {self.tau!r}"
            )

        if mode == "bounded" and self.tau == 0:
            raise ValueError("bounded consistency requires tau >= 1")

        object.__setattr__(self, "mode", mode)