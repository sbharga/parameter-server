# Experiment config classes from section 5.3

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

# From coursework spec - experiments are described by a single file (e.g. JSON) plus a seed. 
# The same file and seed must repoduce the asme key sets, compute times and gradients

