"""Shared pytest fixtures for HomeMind test suite."""

import os
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib

matplotlib.use("Agg")
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from homeai.core.config import load_all_configs
from homeai.simulator.world import SmartHomeSimulator


@pytest.fixture
def configs():
    return load_all_configs()


@pytest.fixture
def sim(configs):
    s = SmartHomeSimulator(configs=configs, seed=42, enable_random_hazards=False, sensor_failure_prob=0.0)
    s.reset(seed=42)
    return s
