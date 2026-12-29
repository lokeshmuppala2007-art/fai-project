"""Data generation and loading utilities."""

from homeai.data.generate_dataset import DEFAULT_DATA_DIR, generate_synthetic_datasets
from homeai.data.loaders import (
    ensure_sample_dataset,
    load_energy_log,
    load_hazard_events,
    load_sensors_log,
    load_uci_occupancy_or_fallback,
    load_user_actions,
)

__all__ = [
    "DEFAULT_DATA_DIR",
    "ensure_sample_dataset",
    "generate_synthetic_datasets",
    "load_energy_log",
    "load_hazard_events",
    "load_sensors_log",
    "load_uci_occupancy_or_fallback",
    "load_user_actions",
]
