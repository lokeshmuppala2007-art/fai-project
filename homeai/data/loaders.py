"""Dataset loading helpers for generated smart-home CSVs and optional public occupancy data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from homeai.data.generate_dataset import DEFAULT_DATA_DIR, generate_synthetic_datasets


def ensure_sample_dataset(data_dir: Path | str | None = None, days: int = 14, seed: int = 42) -> Path:
    """Return path to generated dataset directory, generating CSVs if absent."""
    target = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    required = ["sensors_log.csv", "user_actions.csv", "energy_log.csv", "hazard_events.csv"]
    if not all((target / f).exists() for f in required):
        generate_synthetic_datasets(output_dir=target, days=days, seed=seed)
    return target


def load_sensors_log(data_dir: Path | str | None = None) -> pd.DataFrame:
    target = ensure_sample_dataset(data_dir)
    return pd.read_csv(target / "sensors_log.csv")


def load_user_actions(data_dir: Path | str | None = None) -> pd.DataFrame:
    target = ensure_sample_dataset(data_dir)
    return pd.read_csv(target / "user_actions.csv")


def load_energy_log(data_dir: Path | str | None = None) -> pd.DataFrame:
    target = ensure_sample_dataset(data_dir)
    return pd.read_csv(target / "energy_log.csv")


def load_hazard_events(data_dir: Path | str | None = None) -> pd.DataFrame:
    target = ensure_sample_dataset(data_dir)
    return pd.read_csv(target / "hazard_events.csv")


def load_uci_occupancy_or_fallback(csv_path: Path | str | None = None, seed: int = 42) -> pd.DataFrame:
    """Load a UCI Occupancy Detection CSV if provided, else map HomeMind sensors to matching schema.

    UCI Occupancy columns: Temperature, Humidity, Light, CO2, HumidityRatio, Occupancy.
    """
    if csv_path is not None and Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        cols = [c for c in ("Temperature", "Humidity", "Light", "CO2", "HumidityRatio", "Occupancy") if c in df.columns]
        if len(cols) >= 5:
            return df[cols].dropna()

    df = load_sensors_log()
    out = pd.DataFrame(
        {
            "Temperature": df["temp_c"],
            "Humidity": df["humidity_pct"],
            "Light": df["lux"],
            "CO2": df["co2_ppm"],
            "HumidityRatio": np.round(df["humidity_pct"] * 0.00018 + (df["temp_c"] - 20.0) * 0.00005, 6),
            "Occupancy": df["true_living_occ"],
        }
    )
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
