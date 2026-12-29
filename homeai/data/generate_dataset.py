"""Synthetic dataset generator for HomeMind ML and Bayesian parameter learning."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from homeai.core.types import CandidateAction
from homeai.simulator.world import SmartHomeSimulator

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "generated"


def generate_synthetic_datasets(
    output_dir: Path | str | None = None,
    days: int = 14,
    seed: int = 42,
) -> dict[str, Path]:
    """Run SmartHomeSimulator for N days and export labelled/unlabelled CSV logs.

    Deterministic given `seed`. Generates:
      - sensors_log.csv
      - user_actions.csv
      - energy_log.csv
      - hazard_events.csv
    """
    out = Path(output_dir) if output_dir else DEFAULT_DATA_DIR
    out.mkdir(parents=True, exist_ok=True)

    sim = SmartHomeSimulator(seed=seed, enable_random_hazards=True, sensor_failure_prob=0.02)
    percept = sim.reset(seed=seed)
    rng = np.random.default_rng(seed + 100)

    ticks_per_day = 24 * 12  # 5-min ticks
    total_ticks = days * ticks_per_day

    sensor_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    energy_rows: list[dict[str, Any]] = []
    hazard_rows: list[dict[str, Any]] = []

    for tick in range(total_ticks):
        gt = sim.get_ground_truth()
        hour = percept.hour
        day_idx = tick // ticks_per_day
        is_weekend = int(percept.is_weekend)
        any_home = int(gt["any_home"])
        living_s = percept.room_sensors["Living Room"]
        kitchen_s = percept.room_sensors["Kitchen"]

        # Ground-truth hidden user preference rules (with small random variation)
        living_occ = int(gt["room_occupied"].get("Living Room", False))
        living_temp = living_s["temp_c"]
        living_lux = living_s["lux"]
        living_motion = int(living_s["motion"])

        # True activities in Living Room & overall
        activities = [occ["activity"] for occ in gt["occupants"].values() if occ["at_home"]]
        sleeping = int(len(activities) > 0 and all(a == "sleeping" for a in activities))
        cooking = int("cooking" in activities)
        watching_tv = int("watching_tv" in activities)

        desired_light = int(
            (living_occ and not sleeping and (living_lux < 160 or hour >= 18 or hour <= 6))
        )
        if rng.random() < 0.03:
            desired_light = 1 - desired_light

        desired_ac = int(any_home and (living_temp > 25.0 or (living_temp > 24.0 and 12 <= hour <= 21)))
        if rng.random() < 0.03:
            desired_ac = 1 - desired_ac

        blinds_closed = int((hour >= 20 or hour <= 5) or watching_tv)

        # Simulate simple baseline actions in world so temperatures/energy evolve realistically
        actions_to_take: list[CandidateAction] = []
        actions_to_take.append(
            CandidateAction("light_living", "turn_on" if desired_light else "turn_off")
        )
        actions_to_take.append(
            CandidateAction("ac_living", "set_temp" if desired_ac else "turn_off", {"setpoint_c": 23.5})
        )
        actions_to_take.append(
            CandidateAction("blinds_living", "close" if blinds_closed else "open")
        )
        if not any_home and tick % 12 == 0 and sim.events.active.fire_rooms:
            sim.clear_event("fire")
        if not any_home and tick % 12 == 0 and sim.events.active.gas_leak_rooms:
            sim.clear_event("gas_leak")

        # Estimate power & wasteful flag
        ac_on = int(percept.device_states["ac_living"]["state"] == "on")
        light_on = int(percept.device_states["light_living"]["state"] == "on")
        total_w = sum(float(d["power_watts"]) for d in percept.device_states.values())
        wasteful = int((ac_on and not any_home) or (light_on and not living_occ and not any_home) or (total_w > 1800 and percept.tariff_band == "peak" and not cooking))

        # WiFi phone count
        wifi_count = sum(
            1 for occ in gt["occupants"].values() if occ["at_home"] and rng.random() < 0.94
        )
        # Wearable vitals (Meera)
        meera_w = percept.wearable.get("meera", {"heart_rate_bpm": 72, "fall_detected": False})

        # Activity label for supervised classification / Naive Bayes
        if not any_home:
            main_activity = "away"
        elif sleeping:
            main_activity = "sleeping"
        elif cooking:
            main_activity = "cooking"
        elif watching_tv:
            main_activity = "watching_tv"
        else:
            main_activity = "relaxing"

        sensor_rows.append(
            {
                "tick": tick,
                "day": day_idx,
                "hour": hour,
                "is_weekend": is_weekend,
                "outdoor_temp_c": percept.outdoor_temp_c,
                "temp_c": living_temp,
                "humidity_pct": living_s["humidity_pct"],
                "lux": living_lux,
                "co2_ppm": living_s["co2_ppm"],
                "motion": living_motion,
                "kitchen_motion": int(kitchen_s["motion"]),
                "door_open": int(living_s["window_contact"] == "open"),
                "power_watts": round(total_w, 1),
                "wifi_phones": wifi_count,
                "wearable_hr": meera_w.get("heart_rate_bpm", 72),
                "fall_flag": int(meera_w.get("fall_detected", False)),
                "tariff_band": percept.tariff_band,
                "tariff_rate": percept.tariff_rate,
                "true_occupied": any_home,
                "true_living_occ": living_occ,
                "true_activity": main_activity,
                "desired_light": desired_light,
                "desired_ac": desired_ac,
                "blinds_closed": blinds_closed,
                "wasteful_state": wasteful,
            }
        )

        # User scene choice sampled hourly (for k-NN scene recommender)
        if tick % 12 == 0:
            if hour >= 22 or hour <= 1:
                scene = "good_night"
            elif 6 <= hour <= 8:
                scene = "morning_routine"
            elif not any_home and 9 <= hour <= 17:
                scene = "leaving_home"
            elif 20 <= hour <= 21 and living_occ:
                scene = "movie_night"
            else:
                scene = "eco_comfort"
            action_rows.append(
                {
                    "tick": tick,
                    "hour": hour,
                    "is_weekend": is_weekend,
                    "outdoor_temp_c": percept.outdoor_temp_c,
                    "indoor_temp_c": living_temp,
                    "lux": living_lux,
                    "motion": living_motion,
                    "occupied": any_home,
                    "tariff_band": percept.tariff_band,
                    "desired_light": desired_light,
                    "desired_ac": desired_ac,
                    "scene_chosen": scene,
                }
            )

        # Advance simulator one tick
        next_percept, _, _, info = sim.step(actions_to_take)

        energy_rows.append(
            {
                "tick": tick,
                "day": day_idx,
                "hour": hour,
                "is_weekend": is_weekend,
                "outdoor_temp_c": percept.outdoor_temp_c,
                "indoor_temp_c": living_temp,
                "occupied": any_home,
                "ac_on": ac_on,
                "power_watts": info["power_watts"],
                "kwh_step": info["kwh_step"],
                "tariff_rate": percept.tariff_rate,
                "cost_rs": info["cost_step_rs"],
            }
        )

        ev = gt["events"]
        true_fire = int(len(ev["fire_rooms"]) > 0)
        true_gas = int(len(ev["gas_leak_rooms"]) > 0)
        true_intruder = int(ev["intruder"])
        smoke_val = kitchen_s["smoke_level"]
        gas_val = kitchen_s["gas_level"]
        temp_spike = int(kitchen_s["temp_c"] > 33.0)
        alarm = int(smoke_val > 0.45 or gas_val > 0.45 or true_intruder)

        hazard_rows.append(
            {
                "tick": tick,
                "hour": hour,
                "cooking": cooking,
                "true_fire": true_fire,
                "true_gas_leak": true_gas,
                "true_intruder": true_intruder,
                "smoke_high": int(smoke_val > 0.35),
                "gas_high": int(gas_val > 0.35),
                "temp_spike": temp_spike,
                "smoke_level": smoke_val,
                "gas_level": gas_val,
                "alarm_triggered": alarm,
            }
        )

        percept = next_percept

    paths = {
        "sensors_log": out / "sensors_log.csv",
        "user_actions": out / "user_actions.csv",
        "energy_log": out / "energy_log.csv",
        "hazard_events": out / "hazard_events.csv",
    }
    pd.DataFrame(sensor_rows).to_csv(paths["sensors_log"], index=False)
    pd.DataFrame(action_rows).to_csv(paths["user_actions"], index=False)
    pd.DataFrame(energy_rows).to_csv(paths["energy_log"], index=False)
    pd.DataFrame(hazard_rows).to_csv(paths["hazard_events"], index=False)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HomeMind synthetic smart-home datasets.")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = generate_synthetic_datasets(output_dir=args.output_dir, days=args.days, seed=args.seed)
    for name, path in paths.items():
        print(f"Wrote {name}: {path}")


if __name__ == "__main__":
    main()
