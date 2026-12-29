"""Phase 0 baseline scaffold verification tests."""

from homeai.core import (
    AuditLog,
    CandidateAction,
    ExplanationStore,
    HomeCommand,
    RiskLevel,
    load_all_configs,
    load_settings,
)


def test_configs_load_and_cover_grid():
    configs = load_all_configs()
    layout = configs["house_layout"]
    assert layout["grid"]["width"] == 12
    assert layout["grid"]["height"] == 10
    assert len(layout["rooms"]) == 7
    assert len(layout["exits"]) >= 2

    # Ensure every cell in the 12x10 grid belongs to a room, wall, or door.
    covered = set()
    for room in layout["rooms"].values():
        x0, x1 = room["x_range"]
        y0, y1 = room["y_range"]
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                assert (x, y) not in covered
                covered.add((x, y))
    for wx, wy in layout["walls"]:
        assert (wx, wy) not in covered
        covered.add((wx, wy))
    for door in layout["doors"].values():
        dx, dy = door["pos"]
        assert (dx, dy) not in covered
        covered.add((dx, dy))

    assert len(covered) == 120


def test_devices_tariff_and_routines():
    configs = load_all_configs()
    devices = configs["devices"]["devices"]
    device_ids = {d["id"] for d in devices}
    for req in ("front_door_lock", "gas_valve", "smoke_alarm", "ac_living", "patrol_robot"):
        assert req in device_ids

    tariff = configs["tariff"]
    hours = []
    for band in tariff["bands"].values():
        hours.extend(band["hours"])
    assert sorted(hours) == list(range(24))

    routines = configs["routines"]["routines"]
    for name in ("good_night", "leaving_home", "movie_night", "morning_routine", "prepare_for_guests"):
        assert name in routines


def test_core_types_explanation_and_audit():
    settings = load_settings()
    assert settings.seed == 42

    cmd = HomeCommand(intent="query_state", targets=["Living Room"], raw_text="status")
    assert cmd.intent == "query_state"

    store = ExplanationStore()
    trace = store.create_trace(trigger="test", summary="Checked lights")
    trace.add_step("Module V", "Forward Chaining", "Verified safe state")
    store.record(trace)
    assert store.latest() is trace
    assert store.find_by_keyword("lights") == [trace]

    log = AuditLog()
    log.append(
        trigger="user",
        module="Core",
        device_id="light_living",
        action="turn_on",
        status="executed",
        safety_verdict="approve",
        reason="Low risk",
        occupant_id="asha",
    )
    assert len(log.entries()) == 1
    redacted = log.forget_occupant_data("asha")
    assert redacted == 1
    assert log.entries()[0].occupant_id == "anonymized_user"
