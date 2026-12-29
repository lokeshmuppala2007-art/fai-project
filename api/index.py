"""Vercel-compatible FastAPI ASGI entrypoint for HomeMind AI Assistant."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, is_dataclass
from enum import Enum
import os
from pathlib import Path
import sys
from typing import Any
from urllib.parse import parse_qsl, urlencode

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from homeai.core.demo_runner import DEMO_STEPS, run_demo_step  # noqa: E402
from homeai.core.orchestrator import HomeMindOrchestrator  # noqa: E402
from homeai.core.types import CandidateAction, HomeCommand  # noqa: E402
from homeai.m02_uninformed.bfs import breadth_first_search  # noqa: E402
from homeai.m02_uninformed.dfs import depth_first_search  # noqa: E402
from homeai.m02_uninformed.problem import EvacuationProblem, GridNavigationProblem  # noqa: E402
from homeai.m02_uninformed.ucs import uniform_cost_search  # noqa: E402
from homeai.m03_informed.astar import astar_search  # noqa: E402
from homeai.m03_informed.heuristics import make_grid_heuristic  # noqa: E402
from homeai.m04_games_csp.appliance_csp import solve_optimal_appliance_schedule  # noqa: E402

PUBLIC_DIR = PROJECT_ROOT / "public"
MAX_WARM_SESSIONS = 16


def to_jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses, Enums, NumPy values, and Pydantic models into JSON-safe types."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, BaseModel):
        return to_jsonable(obj.model_dump())
    if is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    return str(obj)


class SessionRequest(BaseModel):
    session_id: str = "default"
    seed: int = 42
    ops: list[dict[str, Any]] = Field(default_factory=list)


class TickRequest(SessionRequest):
    ticks: int = Field(default=1, ge=1, le=48)


class EventRequest(SessionRequest):
    action: str = "trigger"  # "trigger" | "clear_all"
    event_type: str = "gas_leak"
    room: str = "Kitchen"


class ChatRequest(SessionRequest):
    text: str
    user_confirmed: bool = False


class DeviceActionRequest(SessionRequest):
    device_id: str
    action: str
    params: dict[str, Any] = Field(default_factory=dict)
    user_confirmed: bool = False


class SearchRequest(SessionRequest):
    mode: str = "navigation"  # "navigation" | "evacuation"
    target_room: str = "Kitchen"


class ScenarioDRequest(SessionRequest):
    pre_authorized: bool = False
    user_confirmed: bool = False


ROOM_CENTERS: dict[str, tuple[int, int]] = {
    "Living Room": (2, 2),
    "Kitchen": (9, 2),
    "Hallway": (4, 5),
    "Bedroom 1": (1, 7),
    "Bathroom": (4, 7),
    "Bedroom 2": (7, 7),
    "Balcony/Garden": (10, 6),
}


class _SessionCache:
    """Warm-instance LRU cache with deterministic cold-start replay across serverless calls."""

    def __init__(self, max_entries: int = MAX_WARM_SESSIONS) -> None:
        self._cache: OrderedDict[str, tuple[int, list[dict[str, Any]], HomeMindOrchestrator]] = OrderedDict()
        self._max_entries = max_entries

    def _apply_op(self, orch: HomeMindOrchestrator, op: dict[str, Any], *, is_replay: bool = False) -> Any:
        kind = op.get("op")
        sim = orch.core.simulator

        if kind == "tick":
            n = max(1, min(48, int(op.get("n", 1))))
            last_out = None
            for _ in range(n):
                last_out = orch.core.step_tick()
            return last_out

        if kind == "trigger_event":
            ev = str(op.get("event_type", "gas_leak"))
            room = str(op.get("room", "Kitchen"))
            msg = sim.trigger_event(ev, room)
            orch.core.current_percept = sim.refresh_percept(messages=[msg])
            return {"message": msg}

        if kind == "clear_events":
            msg = sim.clear_event(None)
            orch.core.current_percept = sim.refresh_percept(messages=[msg])
            return {"message": msg}

        if kind == "chat":
            text = str(op.get("text", ""))
            confirmed = bool(op.get("user_confirmed", False))
            if is_replay and isinstance(op.get("command"), dict):
                cmd = HomeCommand.model_validate(op["command"])
                res = orch.execute_command(cmd, user_confirmed=confirmed)
                res["command"] = cmd.model_dump()
                res["parse_meta"] = op.get("parse_meta", {"source": "replay"})
                res["explanation"] = orch.explainer.explain(res["trace"])
                return res
            return orch.handle_user_request(text, user_confirmed=confirmed)

        if kind == "device":
            dev_id = str(op.get("device_id", ""))
            action = str(op.get("action", ""))
            params = op.get("params") or {}
            confirmed = bool(op.get("user_confirmed", False))
            cand = CandidateAction(
                dev_id,
                action,
                params=params,
                source_module="Web Dashboard",
                reason=f"Manual control: {dev_id}.{action}",
                user_confirmed=confirmed,
            )
            results, trace = orch.core.evaluate_and_execute([cand], trigger="web_device_control")
            orch.core.current_percept = sim.refresh_percept()
            return {"results": results, "trace": trace}

        if kind == "scenario_d":
            return orch.run_elderly_fall_scenario(
                pre_authorized=bool(op.get("pre_authorized", False)),
                user_confirmed=bool(op.get("user_confirmed", False)),
            )

        if kind == "scenario_e":
            return orch.run_weekly_self_improvement()

        if kind == "demo":
            step_idx = int(op.get("step_index", 0))
            return run_demo_step(step_idx, orch)

        return None

    def get_orchestrator(self, session_id: str, seed: int, ops: list[dict[str, Any]]) -> HomeMindOrchestrator:
        cached = self._cache.get(session_id)
        if cached is not None:
            c_seed, c_ops, c_orch = cached
            if c_seed == seed and c_ops == ops:
                self._cache.move_to_end(session_id)
                return c_orch
            # If client is ahead only by new ops at the end, reuse warm state when exact prefix matches
            if c_seed == seed and len(c_ops) < len(ops) and ops[: len(c_ops)] == c_ops:
                for op in ops[len(c_ops) :]:
                    self._apply_op(c_orch, op, is_replay=True)
                self._cache[session_id] = (seed, list(ops), c_orch)
                self._cache.move_to_end(session_id)
                return c_orch

        orch = HomeMindOrchestrator(seed=seed)
        for op in ops:
            self._apply_op(orch, op, is_replay=True)
        self._cache[session_id] = (seed, list(ops), orch)
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)
        return orch

    def execute_and_record(
        self,
        session_id: str,
        seed: int,
        ops: list[dict[str, Any]],
        new_op: dict[str, Any],
    ) -> tuple[HomeMindOrchestrator, list[dict[str, Any]], Any]:
        orch = self.get_orchestrator(session_id, seed, ops)
        result = self._apply_op(orch, new_op, is_replay=False)
        recorded_op = dict(new_op)
        if new_op.get("op") == "chat" and isinstance(result, dict) and "command" in result:
            recorded_op["command"] = result["command"]
            recorded_op["parse_meta"] = result.get("parse_meta", {})
        updated_ops = list(ops) + [recorded_op]
        self._cache[session_id] = (seed, updated_ops, orch)
        self._cache.move_to_end(session_id)
        return orch, updated_ops, result

    def reset(self, session_id: str, seed: int) -> HomeMindOrchestrator:
        orch = HomeMindOrchestrator(seed=seed)
        self._cache[session_id] = (seed, [], orch)
        self._cache.move_to_end(session_id)
        return orch


sessions = _SessionCache()


def build_snapshot(orch: HomeMindOrchestrator) -> dict[str, Any]:
    """Build complete UI-ready JSON snapshot of the simulated smart home."""
    sim = orch.core.simulator
    p = orch.core.current_percept
    active = sim.events.active

    rooms_meta = {
        rname: {
            "x_range": spec["x_range"],
            "y_range": spec["y_range"],
            "temp_c": round(float(sim.thermal.room_temps.get(rname, 24.0)), 2),
        }
        for rname, spec in sim.layout["rooms"].items()
    }

    devices = []
    for d in sim.registry.all_devices():
        devices.append(
            {
                "id": d.device_id,
                "name": d.name,
                "type": d.device_type,
                "room": d.room,
                "state": d.state,
                "is_active": d.is_active,
                "watts": round(float(d.current_power_watts()), 1),
                "risk_level": d.risk_level.value,
                "cannot_disable": d.cannot_disable,
                "failed": d.failed,
                "pos": list(d.pos),
                "attributes": to_jsonable(d.attributes),
            }
        )

    traces = [to_jsonable(t) for t in orch.core.explanations.all_traces()[-10:]]
    audit = [to_jsonable(e) for e in orch.core.audit_log.entries(limit=25)]

    return {
        "seed": orch.seed,
        "tick": p.tick,
        "sim_time_str": p.sim_time_str,
        "hour": p.hour,
        "is_weekend": p.is_weekend,
        "tariff_band": p.tariff_band,
        "tariff_rate": p.tariff_rate,
        "outdoor_temp_c": round(float(p.outdoor_temp_c), 2),
        "living_temp_c": round(float(p.room_sensors["Living Room"]["temp_c"]), 2),
        "total_power_watts": round(float(sim.registry.total_power_watts()), 1),
        "cumulative_energy_kwh": round(float(sim.cumulative_energy_kwh), 3),
        "cumulative_cost_rs": round(float(sim.cumulative_cost_rs), 2),
        "llm_provider": orch.llm_client.active_provider,
        "llm_model": orch.llm_client.active_model,
        "active_events": {
            "gas_leak_rooms": sorted(active.gas_leak_rooms),
            "smoke_rooms": sorted(active.smoke_rooms),
            "fire_rooms": sorted(active.fire_rooms),
            "blocked_cells": [{"pos": [x, y], "type": t} for (x, y), t in active.blocked_cells.items()],
            "intruder_detected": active.intruder_detected,
            "power_outage": active.power_outage,
            "elderly_fall_id": active.elderly_fall_id,
            "heat_wave": active.heat_wave,
        },
        "grid": {
            "width": sim.width,
            "height": sim.height,
            "rooms": rooms_meta,
            "walls": [list(w) for w in sorted(sim.walls)],
            "obstacles": [list(o) for o in sorted(sim.obstacles)],
            "doors": [
                {"id": k, "pos": list(v["pos"]), "state": v["state"]}
                for k, v in sim.doors.items()
            ],
            "exits": [{"name": ex.get("name", "EXIT"), "pos": list(ex["pos"])} for ex in sim.exits],
            "robot_pos": list(p.robot_pos),
        },
        "room_sensors": to_jsonable(p.room_sensors),
        "devices": devices,
        "audit_log": list(reversed(audit)),
        "recent_traces": list(reversed(traces)),
        "demo_steps": [{"index": i, "label": s[0], "title": s[1]} for i, s in enumerate(DEMO_STEPS)],
    }


class _VercelPathRestoreMiddleware:
    """Restore original /api/* route path when Vercel rewrites /api/:path* -> /api/index."""

    def __init__(self, inner: Any) -> None:
        self.app = inner

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            path = scope.get("path", "")
            qs_bytes = scope.get("query_string", b"")
            params = parse_qsl(qs_bytes.decode("latin-1"), keep_blank_values=True)
            restored: str | None = None
            kept_params: list[tuple[str, str]] = []
            for k, v in params:
                if k == "__path" and restored is None:
                    restored = v
                else:
                    kept_params.append((k, v))

            if restored and ":path" in restored:
                restored = None

            if not restored and path in {"", "/", "/api", "/api/index"}:
                for hk, hv in scope.get("headers") or []:
                    if hk.lower() == b"x-homemind-path":
                        restored = hv.decode("latin-1")
                        break

            if restored and (path in {"", "/", "/api", "/api/index"} or restored != path):
                clean_path = "/" + restored.lstrip("/")
                scope = dict(scope)
                scope["path"] = clean_path
                scope["raw_path"] = clean_path.encode("latin-1")
                scope["query_string"] = urlencode(kept_params).encode("latin-1")
        await self.app(scope, receive, send)


app = FastAPI(title="HomeMind AI Assistant", version="1.0.0", redirect_slashes=False)
app.add_middleware(_VercelPathRestoreMiddleware)


@app.get("/api", include_in_schema=False)
@app.get("/api/index", include_in_schema=False)
@app.get("/api/health")
def health() -> dict[str, Any]:
    orch = sessions.get_orchestrator("health", 42, [])
    return {
        "status": "ok",
        "provider": orch.llm_client.active_provider,
        "model": orch.llm_client.active_model,
        "vercel": bool(os.getenv("VERCEL")),
        "python": sys.version.split()[0],
    }


@app.post("/api/state")
def get_state(req: SessionRequest) -> dict[str, Any]:
    orch = sessions.get_orchestrator(req.session_id, req.seed, req.ops)
    return {"ops": req.ops, "snapshot": build_snapshot(orch)}


@app.post("/api/tick")
def step_tick(req: TickRequest) -> dict[str, Any]:
    orch, ops, _ = sessions.execute_and_record(
        req.session_id,
        req.seed,
        req.ops,
        {"op": "tick", "n": req.ticks},
    )
    return {"ops": ops, "snapshot": build_snapshot(orch)}


@app.post("/api/reset")
def reset_home(req: SessionRequest) -> dict[str, Any]:
    orch = sessions.reset(req.session_id, req.seed)
    return {"ops": [], "snapshot": build_snapshot(orch)}


@app.post("/api/event")
def manage_event(req: EventRequest) -> dict[str, Any]:
    if req.action == "clear_all":
        op: dict[str, Any] = {"op": "clear_events"}
    else:
        op = {"op": "trigger_event", "event_type": req.event_type, "room": req.room}
    orch, ops, out = sessions.execute_and_record(req.session_id, req.seed, req.ops, op)
    return {"ops": ops, "message": out.get("message", ""), "snapshot": build_snapshot(orch)}


@app.post("/api/chat")
def handle_chat(req: ChatRequest) -> dict[str, Any]:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Prompt text cannot be empty.")
    orch, ops, result = sessions.execute_and_record(
        req.session_id,
        req.seed,
        req.ops,
        {"op": "chat", "text": req.text.strip(), "user_confirmed": req.user_confirmed},
    )
    return {
        "ops": ops,
        "result": to_jsonable(result),
        "snapshot": build_snapshot(orch),
    }


@app.post("/api/device")
def control_device(req: DeviceActionRequest) -> dict[str, Any]:
    orch, ops, out = sessions.execute_and_record(
        req.session_id,
        req.seed,
        req.ops,
        {
            "op": "device",
            "device_id": req.device_id,
            "action": req.action,
            "params": req.params,
            "user_confirmed": req.user_confirmed,
        },
    )
    return {
        "ops": ops,
        "results": to_jsonable(out.get("results", [])),
        "trace": to_jsonable(out.get("trace")),
        "snapshot": build_snapshot(orch),
    }


@app.post("/api/modules/search")
def run_search_comparison(req: SearchRequest) -> dict[str, Any]:
    orch = sessions.get_orchestrator(req.session_id, req.seed, req.ops)
    sim = orch.core.simulator
    start = orch.core.current_percept.robot_pos
    if req.mode == "evacuation":
        prob = EvacuationProblem.from_simulator(sim, start=start)
        astar_h = make_grid_heuristic("evacuation", goals=prob.exits)
        goal = None
    else:
        goal = ROOM_CENTERS.get(req.target_room, (9, 2))
        prob = GridNavigationProblem.from_simulator(sim, start=start, goal=goal)
        astar_h = make_grid_heuristic("manhattan", goal=goal)

    runs = [
        breadth_first_search(prob, graph_search=True, record_history=True),
        depth_first_search(prob, graph_search=True, record_history=True),
        uniform_cost_search(prob, graph_search=True, record_history=True),
        astar_search(prob, astar_h, record_history=True),
    ]
    payload = []
    for r in runs:
        last_frame = r.history[-1] if r.history else {}
        payload.append(
            {
                "algorithm": r.algorithm,
                "found": r.found,
                "status": r.status,
                "steps": len(r.actions),
                "path_cost": round(float(r.path_cost), 2),
                "nodes_expanded": r.nodes_expanded,
                "nodes_generated": r.nodes_generated,
                "runtime_ms": round(float(r.runtime_ms), 3),
                "path": [list(p) for p in r.states],
                "explored": [list(c) for c in last_frame.get("explored", [])],
            }
        )
    return {
        "mode": req.mode,
        "start": list(start),
        "goal": list(goal) if goal else None,
        "algorithms": payload,
    }


@app.post("/api/modules/csp")
def run_csp_scheduler() -> dict[str, Any]:
    opt = solve_optimal_appliance_schedule()
    res = opt["result"]
    return to_jsonable(
        {
            "solved": res.solved,
            "valid": opt.get("valid", False),
            "assignment": res.assignment,
            "total_cost_rs": opt["total_cost_rs"],
            "assignments_tried": res.assignments_tried,
            "backtracks": res.backtracks,
            "runtime_ms": round(float(res.runtime_ms), 3),
        }
    )


@app.post("/api/modules/scenario_d")
def run_scenario_d(req: ScenarioDRequest) -> dict[str, Any]:
    orch, ops, out = sessions.execute_and_record(
        req.session_id,
        req.seed,
        req.ops,
        {
            "op": "scenario_d",
            "pre_authorized": req.pre_authorized,
            "user_confirmed": req.user_confirmed,
        },
    )
    return {"ops": ops, "result": to_jsonable(out), "snapshot": build_snapshot(orch)}


@app.post("/api/modules/scenario_e")
def run_scenario_e(req: SessionRequest) -> dict[str, Any]:
    orch, ops, out = sessions.execute_and_record(
        req.session_id,
        req.seed,
        req.ops,
        {"op": "scenario_e"},
    )
    return {"ops": ops, "result": to_jsonable(out), "snapshot": build_snapshot(orch)}


@app.post("/api/demo/{step_index}")
def execute_demo_step(step_index: int, req: SessionRequest) -> dict[str, Any]:
    if step_index < 0 or step_index >= len(DEMO_STEPS):
        raise HTTPException(status_code=404, detail=f"Demo step {step_index} out of range.")
    orch, ops, output = sessions.execute_and_record(
        req.session_id,
        req.seed,
        req.ops,
        {"op": "demo", "step_index": step_index},
    )
    return {
        "ops": ops,
        "step_index": step_index,
        "output": to_jsonable(output),
        "snapshot": build_snapshot(orch),
    }


# Local-development static file fallback (on Vercel, Edge CDN serves public/ directly)
@app.get("/", include_in_schema=False)
def serve_index() -> Any:
    index_file = PUBLIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse({"message": "HomeMind AI API ready. See /api/health."})


@app.get("/{asset_name}", include_in_schema=False)
def serve_public_asset(asset_name: str) -> Any:
    if asset_name.startswith("api"):
        raise HTTPException(status_code=404, detail="Not found")
    candidate = (PUBLIC_DIR / asset_name).resolve()
    if candidate.is_file() and candidate.parent == PUBLIC_DIR.resolve():
        return FileResponse(candidate)
    raise HTTPException(status_code=404, detail="Asset not found")
