const state = {
  sessionId: `web-${Math.random().toString(36).slice(2, 10)}`,
  seed: 42,
  ops: [],
  snapshot: null,
  lastSearch: null,
  selectedAlgoIndex: 3, // A*
};

const ROOM_COLORS = {
  "Living Room": "#1e3a5f",
  "Kitchen": "#3b2f1e",
  "Hallway": "#273449",
  "Bedroom 1": "#2d284d",
  "Bathroom": "#193c3d",
  "Bedroom 2": "#352847",
  "Balcony/Garden": "#1b3a2b",
};

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function apiPost(path, body = {}) {
  const res = await fetch(path, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-HomeMind-Path": path,
    },
    body: JSON.stringify({
      session_id: state.sessionId,
      seed: state.seed,
      ops: state.ops,
      ...body,
    }),
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`HTTP ${res.status}: ${errText}`);
  }
  const data = await res.json();
  if (Array.isArray(data.ops)) state.ops = data.ops;
  if (data.snapshot) state.snapshot = data.snapshot;
  return data;
}

function showBanner(kind, message, confirmCallback = null) {
  const area = document.getElementById("banner-area");
  area.innerHTML = "";
  const div = document.createElement("div");
  div.className = `banner banner-${kind}`;
  const msgSpan = document.createElement("span");
  msgSpan.textContent = message;
  div.appendChild(msgSpan);

  const btnRow = document.createElement("div");
  btnRow.className = "toolbar-group";
  if (confirmCallback) {
    const yesBtn = document.createElement("button");
    yesBtn.className = "btn btn-warn btn-sm";
    yesBtn.textContent = "Confirm & Execute";
    yesBtn.onclick = async () => {
      area.innerHTML = "";
      await confirmCallback();
    };
    btnRow.appendChild(yesBtn);
  }
  const closeBtn = document.createElement("button");
  closeBtn.className = "btn btn-secondary btn-sm";
  closeBtn.textContent = "Dismiss";
  closeBtn.onclick = () => (area.innerHTML = "");
  btnRow.appendChild(closeBtn);
  div.appendChild(btnRow);
  area.appendChild(div);
}

function renderFloorplanSVG(snapshot, overlayAlgo = null) {
  if (!snapshot || !snapshot.grid) return "";
  const g = snapshot.grid;
  const cell = 52;
  const pad = 22;
  const w = g.width * cell + pad * 2;
  const h = g.height * cell + pad * 2;

  const parts = [`<svg class="floorplan-svg" viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">`];

  // Rooms
  const gasRooms = new Set((snapshot.active_events && snapshot.active_events.gas_leak_rooms) || []);
  const smokeRooms = new Set((snapshot.active_events && snapshot.active_events.smoke_rooms) || []);
  const fireRooms = new Set((snapshot.active_events && snapshot.active_events.fire_rooms) || []);
  for (const [rname, spec] of Object.entries(g.rooms)) {
    const [x0, x1] = spec.x_range;
    const [y0, y1] = spec.y_range;
    const rx = pad + x0 * cell;
    const ry = pad + y0 * cell;
    const rw = (x1 - x0 + 1) * cell;
    const rh = (y1 - y0 + 1) * cell;
    const hasHazard = fireRooms.has(rname) || gasRooms.has(rname) || smokeRooms.has(rname);
    const fill = ROOM_COLORS[rname] || "#1e293b";
    const strokeCol = fireRooms.has(rname) ? "#ef4444" : gasRooms.has(rname) || smokeRooms.has(rname) ? "#f59e0b" : "#334155";
    const strokeW = hasHazard ? 2.5 : 1;
    parts.push(`<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" fill="${fill}" stroke="${strokeCol}" stroke-width="${strokeW}" />`);
    const tags = [];
    if (fireRooms.has(rname)) tags.push("FIRE");
    if (gasRooms.has(rname)) tags.push("GAS");
    if (smokeRooms.has(rname)) tags.push("SMOKE");
    const tagHtml = tags.length
      ? `<text x="${rx + rw / 2}" y="${ry + 16}" fill="#fca5a5" font-size="10" font-weight="800" text-anchor="middle">⚠ ${esc(tags.join(" · "))}</text>`
      : "";
    parts.push(
      tagHtml +
      `<text x="${rx + rw / 2}" y="${ry + rh / 2 - 4}" fill="#e2e8f0" font-size="11" font-weight="700" text-anchor="middle">${esc(rname)}</text>` +
      `<text x="${rx + rw / 2}" y="${ry + rh / 2 + 12}" fill="#94a3b8" font-size="10" text-anchor="middle">${spec.temp_c.toFixed(1)}°C</text>`
    );
  }

  // Grid lines
  for (let x = 0; x <= g.width; x++) {
    const gx = pad + x * cell;
    parts.push(`<line x1="${gx}" y1="${pad}" x2="${gx}" y2="${pad + g.height * cell}" stroke="rgba(148,163,184,0.12)" stroke-width="1" />`);
    if (x < g.width) {
      parts.push(`<text x="${gx + cell / 2}" y="${pad - 6}" fill="#64748b" font-size="10" text-anchor="middle">${x}</text>`);
    }
  }
  for (let y = 0; y <= g.height; y++) {
    const gy = pad + y * cell;
    parts.push(`<line x1="${pad}" y1="${gy}" x2="${pad + g.width * cell}" y2="${gy}" stroke="rgba(148,163,184,0.12)" stroke-width="1" />`);
    if (y < g.height) {
      parts.push(`<text x="${pad - 8}" y="${gy + cell / 2 + 3}" fill="#64748b" font-size="10" text-anchor="end">${y}</text>`);
    }
  }

  // Optional search overlay
  if (overlayAlgo) {
    for (const [ex, ey] of overlayAlgo.explored || []) {
      parts.push(`<rect x="${pad + ex * cell + 3}" y="${pad + ey * cell + 3}" width="${cell - 6}" height="${cell - 6}" rx="4" fill="rgba(56,189,248,0.28)" />`);
    }
    const pts = (overlayAlgo.path || []).map(([px, py]) => `${pad + px * cell + cell / 2},${pad + py * cell + cell / 2}`).join(" ");
    if (pts) {
      parts.push(`<polyline points="${pts}" fill="none" stroke="#22c55e" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" />`);
    }
  }

  // Walls
  for (const [wx, wy] of g.walls) {
    parts.push(`<rect x="${pad + wx * cell}" y="${pad + wy * cell}" width="${cell}" height="${cell}" fill="#0b1220" stroke="#1e293b" />`);
  }

  // Obstacles
  for (const [ox, oy] of g.obstacles) {
    parts.push(`<rect x="${pad + ox * cell + 6}" y="${pad + oy * cell + 6}" width="${cell - 12}" height="${cell - 12}" rx="4" fill="#64748b" opacity="0.9" />`);
  }

  // Blocked hazard cells
  for (const hcell of snapshot.active_events.blocked_cells || []) {
    const [hx, hy] = hcell.pos;
    parts.push(
      `<rect x="${pad + hx * cell + 2}" y="${pad + hy * cell + 2}" width="${cell - 4}" height="${cell - 4}" rx="4" fill="#ef4444" opacity="0.88" />` +
      `<text x="${pad + hx * cell + cell / 2}" y="${pad + hy * cell + cell / 2 + 4}" fill="#fff" font-size="10" font-weight="800" text-anchor="middle">${esc(hcell.type.slice(0, 3).toUpperCase())}</text>`
    );
  }

  // Doors & Exits
  for (const d of g.doors) {
    const [dx, dy] = d.pos;
    const col = d.state === "open" ? "#22c55e" : d.state === "closed" ? "#f59e0b" : "#ef4444";
    parts.push(`<rect x="${pad + dx * cell + 14}" y="${pad + dy * cell + 14}" width="${cell - 28}" height="${cell - 28}" rx="3" fill="${col}" stroke="#0b1120" stroke-width="2" />`);
  }
  for (const ex of g.exits) {
    const [exX, exY] = ex.pos;
    parts.push(
      `<rect x="${pad + exX * cell + 6}" y="${pad + exY * cell + 13}" width="${cell - 12}" height="24" rx="5" fill="#bbf7d0" stroke="#16a34a" />` +
      `<text x="${pad + exX * cell + cell / 2}" y="${pad + exY * cell + 29}" fill="#14532d" font-size="10" font-weight="800" text-anchor="middle">EXIT</text>`
    );
  }

  // Active devices
  for (const dev of snapshot.devices) {
    if (dev.id === "patrol_robot" || !dev.is_active) continue;
    const [dx, dy] = dev.pos;
    const cx = pad + dx * cell + cell / 2;
    const cy = pad + dy * cell + cell / 2;
    parts.push(`<polygon points="${cx},${cy - 8} ${cx - 7},${cy + 6} ${cx + 7},${cy + 6}" fill="#f59e0b" stroke="#1f1302" stroke-width="1.2" />`);
  }

  // Patrol Robot
  const [rx, ry] = g.robot_pos;
  const rcx = pad + rx * cell + cell / 2;
  const rcy = pad + ry * cell + cell / 2;
  parts.push(
    `<circle cx="${rcx}" cy="${rcy}" r="13" fill="#3b82f6" stroke="#fff" stroke-width="2" />` +
    `<text x="${rcx}" y="${rcy + 4}" fill="#fff" font-size="9" font-weight="800" text-anchor="middle">BOT</text>`
  );

  parts.push("</svg>");
  return parts.join("");
}

function defaultActionForDevice(dev) {
  if (dev.type === "lock") return dev.state === "locked" ? "unlock" : "lock";
  if (["window_blinds", "gas_valve", "irrigation"].includes(dev.type)) {
    return dev.state === "open" ? "close" : "open";
  }
  if (["alarm", "security_alarm"].includes(dev.type)) {
    return dev.state === "armed" ? "disarm" : "arm";
  }
  if (dev.type === "robot") return "dock";
  return dev.is_active ? "turn_off" : "turn_on";
}

async function triggerDeviceAction(devId, action, userConfirmed = false) {
  try {
    const data = await apiPost("/api/device", {
      device_id: devId,
      action,
      user_confirmed: userConfirmed,
    });
    renderSnapshot();
    const r = (data.results || [])[0];
    if (!r) return;
    if (r.status === "pending_confirmation") {
      showBanner("warn", `Confirmation required: ${r.message}`, () => triggerDeviceAction(devId, action, true));
    } else if (r.status === "vetoed" || r.status === "failed") {
      showBanner("danger", `${r.status.toUpperCase()}: ${r.message}`);
    } else {
      showBanner("ok", r.message);
    }
  } catch (err) {
    showBanner("danger", err.message);
  }
}

function renderSnapshot() {
  const s = state.snapshot;
  if (!s) return;

  document.getElementById("pill-clock").textContent = `Clock: ${s.sim_time_str}`;
  document.getElementById("pill-tariff").textContent = `Tariff: ${s.tariff_band} (Rs.${s.tariff_rate}/kWh)`;
  document.getElementById("pill-llm").textContent = `LLM: ${s.llm_provider}`;
  document.getElementById("metric-outdoor").textContent = `${s.outdoor_temp_c.toFixed(1)} °C`;
  document.getElementById("metric-living").textContent = `${s.living_temp_c.toFixed(1)} °C`;
  document.getElementById("metric-power").textContent = `${s.total_power_watts.toFixed(0)} W`;
  document.getElementById("metric-bill").textContent = `Rs. ${s.cumulative_cost_rs.toFixed(2)}`;
  document.getElementById("floorplan-subtitle").textContent = `Tick ${s.tick} · ${s.sim_time_str}`;

  const ae = s.active_events || {};
  const hazardsList = [];
  if ((ae.gas_leak_rooms || []).length) hazardsList.push(`Gas Leak: ${ae.gas_leak_rooms.join(", ")}`);
  if ((ae.smoke_rooms || []).length) hazardsList.push(`Smoke: ${ae.smoke_rooms.join(", ")}`);
  if ((ae.fire_rooms || []).length) hazardsList.push(`Fire: ${ae.fire_rooms.join(", ")}`);
  if (ae.intruder_detected) hazardsList.push("Intruder Detected");
  if (ae.power_outage) hazardsList.push("Power Outage");
  if (ae.elderly_fall_id) hazardsList.push(`Elderly Fall (${ae.elderly_fall_id})`);
  if (ae.heat_wave) hazardsList.push("Heat Wave");
  const hazardStrip = document.getElementById("active-hazards-strip");
  if (hazardStrip) {
    if (hazardsList.length) {
      hazardStrip.className = "hazards-strip hazards-active";
      hazardStrip.textContent = `Active Hazards / Events: ${hazardsList.join(" | ")}`;
    } else {
      hazardStrip.className = "hazards-strip hazards-clear";
      hazardStrip.textContent = "Active Hazards: None";
    }
  }

  document.getElementById("floorplan-container").innerHTML = renderFloorplanSVG(s);

  // Room sensors
  const sensorBody = document.querySelector("#tbl-sensors tbody");
  sensorBody.innerHTML = Object.entries(s.room_sensors)
    .map(
      ([room, vals]) => `<tr>
        <td><strong>${esc(room)}</strong></td>
        <td>${Number(vals.temp_c).toFixed(1)}°C</td>
        <td>${Math.round(vals.lux)}</td>
        <td>${vals.motion ? '<span class="badge badge-ok">Yes</span>' : '<span class="badge badge-muted">No</span>'}</td>
        <td>${Number(vals.gas_level).toFixed(2)}</td>
        <td>${Number(vals.smoke_level).toFixed(2)}</td>
      </tr>`
    )
    .join("");

  // Devices
  document.getElementById("chip-device-count").textContent = `${s.devices.length} devices`;
  const devBody = document.querySelector("#tbl-devices tbody");
  devBody.innerHTML = "";
  for (const dev of s.devices) {
    const tr = document.createElement("tr");
    const nextAction = defaultActionForDevice(dev);
    const riskCls = dev.risk_level === "high" ? "badge-danger" : dev.risk_level === "medium" ? "badge-warn" : "badge-ok";
    const stateCls = dev.is_active ? "badge-ok" : "badge-muted";
    tr.innerHTML = `
      <td><strong>${esc(dev.id)}</strong></td>
      <td>${esc(dev.room)}</td>
      <td><span class="badge ${stateCls}">${esc(dev.state)}</span></td>
      <td>${dev.watts}</td>
      <td><span class="badge ${riskCls}">${esc(dev.risk_level)}</span></td>
      <td></td>
    `;
    const btn = document.createElement("button");
    btn.className = "btn btn-secondary btn-sm";
    btn.textContent = nextAction;
    btn.onclick = () => triggerDeviceAction(dev.id, nextAction, false);
    tr.lastElementChild.appendChild(btn);
    devBody.appendChild(tr);
  }

  // Audit Log
  document.getElementById("chip-audit-count").textContent = `${s.audit_log.length} entries`;
  const auditBody = document.querySelector("#tbl-audit tbody");
  auditBody.innerHTML = s.audit_log
    .map((e) => {
      const vCls = e.safety_verdict === "veto" ? "badge-danger" : e.safety_verdict === "confirm" ? "badge-warn" : "badge-ok";
      return `<tr>
        <td>${esc(e.timestamp)}</td>
        <td>${esc(e.trigger)}</td>
        <td><strong>${esc(e.device_id)}</strong></td>
        <td>${esc(e.action)}</td>
        <td><span class="badge ${vCls}">${esc(e.safety_verdict)}</span></td>
        <td>${esc(e.status)}</td>
        <td>${esc(e.reason)}</td>
      </tr>`;
    })
    .join("");

  // Traces
  const tracesWrap = document.getElementById("traces-list");
  tracesWrap.innerHTML = s.recent_traces.length
    ? s.recent_traces
        .map(
          (t) => `<div class="trace-card">
            <div><strong>${esc(t.trigger)}</strong> · <span class="badge badge-muted">${esc(t.safety_verdict)}</span></div>
            <p>${esc(t.summary)}</p>
            <details>
              <summary>Steps (${(t.steps || []).length}) &amp; Proof (${(t.safety_proof || []).length})</summary>
              <pre>${esc(JSON.stringify(t, null, 2))}</pre>
            </details>
          </div>`
        )
        .join("")
    : '<p class="empty-state">No reasoning traces recorded yet. Step a tick or send a chat command.</p>';

  // Demo buttons (once)
  const demoWrap = document.getElementById("demo-buttons");
  if (!demoWrap.hasChildNodes() && s.demo_steps) {
    for (const step of s.demo_steps) {
      const b = document.createElement("button");
      b.className = "btn btn-secondary btn-sm";
      b.textContent = `${step.label}: ${step.title.slice(0, 26)}...`;
      b.title = step.title;
      b.onclick = () => runDemoStep(step.index);
      demoWrap.appendChild(b);
    }
  }
}

async function sendChat(text, userConfirmed = false) {
  const outEl = document.getElementById("chat-output");
  outEl.classList.remove("empty-state");
  outEl.innerHTML = "Thinking across HomeMind Modules I–X...";
  try {
    const data = await apiPost("/api/chat", { text, user_confirmed: userConfirmed });
    renderSnapshot();
    const r = data.result || {};
    const pending = r.pending_confirmations || [];
    const results = r.results || [];
    const needsConfirm =
      r.status === "pending_confirmation" ||
      pending.length > 0 ||
      results.some((x) => x.status === "pending_confirmation");

    const safetyVerdict = r.trace ? r.trace.safety_verdict : r.status;
    const verdictCls = safetyVerdict === "veto" ? "badge-danger" : needsConfirm ? "badge-warn" : "badge-ok";

    outEl.innerHTML = `
      <div class="card-header">
        <strong>Grounded Explanation</strong>
        <span class="badge ${verdictCls}">Safety: ${esc(safetyVerdict)}</span>
      </div>
      <p>${esc(r.explanation || r.answer || JSON.stringify(r))}</p>
      <div id="chat-confirm-slot"></div>
      <details open>
        <summary>Parsed HomeCommand &amp; Module Trace</summary>
        <pre>${esc(JSON.stringify({ command: r.command, parse_meta: r.parse_meta, trace: r.trace }, null, 2))}</pre>
      </details>
    `;

    if (needsConfirm && !userConfirmed) {
      const slot = document.getElementById("chat-confirm-slot");
      const btn = document.createElement("button");
      btn.className = "btn btn-warn";
      btn.textContent = "Confirm High-Risk Action & Re-Run";
      btn.onclick = () => sendChat(text, true);
      slot.appendChild(btn);
    }
  } catch (err) {
    outEl.innerHTML = `<span class="badge badge-danger">Error</span> ${esc(err.message)}`;
  }
}

async function runSearch() {
  const mode = document.getElementById("sel-search-mode").value;
  const targetRoom = document.getElementById("sel-search-room").value;
  const out = document.getElementById("search-results");
  out.innerHTML = "Running BFS, DFS, UCS, and A*...";
  try {
    const data = await apiPost("/api/modules/search", { mode, target_room: targetRoom });
    state.lastSearch = data;
    state.selectedAlgoIndex = data.algorithms.length - 1;
    renderSearchResults();
  } catch (err) {
    out.innerHTML = `<span class="badge badge-danger">Error</span> ${esc(err.message)}`;
  }
}

function renderSearchResults() {
  const data = state.lastSearch;
  if (!data) return;
  const out = document.getElementById("search-results");
  const rowsHtml = data.algorithms
    .map(
      (a, idx) => `<tr class="algo-row" data-idx="${idx}" style="cursor:pointer;${idx === state.selectedAlgoIndex ? "background:rgba(6,182,212,0.14);" : ""}">
        <td><strong>${esc(a.algorithm)}</strong></td>
        <td>${a.found ? "Yes" : "No"}</td>
        <td>${a.steps}</td>
        <td>${a.path_cost}</td>
        <td>${a.nodes_expanded}</td>
        <td>${a.runtime_ms} ms</td>
      </tr>`
    )
    .join("");
  out.innerHTML = `
    <p style="margin-top:0">Click any row to overlay explored cells &amp; path on the grid:</p>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Algorithm</th><th>Found</th><th>Steps</th><th>Cost</th><th>Expanded</th><th>Time</th></tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>
  `;
  out.querySelectorAll(".algo-row").forEach((tr) => {
    tr.onclick = () => {
      state.selectedAlgoIndex = Number(tr.dataset.idx);
      renderSearchResults();
    };
  });
  document.getElementById("search-preview-map").innerHTML = renderFloorplanSVG(
    state.snapshot,
    data.algorithms[state.selectedAlgoIndex]
  );
}

async function runDemoStep(idx) {
  const out = document.getElementById("demo-output");
  out.innerHTML = `Executing Step ${idx + 1}...`;
  try {
    const data = await apiPost(`/api/demo/${idx}`);
    renderSnapshot();
    out.innerHTML = `<strong>${esc(data.output.module)} — ${esc(data.output.title)}</strong><pre>${esc(JSON.stringify(data.output, null, 2))}</pre>`;
  } catch (err) {
    out.innerHTML = `<span class="badge badge-danger">Error</span> ${esc(err.message)}`;
  }
}

async function init() {
  // Tabs
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.onclick = () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");
    };
  });

  document.getElementById("btn-tick-1").onclick = async () => {
    await apiPost("/api/tick", { ticks: 1 });
    renderSnapshot();
  };
  document.getElementById("btn-tick-12").onclick = async () => {
    await apiPost("/api/tick", { ticks: 12 });
    renderSnapshot();
  };
  document.getElementById("btn-reset").onclick = async () => {
    await apiPost("/api/reset");
    renderSnapshot();
    showBanner("ok", "Simulation reset to Day 1 (Mon) 00:00.");
  };
  document.getElementById("btn-trigger-event").onclick = async () => {
    const eventType = document.getElementById("sel-event").value;
    const room = document.getElementById("sel-event-room").value;
    const data = await apiPost("/api/event", { action: "trigger", event_type: eventType, room });
    renderSnapshot();
    showBanner("warn", data.message || `Triggered ${eventType}`);
  };
  document.getElementById("btn-clear-events").onclick = async () => {
    const data = await apiPost("/api/event", { action: "clear_all" });
    renderSnapshot();
    showBanner("ok", data.message || "Cleared active hazards.");
  };

  document.getElementById("chat-form").onsubmit = async (e) => {
    e.preventDefault();
    const input = document.getElementById("chat-input");
    const text = input.value.trim();
    if (!text) return;
    await sendChat(text, false);
  };

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.onclick = () => {
      document.getElementById("chat-input").value = btn.dataset.prompt;
      sendChat(btn.dataset.prompt, false);
    };
  });

  document.getElementById("btn-run-search").onclick = runSearch;

  document.getElementById("btn-run-csp").onclick = async () => {
    const out = document.getElementById("module-extra-output");
    out.innerHTML = "Solving Appliance Scheduling CSP...";
    const data = await apiPost("/api/modules/csp");
    out.innerHTML = `<strong>Module IV Appliance CSP Schedule</strong><pre>${esc(JSON.stringify(data, null, 2))}</pre>`;
  };

  document.getElementById("btn-run-scen-d").onclick = async () => {
    const out = document.getElementById("module-extra-output");
    out.innerHTML = "Running Scenario D (Elderly Fall + Safety Gate)...";
    const data = await apiPost("/api/modules/scenario_d", { pre_authorized: false, user_confirmed: false });
    renderSnapshot();
    out.innerHTML = `<strong>Scenario D Output</strong><pre>${esc(JSON.stringify(data.result, null, 2))}</pre>`;
  };

  document.getElementById("btn-run-scen-e").onclick = async () => {
    const out = document.getElementById("module-extra-output");
    out.innerHTML = "Running Scenario E (Weekly Retraining & RL Evaluation)...";
    const data = await apiPost("/api/modules/scenario_e");
    renderSnapshot();
    out.innerHTML = `<strong>Scenario E Output</strong><pre>${esc(JSON.stringify(data.result, null, 2))}</pre>`;
  };

  try {
    await apiPost("/api/state");
    renderSnapshot();
  } catch (err) {
    showBanner("danger", `Failed to load HomeMind API: ${err.message}`);
  }
}

init();
