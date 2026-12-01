"""Crowd dynamics, Monte Carlo forecast, action recommender and the live simulation.

One vectorised `advance` function drives both the live simulation (1 run) and the forecast
(hundreds of noisy runs), so what the operator sees and what is predicted never disagree.

Compared with a pure simulator, the live state can be corrected by measurements:
* camera counts replace the modelled count of a zone (``Simulation.observe``),
* measured path flows recalibrate path capacities (``Simulation.calibrate_edge``),
* the XGBoost demand forecaster supplies the arrivals for the next 15 minutes.
"""
import numpy as np

from .demand import DemandForecaster, simulate_day
from .venue import CRITICAL_DENSITY, JAM_DENSITY, SCENARIOS, VENUES, density_level

DT = 0.5            # simulation step, minutes
HORIZON_MIN = 15    # forecast horizon
RUNS = 300          # Monte Carlo futures per forecast
BOOST = 1.5         # capacity multiplier for "staff / widen / one-way this path"
RESTRICT = 0.35     # capacity left when staff hold people back on a path
THROTTLE = 0.4      # share of entry capacity still let in when an entry is held back
OBSERVE_WEIGHT = 0.8        # trust in a camera count versus the model
QUEUE_CRITICAL_WAIT = 20.0  # minutes outside the gate before people push / climb barriers


# ---------------------------------------------------------------- interventions
class Modifiers:
    """Operator interventions that persist in the live simulation."""

    def __init__(self, venue):
        self.cap = np.array([0.0 if e.reserve else 1.0 for e in venue.edges])
        self.entry = {z.id: 1.0 for z in venue.zones if z.entry}

    def copy(self):
        m = Modifiers.__new__(Modifiers)
        m.cap = self.cap.copy()
        m.entry = dict(self.entry)
        return m


def apply_action(venue, mods, action):
    """Apply {"type", "target", "value"} to `mods`. Returns a human-readable description."""
    kind, target = action.get("type"), action.get("target")
    if kind in ("open_edge", "close_edge", "boost_edge", "restrict_edge"):
        if target not in venue.edge_index:
            raise ValueError(f"unknown path '{target}'")
        i = venue.edge_index[target]
        e = venue.edges[i]
        name = (e.label or e.id).replace(" (reserve)", "")
        if kind == "open_edge":
            mods.cap[i] = 1.0
            return f"Open {name}"
        if kind == "close_edge":
            mods.cap[i] = 0.0
            return f"Close {name}"
        if kind == "boost_edge":
            mods.cap[i] = BOOST
            return f"Deploy stewards, one-way flow on {name} (+{int((BOOST - 1) * 100)}% capacity)"
        mods.cap[i] = RESTRICT
        return f"Hold people back: {name} (cordon / PA announcement, {int(RESTRICT * 100)}% flow)"
    if kind == "throttle_entry":
        if target not in mods.entry:
            raise ValueError(f"'{target}' is not an entry")
        factor = float(action.get("value", THROTTLE))
        mods.entry[target] = max(0.0, min(1.0, factor))
        return f"Hold entry at {venue.zone(target).name} (let in {int(mods.entry[target] * 100)}%)"
    raise ValueError(f"unknown action type '{kind}'")


# ---------------------------------------------------------------- dynamics
def advance(venue, N, mods, phase, inflow, dt, cap_noise=None):
    """Move the crowd by dt minutes. N has shape (R, zones) and is modified in place.

    inflow: (R, zones) arrivals per minute. Returns (left the venue (R,), flows (R, edges)).
    """
    R = N.shape[0]
    area = np.array([z.area for z in venue.zones])
    N += np.minimum(inflow * dt, np.maximum(JAM_DENSITY * area - N, 0))
    evac = np.zeros(R)
    flows = np.zeros((R, len(venue.edges)))
    for k, e in enumerate(venue.edges):
        if not e.active(phase) or mods.cap[k] == 0:
            continue
        i = venue.zone_index[e.src]
        cap = e.cap * mods.cap[k] * (cap_noise[:, k] if cap_noise is not None else 1.0)
        desired = N[:, i] * e.rate * dt
        if e.dst == "outside":
            move = np.minimum(np.minimum(desired, cap * dt), N[:, i])
            evac += move
        else:
            j = venue.zone_index[e.dst]
            speed = np.clip(1 - N[:, j] / (JAM_DENSITY * area[j]), 0, 1)   # slower into dense crowds
            room = np.maximum(JAM_DENSITY * area[j] - N[:, j], 0)
            move = np.minimum(np.minimum(desired, cap * dt * speed), np.minimum(room, N[:, i]))
            N[:, j] += move
        N[:, i] -= move
        flows[:, k] = move / dt
    return evac, flows


def phase_at(spec, t):
    phase = spec["phases"][0][1]
    for start, name in spec["phases"]:
        if t >= start:
            phase = name
    return phase


def forecast(venue, N0, mods, spec_or_phase, inflow_path, t0=0.0, horizon=HORIZON_MIN, runs=RUNS, seed=7):
    """Monte Carlo: `runs` noisy futures from the current state.

    inflow_path: (zones,) constant arrivals or (minutes, zones) per-minute arrivals.
    spec_or_phase: a scenario spec (phase changes are followed) or a fixed phase name.
    """
    rng = np.random.default_rng(seed)               # same seed -> fair comparison between actions
    steps = int(round(horizon / DT))
    area = np.array([z.area for z in venue.zones])
    N = np.tile(N0, (runs, 1)).astype(float)
    path = np.atleast_2d(np.asarray(inflow_path, dtype=float))
    demand_noise = rng.lognormal(0, 0.2, (runs, 1))
    cap_noise = rng.lognormal(0, 0.1, (runs, len(venue.edges)))
    dens = np.empty((runs, steps + 1, len(area)))
    dens[:, 0] = N / area
    for s in range(steps):
        t = t0 + s * DT
        phase = spec_or_phase if isinstance(spec_or_phase, str) else phase_at(spec_or_phase, t)
        inflow = path[min(int(s * DT), len(path) - 1)] * demand_noise
        advance(venue, N, mods, phase, inflow, DT, cap_noise=cap_noise)
        dens[:, s + 1] = N / area
    return dens


def summarise(venue, dens):
    """Turn raw forecast densities into per-zone risk numbers."""
    steps = dens.shape[1] - 1
    out = {}
    for z in venue.zones:
        d = dens[:, :, venue.zone_index[z.id]]
        peak = d.max(axis=1)
        hit = d >= CRITICAL_DENSITY
        ever = hit.any(axis=1)
        ttc = None
        if ever.mean() >= 0.05:
            first = hit[ever].argmax(axis=1) * DT
            ttc = {"p10": round(float(np.percentile(first, 10)), 1),
                   "p50": round(float(np.percentile(first, 50)), 1),
                   "p90": round(float(np.percentile(first, 90)), 1)}
        out[z.id] = {
            "peak_p50": round(float(np.percentile(peak, 50)), 2),
            "peak_p90": round(float(np.percentile(peak, 90)), 2),
            "prob_critical": round(float(ever.mean()), 3),
            "exposure": round(float(np.clip(d - 3.5, 0, None).mean()), 3),
            "time_to_critical": ttc,
            "fan": {"t": [round(s * DT, 1) for s in range(steps + 1)],
                    "p10": np.round(np.percentile(d, 10, axis=0), 2).tolist(),
                    "p50": np.round(np.percentile(d, 50, axis=0), 2).tolist(),
                    "p90": np.round(np.percentile(d, 90, axis=0), 2).tolist()},
        }
    return out


def risk_score(summary):
    """Lower is better: weighted chance of crush plus how far the bad case overshoots."""
    return sum(10 * s["prob_critical"] + max(0.0, s["peak_p90"] - CRITICAL_DENSITY) + 4 * s["exposure"]
               for s in summary.values())


def overall_status(zones, summary, precursors=()):
    worst_now = max(z["density"] for z in zones)
    worst_prob = max(s["prob_critical"] for s in summary.values())
    if worst_now >= CRITICAL_DENSITY:
        return "CRITICAL"
    if worst_prob >= 0.5 or worst_now >= 4.0 or any(p["severity"] == "high" for p in precursors):
        return "DANGER"
    if worst_prob >= 0.1 or worst_now >= 2.5 or precursors:
        return "WATCH"
    return "SAFE"


def candidate_actions(venue, mods, phase, inflow_now):
    acts = []
    for k, e in enumerate(venue.edges):
        if e.reserve and mods.cap[k] == 0:
            acts.append({"type": "open_edge", "target": e.id})
            continue
        if not e.active(phase) or mods.cap[k] == 0:
            continue
        if e.controllable and mods.cap[k] < BOOST:
            acts.append({"type": "boost_edge", "target": e.id})
        if e.restrictable and mods.cap[k] > RESTRICT:
            acts.append({"type": "restrict_edge", "target": e.id})
    for zid, share in mods.entry.items():
        if share > THROTTLE and inflow_now[venue.zone_index[zid]] > 0:
            acts.append({"type": "throttle_entry", "target": zid, "value": THROTTLE})
    return acts


def recommend(sim, base_score, top=3, runs=RUNS):
    """Try every candidate action on the same random futures and rank by risk reduction."""
    ranked = []
    for act in candidate_actions(sim.venue, sim.mods, sim.phase, sim.inflow[0]):
        trial = sim.mods.copy()
        text = apply_action(sim.venue, trial, act)
        dens = forecast(sim.venue, sim.N[0], trial, sim.phase, sim.inflow_path(trial), sim.t, runs=runs)
        score = risk_score(summarise(sim.venue, dens))
        if score < base_score - 0.05:
            ranked.append({**act, "text": text, "risk_before": round(base_score, 2), "risk_after": round(score, 2),
                           "reduction_pct": round(100 * (base_score - score) / max(base_score, 1e-9))})
    ranked.sort(key=lambda r: r["risk_after"])
    return ranked[:top]


# ---------------------------------------------------------------- crowd precursors
def precursors(venue, zones, flows, mods, camera=None):
    """Warning signs that come *before* critical density.

    * counter-flow: two streams pushing through the same bottleneck in opposite directions,
    * saturation: a path running at its capacity while its source zone keeps filling,
    * camera signs (measured): stop-and-go motion and opposing streams from tracked people.
    """
    out, dens = [], {z["id"]: z["density"] for z in zones}
    seen = set()
    for k, e in enumerate(venue.edges):
        if e.dst == "outside" or flows[k] < 5:
            continue
        for k2, e2 in enumerate(venue.edges):
            if e2.src == e.dst and e2.dst == e.src and flows[k2] >= 5 and (k2, k) not in seen:
                seen.add((k, k2))
                ratio = min(flows[k], flows[k2]) / max(flows[k], flows[k2])
                d = max(dens[e.src], dens[e.dst])
                if ratio >= 0.2 and d >= 2.0:
                    out.append({"kind": "counter-flow", "zone": venue.zone(e.dst).name,
                                "severity": "high" if d >= 3.5 else "medium",
                                "text": f"Opposing streams between {venue.zone(e.src).name} and "
                                        f"{venue.zone(e.dst).name} ({flows[k]:.0f} vs {flows[k2]:.0f} per min)"})
    for k, e in enumerate(venue.edges):
        cap = e.cap * mods.cap[k]
        if e.dst != "outside" and cap > 0 and flows[k] >= 0.9 * cap and dens[e.src] >= 3.0:
            out.append({"kind": "saturation", "zone": venue.zone(e.src).name, "severity": "medium",
                        "text": f"{e.label or e.id} is at capacity ({flows[k]:.0f}/{cap:.0f} per min) "
                                f"while {venue.zone(e.src).name} is at {dens[e.src]:.1f} people/m²"})
    for zid, cam in (camera or {}).items():
        m = cam.get("motion") or {}
        if m.get("counterflow", 0) >= 0.25 and m.get("moving", 0) >= 6:
            out.append({"kind": "camera counter-flow", "zone": venue.zone(zid).name, "severity": "high",
                        "text": f"Camera sees {int(m['counterflow'] * 100)}% of people moving against the "
                                f"main stream in {venue.zone(zid).name}"})
        if m.get("stop_and_go", 0) >= 0.6 and m.get("moving", 0) >= 6:
            out.append({"kind": "stop-and-go", "zone": venue.zone(zid).name, "severity": "high",
                        "text": f"Stop-and-go waves measured in {venue.zone(zid).name} "
                                f"(speed varies {m['stop_and_go']:.1f}x its mean)"})
    return out


# ---------------------------------------------------------------- entry queue radar
def queue_radar(queue0, demand_path, lanes, per_lane, throttle, runs=RUNS, seed=7, max_lanes=None):
    """People waiting outside an entry: chance the wait passes QUEUE_CRITICAL_WAIT, and how many
    screening lanes keep it safe. Uses the same random demand for every lane option."""
    rng = np.random.default_rng(seed)
    demand = np.asarray(demand_path, dtype=float)
    factor = rng.lognormal(0, 0.2, (runs, 1))
    arrivals = rng.poisson(demand[None, :] * factor)

    def run(n_lanes):
        cap = n_lanes * per_lane * throttle
        q = np.empty((runs, len(demand) + 1))
        q[:, 0] = queue0
        for t in range(len(demand)):
            q[:, t + 1] = np.maximum(q[:, t] + arrivals[:, t] - cap, 0)
        wait = q / max(cap, 1e-9)
        hit = wait >= QUEUE_CRITICAL_WAIT
        return q, wait, hit.any(axis=1), np.where(hit.any(axis=1), hit.argmax(axis=1), -1)

    q, wait, ever, first = run(lanes)
    crossing = first[first >= 0]
    table = []
    for n in range(max(1, lanes - 2), (max_lanes or lanes + 5) + 1):
        _, w, e, _ = run(n)
        table.append({"lanes": n, "prob_long_wait": round(float(e.mean()), 3),
                      "p90_wait_min": round(float(np.percentile(w.max(axis=1), 90)), 1)})
    safe = next((r["lanes"] for r in table if r["prob_long_wait"] <= 0.1), None)
    return {
        "queue_now": round(float(queue0)),
        "wait_now_min": round(float(queue0 / max(lanes * per_lane * throttle, 1e-9)), 1),
        "prob_long_wait": round(float(ever.mean()), 3),
        "time_to_long_wait": ({"p50": int(np.median(crossing)), "p10": int(np.percentile(crossing, 10)),
                               "p90": int(np.percentile(crossing, 90))} if len(crossing) >= 0.1 * runs else None),
        "queue_p50": np.round(np.percentile(q, 50, axis=0)).tolist(),
        "queue_p90": np.round(np.percentile(q, 90, axis=0)).tolist(),
        "lanes": lanes, "safe_lanes": safe, "what_if": table, "critical_wait_min": QUEUE_CRITICAL_WAIT,
    }


# ---------------------------------------------------------------- live simulation
class Simulation:
    """A running venue: live state, history, operator actions, scenario events and measurements."""

    def __init__(self, scenario="platform_change", forecaster=None):
        self.forecaster = forecaster or DemandForecaster()
        self.reset(scenario)

    def reset(self, scenario=None):
        self.scenario_key = scenario or self.scenario_key
        self.spec = SCENARIOS[self.scenario_key]
        self.venue = VENUES[self.spec["venue"]]()
        self.mods = Modifiers(self.venue)
        self.base_cap = np.array([e.cap for e in self.venue.edges])
        self.t = 0.0
        self.N = np.zeros((1, len(self.venue.zones)))
        for zid, n in self.spec["initial"].items():
            self.N[0, self.venue.zone_index[zid]] = n
        self.evacuated = 0.0
        self.surge = 1.0
        self.flows = np.zeros(len(self.venue.edges))
        self.history, self.arrival_log = [], []
        self.fired, self.log = set(), []
        self.camera = {}                    # zone id -> latest camera measurement
        self.calibrated = {}                # edge id -> measured capacity
        self.gate = dict(self.spec.get("gate") or {})
        self.queue = 0.0                    # people waiting outside the entry gate
        d = self.spec.get("demand")
        if d:
            rng = np.random.default_rng(d["seed"])
            self.day, self.schedule = simulate_day(rng, d["event"], d["special"])
        self.inflow = self._inflow()

    # ---- arrivals
    @property
    def clock_min(self):
        d = self.spec.get("demand")
        return int(d["start_min"] + self.t) if d else int(self.t)

    def demand_now(self):
        """People arriving at the entrance per minute right now (before the gate)."""
        d = self.spec.get("demand")
        if not d:
            return 0.0
        return float(self.day[self.clock_min]) * self.surge

    def gate_capacity(self, mods=None):
        mods = mods or self.mods
        if not self.gate:
            return np.inf
        return self.gate["lanes"] * self.gate["per_lane"] * mods.entry.get(self.gate["zone"], 1.0)

    def _inflow(self):
        v = np.zeros((1, len(self.venue.zones)))
        d = self.spec.get("demand")
        if d:
            v[0, self.venue.zone_index[d["zone"]]] = min(self.demand_now() + self.queue / DT, self.gate_capacity())
        for zid, fn in self.spec.get("inflow", {}).items():
            v[0, self.venue.zone_index[zid]] = fn(self.t) * self.mods.entry.get(zid, 1.0) * self.surge
        return v

    def demand_forecast(self):
        """Arrivals expected at the entrance for each of the next 15 minutes (XGBoost)."""
        d = self.spec.get("demand")
        if not d:
            return None
        path = self.forecaster.forecast(self.day, self.schedule, self.clock_min, d["event"], HORIZON_MIN)
        return path * self.surge

    def inflow_path(self, mods=None):
        """(minutes, zones) arrivals for the forecast, respecting gate capacity and throttles."""
        mods = mods or self.mods
        d = self.spec.get("demand")
        if not d:
            path = np.tile(self.inflow[0], (HORIZON_MIN, 1))
            for zid, share in mods.entry.items():
                k = self.venue.zone_index[zid]
                path[:, k] *= share / max(self.mods.entry[zid], 1e-9)
            return path
        demand, cap = self.demand_forecast(), self.gate_capacity(mods)
        path = np.zeros((HORIZON_MIN, len(self.venue.zones)))
        q, k = self.queue, self.venue.zone_index[d["zone"]]
        for m in range(HORIZON_MIN):
            admitted = min(demand[m] + q, cap)
            q = q + demand[m] - admitted
            path[m, k] = admitted
        return path

    @property
    def phase(self):
        return phase_at(self.spec, self.t)

    def _fire_events(self):
        for n, (when, kind, target) in enumerate(self.spec["events"]):
            if n not in self.fired and self.t >= when:
                self.fired.add(n)
                if kind == "log":
                    self.log.append(f"Event at {self.t:.0f} min: {target}")
                else:
                    text = apply_action(self.venue, self.mods, {"type": kind, "target": target})
                    self.log.append(f"Event at {self.t:.0f} min: {text}")

    def inject_surge(self):
        self.surge = 1.8
        biggest = max(self.venue.zones, key=lambda z: self.N[0, self.venue.zone_index[z.id]])
        if not self.spec.get("demand") and self.phase == "out":
            self.N[0, self.venue.zone_index[biggest.id]] += 500
        self.log.append("Operator injected a crowd surge (+80% arrivals)")

    def step(self, minutes=1.0):
        for _ in range(int(round(minutes / DT))):
            self._fire_events()
            demand = self.demand_now()
            self.inflow = self._inflow()
            if self.spec.get("demand"):
                admitted = self.inflow[0, self.venue.zone_index[self.spec["demand"]["zone"]]]
                self.queue = max(0.0, self.queue + (demand - admitted) * DT)
                self.arrival_log.append((self.t, demand, admitted))
            evac, flows = advance(self.venue, self.N, self.mods, self.phase, self.inflow, DT)
            self.evacuated += float(evac[0])
            self.flows = flows[0]
            self.t += DT
        self.arrival_log = self.arrival_log[-240:]

    # ---- measurements
    def observe(self, zone_id, count, motion=None, source="camera", weight=OBSERVE_WEIGHT):
        """Correct the model with a measured head count for one zone (data assimilation)."""
        if zone_id not in self.venue.zone_index:
            raise ValueError(f"unknown zone '{zone_id}'")
        k = self.venue.zone_index[zone_id]
        area = self.venue.zones[k].area
        count = float(min(max(count, 0.0), JAM_DENSITY * area))
        self.N[0, k] = weight * count + (1 - weight) * self.N[0, k]
        self.camera[zone_id] = {"count": round(count), "t": self.t, "source": source, "motion": motion or {}}

    def calibrate_edge(self, edge_id, capacity):
        """Use a measured saturated flow (people/min) as the path's capacity."""
        if edge_id not in self.venue.edge_index:
            raise ValueError(f"unknown path '{edge_id}'")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        e = self.venue.edge(edge_id)
        e.cap = float(capacity)
        self.calibrated[edge_id] = round(float(capacity), 1)
        self.log.append(f"Calibrated {e.label or e.id}: capacity {capacity:.0f} people/min (measured)")

    # ---- views
    def zones_now(self, previous=None):
        out = []
        for z in self.venue.zones:
            count = float(self.N[0, self.venue.zone_index[z.id]])
            dens = count / z.area
            cam = self.camera.get(z.id)
            out.append({"id": z.id, "name": z.name, "area": z.area, "count": round(count),
                        "density": round(dens, 2), "level": density_level(dens),
                        "source": "camera" if cam and self.t - cam["t"] <= 3 else "model",
                        "trend": round(dens - previous.get(z.id, dens), 2) if previous else 0.0})
        return out

    def analyse(self, runs=RUNS):
        # Only the current phase is used: a real control room cannot know a future announcement.
        dens = forecast(self.venue, self.N[0], self.mods, self.phase, self.inflow_path(), self.t, runs=runs)
        summary = summarise(self.venue, dens)
        return summary, risk_score(summary)

    def gate_view(self):
        if not self.gate:
            return None
        demand = self.demand_forecast()
        out = queue_radar(self.queue, demand, self.gate["lanes"], self.gate["per_lane"],
                          self.mods.entry.get(self.gate["zone"], 1.0))
        out["demand_forecast"] = np.round(demand, 1).tolist()
        out["arrivals"] = [{"t": round(t - self.t, 1), "demand": round(d, 1), "admitted": round(a, 1)}
                           for t, d, a in self.arrival_log if t > self.t - 20 and t == int(t)]
        out["capacity"] = round(self.gate_capacity(), 1)
        out["throttle"] = self.mods.entry.get(self.gate["zone"], 1.0)
        out["backend"] = self.forecaster.backend
        return out

    def edges_now(self):
        out = []
        for k, e in enumerate(self.venue.edges):
            cap = e.cap * self.mods.cap[k]
            out.append({"id": e.id, "src": e.src, "dst": e.dst, "label": e.label,
                        "flow": round(float(self.flows[k]), 1), "cap": round(cap, 1),
                        "active": e.active(self.phase), "closed": bool(cap == 0), "reserve": e.reserve,
                        "calibrated": e.id in self.calibrated,
                        "util": round(float(self.flows[k]) / cap, 2) if cap else 0.0})
        return out
