"""Early-warning study: does forecasting give staff more time than a normal density alarm?

For many randomised episodes (different crowd sizes, demand levels, announcement times, venues):

* **event**: the first minute any zone reaches critical density (5 people/m2);
* **reactive alarm**: a conventional CCTV density alarm that fires at 4 people/m2;
* **CrowdSense warning**: fires when the forecast chance of reaching critical density in the next
  15 minutes is 50% or more (or a measured precursor is severe).

It reports, for each method, how many crush events were warned about in advance, the mean warning
time and false alarms (warnings in episodes that never became critical). Then every episode is
replayed with the top recommended action applied at the moment of the warning, to measure how many
crush events the advice prevents in the model.

These are results on the crowd model, not on real events (see README, limitations).
"""
import copy
import json
from pathlib import Path

import numpy as np

from .engine import Simulation, recommend, apply_action, overall_status, precursors
from .venue import CRITICAL_DENSITY, SCENARIOS

REACTIVE_DENSITY = 4.0
WARN_PROB = 0.5
MINUTES = 32
RUNS = 120
OUT = Path(__file__).resolve().parent.parent / "models" / "early_warning.json"


def make_episode(rng, forecaster):
    key = rng.choice(list(SCENARIOS))
    sim = Simulation(key, forecaster)
    spec = copy.deepcopy(SCENARIOS[key])
    shift = float(rng.uniform(-3, 4))
    spec["phases"] = [(max(0.0, t + shift) if i else 0.0, p) for i, (t, p) in enumerate(spec["phases"])]
    spec["events"] = [(max(0.0, t + shift), k, x) for t, k, x in spec["events"]]
    if "demand" in spec:
        spec["demand"]["seed"] = int(rng.integers(0, 10_000))
    sim.spec = spec
    if "demand" in spec:                                    # rebuild the day with the new seed
        from .demand import simulate_day
        r = np.random.default_rng(spec["demand"]["seed"])
        sim.day, sim.schedule = simulate_day(r, spec["demand"]["event"], spec["demand"]["special"])
    sim.N *= float(rng.uniform(0.6, 1.2))
    sim.surge = float(rng.uniform(0.7, 1.25))
    return key, sim


def run_episode(sim, intervene=False, runs=RUNS):
    """Returns event minute, reactive alarm minute, system warning minute, peak density, actions."""
    event = reactive = warning = None
    peak, actions = 0.0, []
    for minute in range(MINUTES + 1):
        zones = sim.zones_now()
        dmax = max(z["density"] for z in zones)
        peak = max(peak, dmax)
        if event is None and dmax >= CRITICAL_DENSITY:
            event = minute
        if reactive is None and dmax >= REACTIVE_DENSITY:
            reactive = minute
        if warning is None or (intervene and len(actions) < 2 and minute - warning >= 3):
            summary, score = sim.analyse(runs=runs)
            pre = precursors(sim.venue, zones, sim.flows, sim.mods, sim.camera)
            prob = max(s["prob_critical"] for s in summary.values())
            fires = prob >= WARN_PROB or any(p["severity"] == "high" for p in pre)
            if warning is None and fires:
                warning = minute
            if intervene and fires and warning is not None:
                recs = recommend(sim, score, top=1, runs=runs)
                if recs:
                    actions.append(apply_action(sim.venue, sim.mods, recs[0]))
        sim.step(1)
    return {"event": event, "reactive": reactive, "warning": warning, "peak": round(peak, 2), "actions": actions}


def study(episodes=60, seed=3, forecaster=None, save=True, out=OUT):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(episodes):
        ep_seed = int(rng.integers(0, 1_000_000))
        key, sim = make_episode(np.random.default_rng(ep_seed), forecaster)
        base = run_episode(sim)
        _, twin = make_episode(np.random.default_rng(ep_seed), forecaster)
        helped = run_episode(twin, intervene=True)
        rows.append({"scenario": key, **base, "with_action": helped})

    def policy(name):
        events = [r for r in rows if r["event"] is not None]
        early = [r for r in events if r[name] is not None and r[name] < r["event"]]
        leads = [r["event"] - r[name] for r in early]
        false = [r for r in rows if r["event"] is None and r[name] is not None]
        return {"events": len(events), "warned_early": len(early),
                "early_rate": round(len(early) / len(events), 3) if events else None,
                "mean_lead_min": round(float(np.mean(leads)), 1) if leads else 0.0,
                "median_lead_min": round(float(np.median(leads)), 1) if leads else 0.0,
                "false_alarm_episodes": len(false),
                "safe_episodes": sum(1 for r in rows if r["event"] is None)}

    crush = [r for r in rows if r["event"] is not None]
    prevented = [r for r in crush if r["with_action"]["event"] is None]
    result = {
        "episodes": episodes, "minutes": MINUTES, "reactive_density": REACTIVE_DENSITY, "warn_prob": WARN_PROB,
        "policies": {"reactive_alarm": policy("reactive"), "crowdsense": policy("warning")},
        "intervention": {
            "crush_episodes": len(crush), "prevented": len(prevented),
            "prevented_rate": round(len(prevented) / len(crush), 3) if crush else None,
            "mean_peak_without": round(float(np.mean([r["peak"] for r in crush])), 2) if crush else None,
            "mean_peak_with": round(float(np.mean([r["with_action"]["peak"] for r in crush])), 2) if crush else None,
        },
        "by_scenario": {k: sum(1 for r in rows if r["scenario"] == k) for k in SCENARIOS},
        "note": "Results on the crowd model with randomised episodes, not on real events.",
    }
    if save:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
