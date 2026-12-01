"""Flask app and JSON API. One live venue per server (a control-room demo, not multi-tenant)."""
import json
import os
import tempfile
import threading
from pathlib import Path

import cv2
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from .alerts import EventLog
from .demand import DemandForecaster, MODEL_DIR
from .engine import (Simulation, apply_action, forecast, overall_status, precursors, recommend, risk_score,
                     summarise)
from .venue import CRITICAL_DENSITY, SCENARIOS
from .vision.pipeline import CameraPipeline, CameraStore, RESULTS

BASE = Path(__file__).resolve().parent.parent
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def create_app(data_dir=None, model_dir=None, pipeline=None, background_alerts=True):
    data_dir = Path(data_dir or BASE / "data")
    model_dir = Path(model_dir or MODEL_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024
    forecaster = DemandForecaster(model_dir)
    sim = Simulation("platform_change", forecaster)
    log = EventLog(str(data_dir / "crowdsense.db"), data_dir / "alerts.json", background=background_alerts)
    cams = CameraStore(data_dir / "cameras.json")
    pipe = pipeline or CameraPipeline()
    lock = threading.Lock()
    memo = {"prev": None, "seen_log": 0, "last": {}}

    def state():
        zones = sim.zones_now(memo["prev"])
        summary, score = sim.analyse()
        pre = precursors(sim.venue, zones, sim.flows, sim.mods, sim.camera)
        status = overall_status(zones, summary, pre)
        recs = recommend(sim, score) if status != "SAFE" else []
        worst = max(zones, key=lambda z: (summary[z["id"]]["prob_critical"], z["density"]))
        worst_text = f"{worst['name']} at {worst['density']} people/m²"
        ttc = summary[worst["id"]]["time_to_critical"]
        if ttc:
            worst_text += f", critical in about {ttc['p50']:.0f} min ({summary[worst['id']]['prob_critical']:.0%} chance)"
        log.check(sim.t, status, worst_text, recs[0] if recs else None, sim.venue.name)
        for line in sim.log[memo["seen_log"]:]:
            log.add(sim.t, "event", line)
        memo["seen_log"] = len(sim.log)
        memo["prev"] = {z["id"]: z["density"] for z in zones}
        top = max(zones, key=lambda z: summary[z["id"]]["prob_critical"] * 10 + z["density"])
        if not sim.history or sim.history[-1]["t"] != sim.t:
            sim.history.append({"t": sim.t, "max_density": max(z["density"] for z in zones),
                                "focus": {z["id"]: z["density"] for z in zones}, "inside": round(float(sim.N.sum()))})
        sim.history = sim.history[-120:]
        for z in zones:
            z["forecast"] = {k: v for k, v in summary[z["id"]].items() if k != "fan"}
        clock = sim.clock_min
        return {
            "t": sim.t, "clock": f"{clock // 60 % 24:02d}:{clock % 60:02d}" if sim.spec.get("demand") else None,
            "phase": sim.phase, "scenario": sim.scenario_key, "venue": sim.venue.key, "status": status,
            "critical_density": CRITICAL_DENSITY, "zones": zones, "edges": sim.edges_now(),
            "focus": {"id": top["id"], "name": top["name"], "fan": summary[top["id"]]["fan"],
                      "history": [{"t": h["t"], "d": h["focus"].get(top["id"], 0)} for h in sim.history]},
            "recommendations": recs, "precursors": pre, "risk_score": round(score, 2),
            "gate": sim.gate_view(), "events": log.recent(30),
            "inside": round(float(sim.N.sum())), "evacuated": round(sim.evacuated), "surge_active": sim.surge > 1,
            "cameras": {zid: c for zid, c in sim.camera.items()}, "calibrated": sim.calibrated,
        }

    # ------------------------------------------------------------ pages
    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/report")
    def report():
        with lock:
            s = state()
        return render_template("report.html", s=s, venue=sim.venue, scenario=SCENARIOS[sim.scenario_key],
                               alerts=log.recent(200), study=_json(model_dir / "early_warning.json"),
                               demand=forecaster.metrics, peak=max((h["max_density"] for h in sim.history), default=0))

    @app.get("/results/<path:name>")
    def results(name):
        return send_from_directory(RESULTS, name)

    # ------------------------------------------------------------ simulation
    @app.get("/api/scenarios")
    def api_scenarios():
        return jsonify([{"key": k, "venue": v["venue"], "name": v["name"], "about": v["about"]}
                        for k, v in SCENARIOS.items()])

    @app.get("/api/venue")
    def api_venue():
        return jsonify(sim.venue.to_dict())

    @app.get("/api/state")
    def api_state():
        with lock:
            return jsonify(state())

    @app.post("/api/tick")
    def api_tick():
        with lock:
            minutes = float((request.get_json(silent=True) or {}).get("minutes", 1))
            sim.step(max(0.5, min(minutes, 10)))
            return jsonify(state())

    @app.post("/api/reset")
    def api_reset():
        with lock:
            key = (request.get_json(silent=True) or {}).get("scenario") or sim.scenario_key
            if key not in SCENARIOS:
                return jsonify(error=f"unknown scenario '{key}'"), 400
            sim.reset(key)
            log.clear()
            memo.update(prev=None, seen_log=0)
            return jsonify(state())

    @app.post("/api/surge")
    def api_surge():
        with lock:
            sim.inject_surge()
            return jsonify(state())

    @app.post("/api/actions")
    def api_actions():
        action = request.get_json(silent=True) or {}
        with lock:
            try:
                text = apply_action(sim.venue, sim.mods, action)
            except (ValueError, KeyError) as exc:
                return jsonify(error=str(exc)), 400
            log.add(sim.t, "action", f"Operator: {text}")
            return jsonify(state())

    @app.post("/api/whatif")
    def api_whatif():
        actions = (request.get_json(silent=True) or {}).get("actions", [])
        with lock:
            trial = sim.mods.copy()
            try:
                texts = [apply_action(sim.venue, trial, a) for a in actions]
            except (ValueError, KeyError) as exc:
                return jsonify(error=str(exc)), 400
            base = summarise(sim.venue, forecast(sim.venue, sim.N[0], sim.mods, sim.phase, sim.inflow_path(), sim.t))
            after = summarise(sim.venue, forecast(sim.venue, sim.N[0], trial, sim.phase, sim.inflow_path(trial), sim.t))
            return jsonify({"actions": texts, "risk_before": round(risk_score(base), 2),
                            "risk_after": round(risk_score(after), 2),
                            "zones": [{"id": z.id, "name": z.name, "before": base[z.id]["prob_critical"],
                                       "after": after[z.id]["prob_critical"]} for z in sim.venue.zones]})

    @app.post("/api/gate")
    def api_gate():
        """Change the number of open screening lanes at the entry gate."""
        lanes = int((request.get_json(silent=True) or {}).get("lanes", 0))
        with lock:
            if not sim.gate:
                return jsonify(error="this venue has no entry gate model"), 400
            if not 1 <= lanes <= 30:
                return jsonify(error="lanes must be between 1 and 30"), 400
            sim.gate["lanes"] = lanes
            log.add(sim.t, "action", f"Operator: {lanes} screening lanes open at the entry gate")
            return jsonify(state())

    @app.post("/api/ingest")
    def api_ingest():
        """External counters (turnstiles, Wi-Fi counts, another camera system): {"zone": id, "count": n}."""
        body = request.get_json(silent=True) or {}
        with lock:
            try:
                sim.observe(body.get("zone"), float(body.get("count")), source=body.get("source", "ingest"))
            except (TypeError, ValueError) as exc:
                return jsonify(error=str(exc)), 400
            return jsonify(ok=True, zone=body.get("zone"))

    @app.get("/api/events")
    def api_events():
        return jsonify(log.recent(200))

    @app.get("/api/models")
    def api_models():
        return jsonify({"demand": forecaster.metrics, "demand_backend": forecaster.backend,
                        "early_warning": _json(model_dir / "early_warning.json")})

    # ------------------------------------------------------------ cameras
    @app.get("/api/cameras")
    def api_cameras():
        return jsonify([c | {"last": memo["last"].get(c["id"])} for c in cams.public(sim.venue.key)])

    def _cam_or_404(cam_id):
        try:
            return cams.get(cam_id)
        except KeyError:
            abort(404, f"unknown camera '{cam_id}'")

    @app.post("/api/cameras/<cam_id>/upload")
    def api_cam_upload(cam_id):
        cam = _cam_or_404(cam_id)
        f = request.files.get("file")
        if not f or not f.filename:
            return jsonify(error="choose an image or video file"), 400
        ext = Path(f.filename).suffix.lower()
        if ext not in VIDEO_EXT | IMAGE_EXT:
            return jsonify(error=f"unsupported file type {ext}"), 400
        zone_area = next(z.area for z in sim.venue.zones if z.id == cam["zone"]) if cam["venue"] == sim.venue.key \
            else 100.0
        tmp = Path(tempfile.mkdtemp()) / f"upload{ext}"
        f.save(tmp)
        try:
            calib = cams.calibration(cam_id)
            if ext in IMAGE_EXT:
                result = pipe.analyse_image(cv2.imread(str(tmp)), calib, zone_area)
            else:
                result = pipe.analyse_video(tmp, calib, zone_area, cam.get("line"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        finally:
            tmp.unlink(missing_ok=True)
        result["calibrated"] = calib is not None
        memo["last"][cam_id] = result
        with lock:
            log.add(sim.t, "camera", f"{cam['name']}: {result['count']:.0f} people, "
                                     f"{result['density']:.2f}/m² ({result['method']})")
            if request.form.get("feed") == "1" and cam["venue"] == sim.venue.key:
                # the camera may see part of the zone: assume the measured density holds for the whole zone
                sim.observe(cam["zone"], result["density"] * zone_area, result.get("motion"))
        return jsonify(result)

    @app.post("/api/cameras/<cam_id>/feed")
    def api_cam_feed(cam_id):
        cam = _cam_or_404(cam_id)
        last = memo["last"].get(cam_id)
        if not last:
            return jsonify(error="analyse footage from this camera first"), 400
        if cam["venue"] != sim.venue.key:
            return jsonify(error="this camera belongs to another venue"), 400
        with lock:
            zone = sim.venue.zone(cam["zone"])
            sim.observe(cam["zone"], last["density"] * zone.area, last.get("motion"))
            log.add(sim.t, "camera", f"{cam['name']} fed into the live model: {zone.name} at "
                                     f"{last['density']:.2f} people/m²")
            return jsonify(state())

    @app.post("/api/cameras/<cam_id>/calibrate")
    def api_cam_calibrate(cam_id):
        _cam_or_404(cam_id)
        body = request.get_json(silent=True) or {}
        try:
            calib = cams.set_calibration(cam_id, body.get("points"), body.get("width_m"), body.get("length_m"))
        except (TypeError, ValueError) as exc:
            return jsonify(error=f"calibration failed: {exc}"), 400
        return jsonify(ok=True, area_m2=round(calib.area_m2, 1))

    @app.post("/api/cameras/<cam_id>/use-flow")
    def api_cam_use_flow(cam_id):
        cam = _cam_or_404(cam_id)
        line = (memo["last"].get(cam_id) or {}).get("line")
        if not line:
            return jsonify(error="analyse a calibrated video from this camera first"), 400
        done = []
        with lock:
            for direction, key in (("forward", "forward_per_min"), ("backward", "backward_per_min")):
                edge = (cam.get("line_edges") or {}).get(direction)
                if edge and line[key] >= 5 and cam["venue"] == sim.venue.key:
                    sim.calibrate_edge(edge, line[key])
                    done.append({"edge": edge, "capacity": line[key]})
            if not done:
                return jsonify(error="too few crossings to calibrate (need at least 5 people per minute)"), 400
            return jsonify(calibrated=done, state=state())

    # ------------------------------------------------------------ alerts
    @app.get("/api/alerts/settings")
    def api_alert_settings():
        return jsonify(log.settings.public())

    @app.post("/api/alerts/settings")
    def api_alert_save():
        return jsonify(log.settings.save(request.get_json(silent=True) or {}))

    @app.post("/api/alerts/test")
    def api_alert_test():
        res = log.deliver("CrowdSense test message: alerts are working.")
        return jsonify(results=res or {"none": "no channel enabled"})

    return app


def ensure_models(model_dir=MODEL_DIR):
    """Train the demand model and run the early-warning study once (about a minute)."""
    model_dir = Path(model_dir)
    if not (model_dir / "demand.joblib").exists():
        print("Training the arrival forecaster (XGBoost)...")
        from .demand import train
        train(model_dir=model_dir)
    if not (model_dir / "early_warning.json").exists():
        print("Running the early-warning study (60 simulated episodes)...")
        from .evaluate import study
        study(forecaster=DemandForecaster(model_dir), out=model_dir / "early_warning.json")
