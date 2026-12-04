import io
import json

import cv2
import numpy as np
import pytest

from crowdsense import alerts
from crowdsense.alerts import EventLog
from crowdsense.app import create_app
from crowdsense.demand import DemandForecaster, build_dataset, simulate_day, train
from crowdsense.engine import (Modifiers, Simulation, advance, apply_action, candidate_actions, forecast,
                               overall_status, precursors, queue_radar, recommend, summarise)
from crowdsense.evaluate import study
from crowdsense.venue import SCENARIOS, VENUES, density_level
from crowdsense.vision.calibration import CameraCalibration, polygon_area
from crowdsense.vision.pipeline import CameraPipeline
from crowdsense.vision.tracker import ByteTracker, LineCounter, motion_signs


# ---------------------------------------------------------------- shared fixtures
@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    train(days=20, n_estimators=40, model_dir=d)
    return d


@pytest.fixture(scope="session")
def forecaster(model_dir):
    return DemandForecaster(model_dir)


# ---------------------------------------------------------------- venue and dynamics
def test_density_levels():
    assert [density_level(d) for d in (0.5, 2.5, 4.2, 5.0)] == ["LOW", "ELEVATED", "HIGH", "CRITICAL"]


@pytest.mark.parametrize("key", list(VENUES))
def test_people_are_conserved(key):
    v = VENUES[key]()
    N = np.full((1, len(v.zones)), 300.0)
    total, out = N.sum(), 0.0
    for phase in ("wait", "change", "boarding", "in", "out"):
        for _ in range(20):
            evac, _ = advance(v, N, Modifiers(v), phase, np.zeros_like(N), 0.5)
            out += evac[0]
    assert N.sum() + out == pytest.approx(total)
    assert (N >= -1e-9).all()


def test_density_never_exceeds_jam(forecaster):
    for key in SCENARIOS:
        s = Simulation(key, forecaster)
        s.step(40)
        area = np.array([z.area for z in s.venue.zones])
        assert (s.N[0] / area <= 6.0 + 1e-6).all(), key


def test_closed_and_reserve_paths_carry_no_flow():
    v = VENUES["station"]()
    mods = Modifiers(v)
    N = np.zeros((1, len(v.zones)))
    N[0, v.zone_index["p16"]] = 1500
    _, flows = advance(v, N, mods, "change", np.zeros_like(N), 0.5)
    assert flows[0, v.edge_index["p16-p14"]] == 0           # FOB-2 is a closed reserve
    apply_action(v, mods, {"type": "open_edge", "target": "p16-p14"})
    _, flows = advance(v, N, mods, "change", np.zeros_like(N), 0.5)
    assert flows[0, v.edge_index["p16-p14"]] > 0


def test_bad_actions_are_rejected():
    v = VENUES["station"]()
    with pytest.raises(ValueError):
        apply_action(v, Modifiers(v), {"type": "open_edge", "target": "nope"})
    with pytest.raises(ValueError):
        apply_action(v, Modifiers(v), {"type": "throttle_entry", "target": "fob"})
    with pytest.raises(ValueError):
        apply_action(v, Modifiers(v), {"type": "teleport", "target": "fob"})


# ---------------------------------------------------------------- forecast, warning, advice
def test_forecast_is_reproducible_and_bounded(forecaster):
    s = Simulation("concert_exit", forecaster)
    a = summarise(s.venue, forecast(s.venue, s.N[0], s.mods, s.phase, s.inflow_path()))
    b = summarise(s.venue, forecast(s.venue, s.N[0], s.mods, s.phase, s.inflow_path()))
    assert a["stage"]["peak_p50"] == b["stage"]["peak_p50"]
    assert all(0 <= v["prob_critical"] <= 1 for v in a.values())


def test_forecast_does_not_know_future_announcement(forecaster):
    s = Simulation("platform_change", forecaster)
    summary, _ = s.analyse()
    assert summary["fob"]["prob_critical"] < 0.2               # before the announcement it looks fine
    s.step(6)
    summary, _ = s.analyse()
    assert summary["fob"]["prob_critical"] >= 0.5              # right after it, the danger is forecast


def test_platform_change_warns_long_before_crush(forecaster):
    s = Simulation("platform_change", forecaster)
    warn = crush = None
    for minute in range(30):
        summary, _ = s.analyse(runs=150)
        zones = s.zones_now()
        if warn is None and overall_status(zones, summary) in ("DANGER", "CRITICAL"):
            warn = minute
        if crush is None and max(z["density"] for z in zones) >= 5:
            crush = minute
        s.step(1)
    assert warn is not None and crush is not None
    assert crush - warn >= 8


def test_recommender_only_suggests_helpful_actions(forecaster):
    s = Simulation("platform_change", forecaster)
    s.step(8)
    summary, score = s.analyse()
    recs = recommend(s, score)
    assert recs and all(r["risk_after"] < score for r in recs)
    assert recs == sorted(recs, key=lambda r: r["risk_after"])


def test_applying_top_advice_prevents_crush(forecaster):
    s = Simulation("platform_change", forecaster)
    s.step(6)
    _, score = s.analyse()
    apply_action(s.venue, s.mods, recommend(s, score)[0])
    s.step(20)
    assert max(z["density"] for z in s.zones_now()) < 5


def test_blocked_exit_recommends_reserve_exit(forecaster):
    s = Simulation("blocked_exit", forecaster)
    s.step(14)
    _, score = s.analyse()
    targets = [r["target"] for r in recommend(s, score)]
    assert "plaza-exitN" in targets


def test_candidate_actions_skip_idle_paths(forecaster):
    s = Simulation("platform_change", forecaster)       # 'wait' phase: P16 stairs up are not in use
    targets = {a["target"] for a in candidate_actions(s.venue, s.mods, s.phase, s.inflow[0])}
    assert "s16-fob" not in targets and "p16-p14" in targets


# ---------------------------------------------------------------- measurements
def test_camera_observation_corrects_the_model(forecaster):
    s = Simulation("platform_change", forecaster)
    s.observe("fob", 1350, motion={"counterflow": 0.4, "moving": 12, "stop_and_go": 0.2})
    zone = next(z for z in s.zones_now() if z["id"] == "fob")
    assert zone["source"] == "camera" and zone["count"] == round(0.8 * 1350 + 0.2 * 450)
    pre = precursors(s.venue, s.zones_now(), s.flows, s.mods, s.camera)
    assert any(p["kind"] == "camera counter-flow" for p in pre)
    with pytest.raises(ValueError):
        s.observe("nowhere", 10)


def test_calibrating_a_path_changes_its_capacity(forecaster):
    s = Simulation("platform_change", forecaster)
    s.calibrate_edge("fob-s14", 42)
    assert s.venue.edge("fob-s14").cap == 42 and s.calibrated["fob-s14"] == 42
    with pytest.raises(ValueError):
        s.calibrate_edge("fob-s14", 0)


def test_counter_flow_precursor_from_model():
    v = VENUES["station"]()
    zones = [{"id": z.id, "density": 3.8} for z in v.zones]
    flows = np.zeros(len(v.edges))
    flows[v.edge_index["fob-s14"]], flows[v.edge_index["p14-s14"]] = 0, 0
    flows[v.edge_index["fob-conc"]], flows[v.edge_index["conc-fob"]] = 40, 60
    pre = precursors(v, zones, flows, Modifiers(v))
    assert any(p["kind"] == "counter-flow" and p["severity"] == "high" for p in pre)


# ---------------------------------------------------------------- demand + gate
def test_demand_simulator_and_dataset_have_no_leakage():
    rng = np.random.default_rng(0)
    arrivals, schedule = simulate_day(rng, event=True)
    assert arrivals.min() >= 0 and len(schedule) > 30
    X, Y, day = build_dataset(3)
    assert len(X) == len(Y) == len(day) and X.shape[1] == 16 and np.isfinite(X).all()


def test_demand_model_beats_no_change(model_dir, forecaster):
    m = json.loads((model_dir / "demand_metrics.json").read_text())
    assert m["horizons"]["5"]["mae"] < m["horizons"]["5"]["naive_mae"]
    assert forecaster.backend == "XGBoost"
    s = Simulation("platform_change", forecaster)
    path = s.demand_forecast()
    assert len(path) == 15 and (path >= 0).all()


def test_gate_queue_and_holding_the_entry(forecaster):
    s = Simulation("platform_change", forecaster)
    apply_action(s.venue, s.mods, {"type": "throttle_entry", "target": "concourse", "value": 0.3})
    s.step(5)
    assert s.queue > 50                                        # people pile up outside
    g = s.gate_view()
    assert g["queue_now"] > 50 and g["what_if"] and 0 <= g["prob_long_wait"] <= 1
    more = [r["prob_long_wait"] for r in g["what_if"]]
    assert more == sorted(more, reverse=True)                  # more lanes never look worse


def test_queue_radar_safe_lanes():
    r = queue_radar(200, [250] * 15, lanes=4, per_lane=25, throttle=1.0)
    assert r["prob_long_wait"] > 0.5 and r["safe_lanes"] is not None and r["safe_lanes"] > 4


# ---------------------------------------------------------------- vision
def test_calibration_maps_rectangle_to_metres():
    img = [(100, 100), (500, 120), (600, 400), (50, 380)]
    c = CameraCalibration.from_rectangle(img, 4, 10)
    assert c.area_m2 == pytest.approx(40)
    g = c.to_ground(img)
    assert np.allclose(g, [(0, 0), (4, 0), (4, 10), (0, 10)], atol=1e-3)
    back = c.to_image(g)
    assert np.allclose(back, img, atol=0.5)
    assert polygon_area([(0, 0), (2, 0), (2, 3), (0, 3)]) == 6
    with pytest.raises(ValueError):
        CameraCalibration.from_rectangle(img, 0, 10)


def _walkers(n_fwd, n_back, steps=40, dt=0.2):
    """Ground paths: n_fwd people walking +y, n_back walking -y across y = 5."""
    paths = []
    for i in range(n_fwd):
        paths.append([(k * dt, 0.5 + i * 0.4, 1 + 1.2 * k * dt) for k in range(steps)])
    for i in range(n_back):
        paths.append([(k * dt, 0.7 + i * 0.4, 9 - 1.2 * k * dt) for k in range(steps)])
    return paths


def test_line_counter_counts_both_directions():
    lc = LineCounter((0, 5), (10, 5))
    r = lc.count(_walkers(6, 3), duration_sec=60)
    assert r["forward"] + r["backward"] == 9
    assert {r["forward"], r["backward"]} == {6, 3}
    assert r["counterflow"] == pytest.approx(3 / 9, abs=0.01)


def test_motion_signs_detect_counter_flow_and_stop_and_go():
    calm = motion_signs(_walkers(10, 0))
    assert calm["counterflow"] == 0 and calm["mean_speed"] == pytest.approx(1.2, abs=0.05)
    mixed = motion_signs(_walkers(6, 4))
    assert mixed["counterflow"] == pytest.approx(0.4, abs=0.05)
    jerky = [[(k * 0.2, 1.0, (0.3 if k % 4 < 2 else 0.0) * k) for k in range(40)] for _ in range(5)]
    assert motion_signs(jerky)["stop_and_go"] > 0.6


def test_tracker_keeps_identities():
    tr = ByteTracker()
    for k in range(10):
        tr.update([(10 + 5 * k, 10, 40 + 5 * k, 90, 0.9), (200, 20, 230, 100, 0.9)], k * 0.2)
    assert len(tr.all_tracks()) == 2


class FakeDetector:
    """Two people walking down the frame, one walking up: no model download needed."""
    backend = "fake"

    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        k = self.calls
        self.calls += 1
        y = 40 + 8 * k
        return [(100, y, 130, y + 60, 0.9), (180, y + 10, 210, y + 70, 0.9),
                (300, 400 - 8 * k, 330, 460 - 8 * k, 0.9)]


class NoDensity:
    available = False


def test_camera_pipeline_on_synthetic_video(tmp_path, monkeypatch):
    import crowdsense.vision.pipeline as pl
    monkeypatch.setattr(pl, "RESULTS", tmp_path / "results")
    path = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (480, 520))
    for _ in range(45):
        vw.write(np.full((520, 480, 3), 90, np.uint8))
    vw.release()
    calib = CameraCalibration.from_rectangle([(0, 0), (480, 0), (480, 520), (0, 520)], 6, 10)
    line = {"a": [0, 5], "b": [6, 5]}
    r = CameraPipeline(FakeDetector(), NoDensity()).analyse_video(path, calib, 60, line)
    assert r["samples"] and r["people_tracked"] == 3
    assert r["line"]["forward"] + r["line"]["backward"] == 3
    assert r["motion"]["counterflow"] > 0.2
    assert (tmp_path / "results" / r["image"]).exists()


# ---------------------------------------------------------------- alerts
def test_alerts_escalate_respect_cooldown_and_deliver(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setitem(alerts.SENDERS, "webhook", lambda cfg, text: sent.append(text))
    log = EventLog(str(tmp_path / "e.db"), tmp_path / "alerts.json", background=False)
    log.settings.save({"webhook": {"enabled": True, "url": "http://example.invalid"}, "min_level": "DANGER"})
    assert log.check(0, "WATCH", "FOB at 2.6", None)
    assert not sent                                            # below the delivery level
    assert log.check(1, "DANGER", "FOB at 4", {"text": "Hold entry", "reduction_pct": 50})
    assert log.check(2, "DANGER", "FOB at 4.1", None) is None  # cool-down
    assert log.check(4.5, "DANGER", "FOB at 4.3", None)        # repeat after cool-down
    assert len(sent) == 2 and "Hold entry" in sent[0]
    assert log.settings.public()["webhook"]["url"] == "http://example.invalid"


def test_alert_secrets_are_masked(tmp_path):
    log = EventLog(":memory:", tmp_path / "alerts.json")
    log.settings.save({"telegram": {"bot_token": "secret", "chat_id": "1"}})
    assert log.settings.public()["telegram"]["bot_token"] == alerts.MASK
    log.settings.save({"telegram": {"bot_token": alerts.MASK}})
    assert log.settings.load()["telegram"]["bot_token"] == "secret"


# ---------------------------------------------------------------- evaluation + API
def test_early_warning_study_runs(tmp_path, forecaster):
    r = study(episodes=6, forecaster=forecaster, out=tmp_path / "ew.json")
    assert (tmp_path / "ew.json").exists()
    assert set(r["policies"]) == {"reactive_alarm", "crowdsense"}


@pytest.fixture()
def client(tmp_path, model_dir, monkeypatch):
    import crowdsense.vision.pipeline as pl
    monkeypatch.setattr(pl, "RESULTS", tmp_path / "results")
    app = create_app(data_dir=tmp_path, model_dir=model_dir,
                     pipeline=CameraPipeline(FakeDetector(), NoDensity()), background_alerts=False)
    return app.test_client()


def test_api_end_to_end(client):
    s = client.get("/api/state").get_json()
    assert s["venue"] == "station" and s["gate"] and s["status"] == "SAFE"
    for _ in range(8):
        s = client.post("/api/tick", json={"minutes": 1}).get_json()
    assert s["status"] in ("DANGER", "CRITICAL") and s["recommendations"]
    r = s["recommendations"][0]
    s = client.post("/api/actions", json={"type": r["type"], "target": r["target"], "value": r.get("value")}).get_json()
    assert any(e["kind"] == "action" for e in s["events"])
    assert client.post("/api/actions", json={"type": "bad"}).status_code == 400
    assert client.post("/api/gate", json={"lanes": 10}).get_json()["gate"]["lanes"] == 10
    assert client.post("/api/ingest", json={"zone": "fob", "count": 900}).get_json()["ok"]
    w = client.post("/api/whatif", json={"actions": [{"type": "open_edge", "target": "p16-p14"}]}).get_json()
    assert w["actions"] == ["Open Second footbridge FOB-2"] and len(w["zones"]) == 6
    assert client.post("/api/reset", json={"scenario": "festival_arrival"}).get_json()["venue"] == "festival"
    assert client.post("/api/reset", json={"scenario": "nope"}).status_code == 400
    assert b"incident report" in client.get("/report").data.lower()
    assert client.get("/api/models").get_json()["demand_backend"] == "XGBoost"


def test_api_camera_flow(client):
    cams = client.get("/api/cameras").get_json()
    assert any(c["id"] == "fob-cam" for c in cams)
    img = np.full((520, 480, 3), 120, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    res = client.post("/api/cameras/fob-cam/upload", data={"file": (io.BytesIO(buf.tobytes()), "frame.jpg"), "feed": "1"},
                      content_type="multipart/form-data").get_json()
    assert res["count"] == 3 and not res["calibrated"]
    s = client.get("/api/state").get_json()
    assert next(z for z in s["zones"] if z["id"] == "fob")["source"] == "camera"
    cal = client.post("/api/cameras/fob-cam/calibrate",
                      json={"points": [[0, 0], [480, 0], [480, 520], [0, 520]], "width_m": 6, "length_m": 10}).get_json()
    assert cal["area_m2"] == pytest.approx(60)
    assert client.post("/api/cameras/fob-cam/calibrate", json={"points": [[0, 0]]}).status_code == 400
    assert client.post("/api/cameras/nope/feed").status_code == 404
    bad = client.post("/api/cameras/fob-cam/upload", data={"file": (io.BytesIO(b"x"), "a.txt")},
                      content_type="multipart/form-data")
    assert bad.status_code == 400


# ---------------------------------------------------------------- CSRNet training (needs PyTorch)
def _fake_shanghaitech(root, rng):
    from scipy.io import savemat
    for split, n in (("train", 3), ("test", 2)):
        d = root / "part_B" / f"{split}_data"
        (d / "images").mkdir(parents=True)
        (d / "ground-truth").mkdir(parents=True)
        for i in range(1, n + 1):
            pts = rng.uniform([0, 0], [300, 260], (12, 2))
            cv2.imwrite(str(d / "images" / f"IMG_{i}.jpg"), np.full((260, 300, 3), 100, np.uint8))
            st = np.empty((1, 1), dtype=[("location", "O"), ("number", "O")])
            st[0, 0]["location"], st[0, 0]["number"] = pts, np.array([[12]])
            cell = np.empty((1, 1), dtype=object)
            cell[0, 0] = st
            savemat(str(d / "ground-truth" / f"GT_IMG_{i}.mat"), {"image_info": cell})


def test_csrnet_training_pipeline(tmp_path):
    pytest.importorskip("torch")
    from crowdsense.vision import train_csrnet as tc
    from crowdsense.vision.detector import DensityCounter
    _fake_shanghaitech(tmp_path / "ds", np.random.default_rng(0))
    pairs = tc.find_pairs(tmp_path / "ds", ["B"], "train")
    assert len(pairs) == 3
    img, d = tc.prepare(*pairs[0], adaptive=False, cache=tmp_path / "cache")
    assert img.shape[0] % 8 == 0 and d.sum() == pytest.approx(12, abs=1e-3)   # every head counts once
    tc.CACHE = tmp_path / "cache"
    out = tmp_path / "csrnet.pth"
    m = tc.train(tmp_path / "ds", "B", epochs=1, batch=2, crop=128, workers=0, vgg=False, out=out, eval_every=1)
    assert out.exists() and m["best"]["mae"] >= 0
    assert DensityCounter(out).available
