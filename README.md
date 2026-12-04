# CrowdSense

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-detection%20%2B%20tracking-00FFFF)
![XGBoost](https://img.shields.io/badge/XGBoost-arrival%20forecast-EB5B29)
![NumPy](https://img.shields.io/badge/NumPy-Monte%20Carlo-013243?logo=numpy&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-dashboard-000000?logo=flask)
![License](https://img.shields.io/badge/license-MIT-green)

**AI early warning for crowd crush at railway stations, temples and events.** CrowdSense reads CCTV
footage, turns it into real people per square metre, forecasts every zone 15 minutes ahead, and tells
the control room the single action that prevents a crush, while there is still time to act.

![Dashboard: a platform change sends the footbridge into DANGER 13 minutes before it becomes critical](docs/dashboard.png)

## The problem

India had eight major stampedes in 2025 that together killed more than 100 people: Tirupati (January),
the Maha Kumbh (January), **New Delhi railway station (15 February, 18 dead, on the footbridge to
platforms 14 and 15 after a special-train announcement)**, Goa's Shirgao temple, the RCB celebration
at Chinnaswamy Stadium (June, 11 dead), Puri, Haridwar and Srikakulam.

They follow one pattern: **a trigger (an announcement, a gate opening, a celebrity arriving) sends
demand past the capacity of one narrow point (a footbridge, a stair, a gate), and density climbs for
several minutes before anyone is hurt.** CCTV shows the crowd *now*. A conventional density alarm
fires when the crowd is *already* dangerous. CrowdSense uses those minutes.

## How it works

```mermaid
flowchart LR
    A[CCTV / video<br/>turnstile counts] --> B[YOLOv8 + tracking<br/>ground-plane calibration]
    B --> C[People per m²<br/>flows, counter-flow,<br/>stop-and-go]
    C --> D[Venue model<br/>zones, stairs, exits]
    E[XGBoost<br/>arrival forecast<br/>train schedule] --> D
    D --> F[300 Monte Carlo futures<br/>15 min ahead]
    F --> G[Risk per zone<br/>chance, time to critical]
    G --> H[Action recommender<br/>every action, same futures]
    H --> I[Dashboard, SMS / Telegram<br/>to stewards, audit log]
```

| Layer | What it does | Code |
|---|---|---|
| **1. Sensing** | YOLOv8 finds people; a ByteTrack-style tracker follows them. The camera is calibrated once by clicking a floor rectangle of known size, so feet positions become metres and counts become **real people per m²**. A counting line measures **real flow** on a stair or gate, and track motion reveals **counter-flow** and **stop-and-go waves**. For very dense crowds a **CSRNet density map** can replace detection. | [`vision/`](crowdsense/vision) |
| **2. Venue model** | Zones (concourse, footbridge, stairs, platforms) joined by paths with capacities. Paths slow down as the next zone fills; nobody moves at 6 people/m². Camera counts correct the model (data assimilation) and measured flows recalibrate path capacities. | [`venue.py`](crowdsense/venue.py), [`engine.py`](crowdsense/engine.py) |
| **3. Demand** | XGBoost forecasts arrivals for the next 15 minutes from recent arrivals **and the train schedule** (people due to travel). Arrivals pass through an **entry-gate queue model** with screening lanes. | [`demand.py`](crowdsense/demand.py) |
| **4. Forecast** | The live state is copied 300 times with random variation in arrivals and path capacity, and each copy is run 15 minutes ahead. Per zone: **chance of critical density** (5 people/m²), **time to critical** (median and 10-90% range) and an uncertainty band. The forecast only knows the *current* situation: it cannot see a future announcement, just like a real control room. | [`engine.py`](crowdsense/engine.py) |
| **5. Decision** | Every possible action (hold people at a cordon or by PA announcement, deploy stewards for one-way flow, open the reserve footbridge, hold the entry gate) is tried on the *same* 300 futures and ranked by how much it cuts the risk. | [`engine.py`](crowdsense/engine.py) |
| **6. Response** | Escalating alerts with the action to take, sent to stewards by SMS, Telegram, email or webhook; full audit log; printable incident report. | [`alerts.py`](crowdsense/alerts.py) |

## Results

### Early-warning study ([`evaluate.py`](crowdsense/evaluate.py))

60 randomised episodes across all five scenarios (crowd size ±40%, demand ±30%, announcement time
shifted). A conventional CCTV **density alarm** fires at 4 people/m²; **CrowdSense** warns when the
forecast chance of critical density in 15 minutes reaches 50%.

| | Density alarm (4/m²) | **CrowdSense** |
|---|:---:|:---:|
| Crushes warned in advance | 18 / 20 | **18 / 20** |
| Mean warning time before critical density | 6.5 min | **11.1 min** |
| False alarms (in 40 episodes that stayed safe) | 11 | **4** |

Replaying every episode with the top recommendation applied at the moment of the warning
**prevented 18 of 20 crushes** in the model (mean peak density 5.42 → 4.37 people/m²).

### Arrival forecast ([`demand.py`](crowdsense/demand.py))

On 30 unseen simulated days, error in people per minute:

| Horizon | XGBoost | "No change" guess | Improvement |
|---|:---:|:---:|:---:|
| next 1-5 min | 4.7 | 7.2 | 35% |
| 6-10 min | 6.2 | 10.5 | 40% |
| 11-15 min | 7.6 | 11.7 | 36% |

Numbers are regenerated by `python -m crowdsense.demand` and `python -m crowdsense.evaluate` and shown
live on the dashboard. **They are results on the crowd model and simulated arrivals, not on real
events**: see the limitations.

## Scenarios

| Scenario | What happens | What CrowdSense does |
|---|---|---|
| **Station: last-minute platform change** (hero demo) | A packed special train is expected on P16. At minute 5 it is announced on P14: the P16 crowd climbs back onto the footbridge while new arrivals pour in. | DANGER at minute 5, critical density forecast in ~12 min. Top advice: *hold people at the concourse cordon*, which cuts modelled risk by about 80% and keeps the footbridge below critical. |
| **Station: busy evening** | An ordinary busy evening without a special train. | Stays SAFE: shows it does not cry wolf. |
| **Festival: arrival rush** | Gates open faster than the corridor can pass people. | Recommends holding back Gate A. |
| **Festival: concert ends** | The whole stage crowd squeezes through the corridor. | Recommends opening the reserve south exit. |
| **Festival: exit blocked** | The east exit is blocked during dispersal. | Recommends the reserve north exit. |

The station venue is *inspired by* the New Delhi footbridge incident; its sizes and capacities are
illustrative, not a reconstruction.

## Getting started

**Requirements:** Python 3.10+. No GPU needed.

```bash
cd crowdsense
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run.py                      # http://127.0.0.1:5000
```

On Windows just double-click **`start.bat`**. The first start trains the arrival model and runs the
early-warning study (about a minute, once). The YOLOv8n weights (~6 MB) download automatically the
first time you analyse footage; after that everything works offline.

**Optional dense-crowd counting:** train CSRNet on the ShanghaiTech dataset with
`python -m crowdsense.vision.train_csrnet` (step-by-step guide for a free Colab GPU:
[`docs/CSRNET_TRAINING.md`](docs/CSRNET_TRAINING.md)). The resulting `models/csrnet.pth` (65 MB) is picked
up automatically: zones above 2 people/m² then use the density map instead of the detector count.

## Using the dashboard

| Step | How |
|---|---|
| **Run a scenario** | Pick a scenario, press **Start**. **Crowd surge** adds 80% more arrivals. |
| **Act** | In *Recommended actions*, press **Apply** and watch the forecast react on the next tick. |
| **Gate trade-off** | *Arrivals and entry gate*: the XGBoost forecast against gate capacity, and how many screening lanes keep the outside wait short. Holding the entry protects the inside but grows the outside queue: the table shows the cost. |
| **Camera** | Choose a camera, upload a photo or a short video, keep *feed into live model* ticked, press **Analyse**. The zone switches to "📷 camera" data. |
| **Calibrate** | **Calibrate camera** → click the four corners of a floor rectangle you know (tiles, platform markings) → type its width and length → save → analyse again. Now you get real people per m², walking speed, counter-flow and the flow across the counting line. **Use measured flow as capacity** writes the measured flow into the venue model. |
| **Alerts** | **Alert channels**: enable Telegram / SMS / email / webhook and press **Send test message**. |
| **Report** | **Incident report** opens a printable timeline of alerts, actions and camera readings. |

## REST API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/state` | Zones, paths, forecast, status, warning signs, recommendations, gate, events |
| `POST` | `/api/tick` | Advance the simulation (`{"minutes": 1}`) |
| `POST` | `/api/reset` | Restart, optionally `{"scenario": "platform_change"}` |
| `POST` | `/api/surge` | Inject a crowd surge |
| `POST` | `/api/actions` | `open_edge`, `close_edge`, `boost_edge`, `restrict_edge` or `throttle_entry` |
| `POST` | `/api/whatif` | Compare actions against doing nothing without changing the live state |
| `POST` | `/api/gate` | Set the number of open screening lanes |
| `POST` | `/api/ingest` | External counters (turnstiles, Wi-Fi counts): `{"zone": "fob", "count": 900}` |
| `GET` | `/api/cameras` | Cameras of the current venue |
| `POST` | `/api/cameras/<id>/upload` | Analyse a photo or video (form field `file`, optional `feed=1`) |
| `POST` | `/api/cameras/<id>/calibrate` | `{"points": [[x,y]×4], "width_m": 4, "length_m": 10}` |
| `POST` | `/api/cameras/<id>/feed` | Push the last camera reading into the live model |
| `POST` | `/api/cameras/<id>/use-flow` | Use the measured line flow as path capacity |
| `GET/POST` | `/api/alerts/settings` | Alert channels (secrets masked) |
| `POST` | `/api/alerts/test` | Send a test message |
| `GET` | `/api/models` | Arrival-model accuracy and the early-warning study |
| `GET` | `/report` | Printable incident report |

## Project structure

```
crowdsense/
├── crowdsense/
│   ├── app.py              # Flask backend and REST API
│   ├── engine.py           # crowd flow, Monte Carlo forecast, recommender, gate queue, live simulation
│   ├── venue.py            # station and festival venues, scenarios
│   ├── demand.py           # arrival simulator and XGBoost forecaster
│   ├── evaluate.py         # early-warning study
│   ├── alerts.py           # escalation, SMS / Telegram / email / webhook, SQLite audit log
│   ├── vision/
│   │   ├── detector.py     # YOLOv8 (HOG fallback) + hybrid dense counting
│   │   ├── csrnet.py       # CSRNet density-map network (optional)
│   │   ├── train_csrnet.py # CSRNet training on ShanghaiTech
│   │   ├── calibration.py  # pixel → metre homography, zone area
│   │   ├── tracker.py      # ByteTrack-style tracker, line counter, counter-flow, stop-and-go
│   │   └── pipeline.py     # camera store and footage analysis
│   ├── templates/          # dashboard and incident report
│   └── static/             # dashboard, camera panel, 3D view (Three.js), Chart.js
├── tests/                  # pytest suite (31 tests)
├── docs/                   # expo guide, CSRNet training guide
├── models/                 # trained model and study results (generated)
├── data/                   # audit log, camera settings, analysed frames (generated)
├── run.py, start.bat
└── requirements.txt
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

31 tests cover: people are conserved and never exceed jam density; closed and reserve paths carry no
flow; the forecast is reproducible and **cannot see a future announcement**; the platform change is
warned at least 8 minutes before the crush; recommendations always lower the risk and the top one
prevents the crush; camera counts correct the model; calibration maps a floor rectangle to metres;
line counting, counter-flow and stop-and-go on synthetic tracks; the full camera pipeline on a
synthetic video; the gate queue; the CSRNet training pipeline; alert escalation, cool-down and secret masking; the API end to end.

## Limitations and next steps

- **Simulation-trained.** The crowd model's capacities and the arrival data are illustrative, not
  calibrated on real events. The early-warning numbers are results on the model. Next: calibrate on
  recorded footage of real events and report accuracy and warning time on those.
- **Dense crowds.** YOLO undercounts above roughly 2 people/m² because people hide each other. The
  CSRNet path and its training script exist; the model has to be trained once (see the guide).
- **Camera tests.** The vision pipeline is tested with synthetic tracks and video. It still has to be
  validated on real CCTV footage.
- **Alert channels** were tested with fakes; each needs your own credentials and one test message.
- CrowdSense is a **decision-support prototype, not a certified safety system**, and must never be
  the only safeguard at a real event.
- Next: multi-camera stitching, a venue editor (draw zones on a floor plan), mobile app for stewards,
  sign-in and roles.

## Credits

CrowdSense merges two earlier projects: **CrowdGuard** (venue model, Monte Carlo forecast, action
recommender, 3D view) and **AI Queue Collapse Predictor** (YOLOv8 detection, person tracking, XGBoost
forecasting, alert channels). The 3D view uses [Three.js](https://threejs.org) and the charts use
[Chart.js](https://www.chartjs.org) (both MIT, bundled). Person detection uses
[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0, installed separately).

**Team:** _add your names here_
