"""Arrival forecasting for venue entrances (XGBoost).

The crowd model needs to know how many people will walk in over the next 15 minutes. A station
knows its train schedule and expected load (reservations, special trains), so the forecaster uses
the recent arrivals *and* the people due to travel soon.

No public minute-by-minute station footfall dataset exists, so the model is trained on simulated
days (``simulate_day``): an evening peak, regular trains every 15-25 minutes, rare event days with
special trains carrying thousands of pilgrims, and random bursts. Every arrival the system sees can
be logged so the same pipeline can be retrained on real gate-counter data.
"""
import json
from pathlib import Path

import numpy as np

HORIZONS = (5, 10, 15)          # forecast blocks: minutes 1-5, 6-10, 11-15
DAY_START, DAY_END = 5 * 60, 24 * 60
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
FEATURES = ["lag1", "lag2", "lag3", "lag5", "lag10", "lag15", "mean5", "mean15", "mean30", "slope",
            "sin_t", "cos_t", "due30", "due15", "mins_next", "event"]


# ---------------------------------------------------------------- simulator
def make_schedule(rng, event=False, special=()):
    """Departures [(minute_of_day, people travelling)]."""
    deps, m = [], DAY_START + 20
    while m < DAY_END:
        evening = np.exp(-0.5 * ((m - 19 * 60) / 120) ** 2)
        morning = np.exp(-0.5 * ((m - 9 * 60) / 90) ** 2)
        size = rng.uniform(250, 600) * (1 + 1.2 * evening + 0.8 * morning)
        deps.append((m, size))
        m += int(rng.integers(15, 26))
    if event:
        for _ in range(int(rng.integers(2, 5))):
            deps.append((int(rng.integers(DAY_START + 120, DAY_END - 30)), rng.uniform(1500, 3500)))
    deps.extend(special)
    return sorted(deps)


def simulate_day(rng, event=False, special=()):
    """Arrivals per minute (index = minute of day) and the schedule that drove them."""
    schedule = make_schedule(rng, event, special)
    rate = np.full(DAY_END + 60, 8.0)
    lead = np.arange(0, 60)
    for minute, size in schedule:                       # people arrive 5-45 min before their train
        mean_lead = rng.uniform(15, 28)
        weights = lead ** 2 * np.exp(-lead / (mean_lead / 3))
        weights /= weights.sum()
        for k, w in zip(lead, weights):
            if minute - k >= 0:
                rate[minute - k] += size * w
    for _ in range(int(rng.poisson(2))):                # bursts (a bus unloads, a rumour, ...)
        start = int(rng.integers(DAY_START, DAY_END - 10))
        rate[start:start + int(rng.integers(3, 9))] += rng.uniform(40, 120)
    rate *= rng.lognormal(0, 0.08)
    arrivals = rng.poisson(rate).astype(float)
    return arrivals, schedule


# ---------------------------------------------------------------- features
def due(schedule, t, window):
    return sum(size for m, size in schedule if t < m <= t + window)


def features_at(arrivals, schedule, t, event):
    """Feature vector using only data available at minute t (arrivals up to and including t)."""
    a = arrivals
    lag = lambda k: a[t - k + 1] if t - k + 1 >= 0 else 0.0
    mean = lambda k: float(np.mean(a[max(0, t - k + 1):t + 1]))
    nxt = [m for m, _ in schedule if m > t]
    return [lag(1), lag(2), lag(3), lag(5), lag(10), lag(15), mean(5), mean(15), mean(30),
            mean(5) - mean(15), np.sin(2 * np.pi * t / 1440), np.cos(2 * np.pi * t / 1440),
            due(schedule, t, 30) / 100, due(schedule, t, 15) / 100,
            min(nxt[0] - t, 60) if nxt else 60, float(event)]


def targets_at(arrivals, t):
    """Mean arrivals per minute in each forecast block after t."""
    out, prev = [], 0
    for h in HORIZONS:
        out.append(float(np.mean(arrivals[t + prev + 1:t + h + 1])))
        prev = h
    return out


def build_dataset(days, seed=0, event_share=0.15):
    rng = np.random.default_rng(seed)
    X, Y, day_id = [], [], []
    for d in range(days):
        event = rng.random() < event_share
        arrivals, schedule = simulate_day(rng, event)
        for t in range(DAY_START + 30, DAY_END - max(HORIZONS) - 1, 2):
            X.append(features_at(arrivals, schedule, t, event))
            Y.append(targets_at(arrivals, t))
            day_id.append(d)
    return np.array(X), np.array(Y), np.array(day_id)


# ---------------------------------------------------------------- model
def train(days=150, seed=0, n_estimators=250, save=True, model_dir=MODEL_DIR):
    """Train one XGBoost regressor per block; evaluate on unseen days against 'no change'."""
    from xgboost import XGBRegressor
    import joblib

    X, Y, day = build_dataset(days, seed)
    split = int(days * 0.8)
    train_m, test_m = day < split, day >= split
    models, metrics = [], {"days": days, "test_days": days - split, "horizons": {}}
    for k, h in enumerate(HORIZONS):
        m = XGBRegressor(n_estimators=n_estimators, max_depth=5, learning_rate=0.06, subsample=0.9,
                         colsample_bytree=0.9, n_jobs=2, verbosity=0)
        m.fit(X[train_m], Y[train_m, k])
        pred = m.predict(X[test_m])
        truth = Y[test_m, k]
        naive = X[test_m, FEATURES.index("mean5")]
        busy = truth > np.percentile(truth, 90)
        metrics["horizons"][str(h)] = {
            "mae": round(float(np.mean(np.abs(pred - truth))), 2),
            "naive_mae": round(float(np.mean(np.abs(naive - truth))), 2),
            "busy_mae": round(float(np.mean(np.abs(pred[busy] - truth[busy]))), 2),
            "busy_naive_mae": round(float(np.mean(np.abs(naive[busy] - truth[busy]))), 2),
            "r2": round(float(1 - np.sum((pred - truth) ** 2) / np.sum((truth - truth.mean()) ** 2)), 3),
        }
        models.append(m)
    if save:
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(models, model_dir / "demand.joblib")
        (model_dir / "demand_metrics.json").write_text(json.dumps(metrics, indent=2))
    return models, metrics


class DemandForecaster:
    """Per-minute arrival forecast for the next 15 minutes. Falls back to 'no change' without a model."""

    def __init__(self, model_dir=MODEL_DIR):
        self.models, self.metrics = None, None
        path = Path(model_dir) / "demand.joblib"
        if path.exists():
            try:
                import joblib
                self.models = joblib.load(path)
                self.metrics = json.loads((Path(model_dir) / "demand_metrics.json").read_text())
            except Exception as exc:                     # a broken model file must not stop the dashboard
                print(f"Demand model unavailable ({exc}); using 'no change' forecast.")
                self.models = None

    @property
    def backend(self):
        return "XGBoost" if self.models else "no-change fallback"

    def forecast(self, arrivals, schedule, t, event, minutes=15):
        """Expected arrivals for minutes t+1 .. t+minutes (array)."""
        x = np.array([features_at(arrivals, schedule, t, event)])
        if self.models:
            blocks = [max(0.0, float(m.predict(x)[0])) for m in self.models]
        else:
            blocks = [float(x[0, FEATURES.index("mean5")])] * len(HORIZONS)
        path, prev = [], 0
        for h, v in zip(HORIZONS, blocks):
            path.extend([v] * (h - prev))
            prev = h
        return np.array(path[:minutes])


if __name__ == "__main__":
    _, m = train()
    print(json.dumps(m, indent=2))
