"""Person tracking, line counting and crowd-motion warning signs.

``ByteTracker`` follows every detected person from frame to frame using ByteTrack's idea: confident
detections are matched first, then weak detections (people half hidden behind others) get a second
chance to keep a track alive. (Our own implementation of the association step, no Kalman filter.)

On top of the tracks, measured on the ground plane in metres:

* ``LineCounter``: people crossing a virtual line in each direction, per minute. This is the real
  flow on a path (a stair, a gate), used to calibrate path capacities in the crowd model.
* ``motion_signs``: mean walking speed, **stop-and-go** (how much the speed fluctuates) and
  **counter-flow** (share of people moving against the main stream). Both are known precursors of
  crowd crush that appear before the density becomes critical.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

HIGH_CONFIDENCE = 0.5
MATCH_IOU = 0.2
MIN_HITS = 3                    # frames before a track is trusted (filters flickers)
MAX_LOST_SEC = 4.0              # how long a hidden person is remembered
MOVING_SPEED = 0.15             # m/s; slower counts as standing


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    id: int
    box: tuple
    first_t: float
    last_t: float
    hits: int = 1
    velocity: tuple = (0.0, 0.0, 0.0, 0.0)
    history: list = field(default_factory=list)       # [(t, box)]

    def predicted(self, t):
        dt = t - self.last_t
        return tuple(b + v * dt for b, v in zip(self.box, self.velocity))

    def update(self, box, t):
        dt = max(t - self.last_t, 1e-3)
        new = tuple(0.5 * v + 0.5 * (n - o) / dt for v, n, o in zip(self.velocity, box, self.box))
        self.velocity, self.box, self.last_t = new, tuple(box), t
        self.hits += 1
        self.history.append((t, tuple(box)))


class ByteTracker:
    def __init__(self, max_lost_sec=MAX_LOST_SEC):
        self.max_lost_sec = max_lost_sec
        self.tracks, self.finished = [], []
        self._next_id = 1

    def _associate(self, tracks, detections, t):
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))
        cost = np.array([[1 - iou(tr.predicted(t), d[:4]) for d in detections] for tr in tracks])
        rows, cols = linear_sum_assignment(cost)
        matches = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= 1 - MATCH_IOU]
        mr, mc = {r for r, _ in matches}, {c for _, c in matches}
        return (matches, [i for i in range(len(tracks)) if i not in mr],
                [j for j in range(len(detections)) if j not in mc])

    def update(self, detections, t):
        """detections: [(x1, y1, x2, y2, confidence)] at time t (seconds). Returns the visible tracks."""
        strong = [d for d in detections if d[4] >= HIGH_CONFIDENCE]
        weak = [d for d in detections if d[4] < HIGH_CONFIDENCE]
        matches, left, new_idx = self._associate(self.tracks, strong, t)
        for r, c in matches:
            self.tracks[r].update(strong[c][:4], t)
        remaining = [self.tracks[i] for i in left]
        for r, c in self._associate(remaining, weak, t)[0]:
            remaining[r].update(weak[c][:4], t)
        for j in new_idx:
            tr = Track(self._next_id, tuple(strong[j][:4]), t, t)
            tr.history.append((t, tr.box))
            self._next_id += 1
            self.tracks.append(tr)
        alive = []
        for tr in self.tracks:
            (self.finished if t - tr.last_t > self.max_lost_sec else alive).append(tr)
        self.tracks = alive
        return [tr for tr in self.tracks if tr.last_t == t and tr.hits >= MIN_HITS]

    def all_tracks(self):
        return [tr for tr in self.finished + self.tracks if tr.hits >= MIN_HITS]


def ground_path(track, calib):
    """[(t, x_m, y_m)] feet positions of a track on the ground."""
    if not track.history:
        return []
    g = calib.feet([b for _, b in track.history])
    return [(t, float(x), float(y)) for (t, _), (x, y) in zip(track.history, g)]


def _side(p, a, b):
    return np.sign((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


class LineCounter:
    """Counts crossings of the segment a-b (ground metres). 'forward' = from the left side to the right."""

    def __init__(self, a, b, name="line"):
        self.a, self.b, self.name = tuple(a), tuple(b), name

    def _crosses_segment(self, p, q):
        a, b = self.a, self.b
        return _side(p, a, b) != _side(q, a, b) and _side(a, p, q) != _side(b, p, q)

    def count(self, paths, duration_sec):
        fwd = back = 0
        for path in paths:
            prev, prev_side = None, 0                 # last point that was clearly on one side
            for _, x, y in path:
                q = (x, y)
                s = _side(q, self.a, self.b)
                if s == 0:                            # standing exactly on the line: decide later
                    continue
                if prev is not None and s != prev_side and self._crosses_segment(prev, q):
                    if prev_side > 0:
                        fwd += 1
                    else:
                        back += 1
                prev, prev_side = q, s
        minutes = max(duration_sec / 60, 1e-6)
        total = fwd + back
        return {"name": self.name, "forward": fwd, "backward": back,
                "forward_per_min": round(fwd / minutes, 1), "backward_per_min": round(back / minutes, 1),
                "counterflow": round(min(fwd, back) / total, 2) if total else 0.0}


def motion_signs(paths, window_sec=2.0):
    """Speed, stop-and-go and counter-flow from ground paths [(t, x, y)]."""
    velocities = []          # (track index, t, vx, vy)
    for i, path in enumerate(paths):
        for (t1, x1, y1), (t2, x2, y2) in zip(path, path[1:]):
            dt = t2 - t1
            if 0 < dt <= window_sec * 2:
                velocities.append((i, t2, (x2 - x1) / dt, (y2 - y1) / dt))
    if not velocities:
        return {"moving": 0, "mean_speed": 0.0, "stop_and_go": 0.0, "counterflow": 0.0, "direction": None}
    v = np.array([[vx, vy] for _, _, vx, vy in velocities])
    speed = np.linalg.norm(v, axis=1)
    moving = speed >= MOVING_SPEED
    per_track = {}
    for (i, _, vx, vy), s in zip(velocities, speed):
        per_track.setdefault(i, []).append((vx, vy, s))
    # main direction: average unit vector of moving people (sign-free axis via doubled angle)
    if moving.any():
        ang = np.arctan2(v[moving, 1], v[moving, 0])
        axis = 0.5 * np.arctan2(np.sin(2 * ang).mean(), np.cos(2 * ang).mean())
        d = np.array([np.cos(axis), np.sin(axis)])
        proj = v[moving] @ d
        major = 1 if (proj > 0).sum() >= (proj < 0).sum() else -1
        against = ((proj * major) < -MOVING_SPEED).sum()
        counterflow = float(against / moving.sum())
        direction = (d * major).round(2).tolist()
    else:
        counterflow, direction = 0.0, None
    # stop-and-go: how much each walker's speed varies relative to its mean, averaged
    cvs = []
    for vals in per_track.values():
        s = np.array([x[2] for x in vals])
        if len(s) >= 4 and s.mean() > 0.05:
            cvs.append(s.std() / s.mean())
    moving_tracks = sum(1 for vals in per_track.values() if np.mean([x[2] for x in vals]) >= MOVING_SPEED)
    return {"moving": int(moving_tracks), "mean_speed": round(float(speed.mean()), 2),
            "stop_and_go": round(float(np.mean(cvs)), 2) if cvs else 0.0,
            "counterflow": round(counterflow, 2), "direction": direction}
