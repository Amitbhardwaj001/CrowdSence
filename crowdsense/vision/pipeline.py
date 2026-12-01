"""Camera pipeline: footage -> people per m2, flows and motion signs for one venue zone.

Each camera watches one zone. ``analyse_image`` handles a single frame (or a webcam snapshot);
``analyse_video`` samples a clip, tracks every person and returns a density timeline, the measured
flow across the camera's counting line and the stop-and-go / counter-flow signs.

Privacy: only counts, densities and anonymous track geometry leave this module. Raw frames are kept
only as the last annotated snapshot for the operator and are never sent anywhere.
"""
import json
import uuid
from pathlib import Path

import cv2
import numpy as np

from .calibration import CameraCalibration
from .detector import DensityCounter, PersonDetector, hybrid_count
from .tracker import ByteTracker, LineCounter, ground_path, motion_signs

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"
RESULTS = DATA / "results"
TRACK_FPS = 5
MAX_FRAMES = 900
SAMPLE_SEC = 5

DEFAULT_CAMERAS = {
    "fob-cam": {"name": "FOB-1 overhead camera", "venue": "station", "zone": "fob",
                "line_edges": {"forward": "fob-s14", "backward": "s16-fob"}},
    "stair16-cam": {"name": "P16 stairs camera", "venue": "station", "zone": "stair16",
                    "line_edges": {"forward": "s16-fob", "backward": "fob-s16"}},
    "corridor-cam": {"name": "Corridor camera", "venue": "festival", "zone": "corridor",
                     "line_edges": {"forward": "corridor-stage", "backward": "stage-corridor"}},
}


class CameraStore:
    """Camera settings (zone, calibration, counting line) kept in data/cameras.json."""

    def __init__(self, path=DATA / "cameras.json"):
        self.path = Path(path)
        self.cams = json.loads(json.dumps(DEFAULT_CAMERAS))
        if self.path.exists():
            try:
                saved = json.loads(self.path.read_text())
                for k, v in saved.items():
                    self.cams.setdefault(k, {}).update(v)
            except (ValueError, OSError):
                pass

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cams, indent=2))

    def get(self, cam_id):
        if cam_id not in self.cams:
            raise KeyError(f"unknown camera '{cam_id}'")
        return self.cams[cam_id]

    def calibration(self, cam_id):
        c = self.get(cam_id).get("calibration")
        return CameraCalibration.from_dict(c) if c else None

    def set_calibration(self, cam_id, image_points, width_m, length_m):
        calib = CameraCalibration.from_rectangle(image_points, float(width_m), float(length_m))
        cam = self.get(cam_id)
        cam["calibration"] = calib.to_dict()
        cam["line"] = {"a": [0, float(length_m) / 2], "b": [float(width_m), float(length_m) / 2]}
        self.save()
        return calib

    def public(self, venue=None):
        return [{"id": k, **{f: v.get(f) for f in ("name", "venue", "zone", "line_edges", "line")},
                 "calibrated": bool(v.get("calibration")),
                 "area_m2": (v.get("calibration") or {}).get("area_m2")}
                for k, v in self.cams.items() if venue is None or v.get("venue") == venue]


class CameraPipeline:
    def __init__(self, detector=None, density_counter=None):
        self._detector = detector
        self._density = density_counter

    @property
    def detector(self):
        if self._detector is None:              # loading YOLO takes a moment: only when first needed
            self._detector = PersonDetector()
        return self._detector

    @property
    def density_counter(self):
        if self._density is None:
            self._density = DensityCounter()
        return self._density

    # ---- helpers
    def _count(self, frame, boxes, calib, zone_area):
        if calib:
            return hybrid_count(frame, boxes, calib, self.density_counter)
        return float(len(boxes)), len(boxes) / zone_area, "detector (uncalibrated: whole frame = zone)"

    def _annotate(self, frame, boxes, calib, tracks=(), line=None, text=""):
        out = frame.copy()
        h, w = out.shape[:2]
        thick = max(2, w // 500)
        if calib:
            poly = calib.to_image(calib.zone).astype(np.int32)
            shade = out.copy()
            cv2.fillPoly(shade, [poly], (255, 170, 0))
            out = cv2.addWeighted(shade, 0.15, out, 0.85, 0)
            cv2.polylines(out, [poly], True, (255, 170, 0), thick)
            if line:
                a, b = calib.to_image([line["a"], line["b"]]).astype(int)
                cv2.line(out, tuple(a), tuple(b), (0, 220, 255), thick + 1)
        for b in boxes:
            inside = calib is None or calib.in_zone(calib.feet([b])[0])
            col = (60, 200, 90) if inside else (150, 150, 150)
            cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), col, thick)
            cv2.circle(out, (int((b[0] + b[2]) / 2), int(b[3])), thick + 1, col, -1)
        for tr in tracks:
            cv2.putText(out, f"#{tr.id}", (int(tr.box[0]), int(tr.box[1]) + 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 255), 1)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(out, (0, 0), (tw + 20, th + 20), (0, 0, 0), -1)
        cv2.putText(out, text, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return out

    def _save(self, img, prefix):
        RESULTS.mkdir(parents=True, exist_ok=True)
        name = f"{prefix}_{uuid.uuid4().hex[:10]}.jpg"
        cv2.imwrite(str(RESULTS / name), img)
        return name

    # ---- entry points
    def analyse_image(self, frame, calib, zone_area):
        if frame is None:
            raise ValueError("Could not read the image.")
        boxes = self.detector.detect(frame)
        count, density, method = self._count(frame, boxes, calib, zone_area)
        text = f"{count:.0f} people  |  {density:.2f} per m2"
        return {"count": round(count, 1), "density": round(density, 2), "method": method,
                "backend": self.detector.backend, "samples": [{"t": 0, "count": round(count, 1),
                                                               "density": round(density, 2)}],
                "image": self._save(self._annotate(frame, boxes, calib, text=text), "result"),
                "frame": self._save(frame, "frame"), "size": [frame.shape[1], frame.shape[0]],
                "motion": None, "line": None, "duration_sec": 0}

    def analyse_video(self, path, calib, zone_area, line=None):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError("Could not read the video file.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        step = max(1, int(round(fps / TRACK_FPS)))
        tracker = ByteTracker()
        samples, next_sample, busiest = [], 0.0, (-1.0, None, None, None)
        frame_no = analysed = 0
        last_t, method = 0.0, "detector"
        while analysed < MAX_FRAMES:
            if not cap.grab():
                break
            if frame_no % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t = frame_no / fps
                boxes = self.detector.detect(frame)
                visible = tracker.update(boxes, t)
                if t >= next_sample:
                    count, density, method = self._count(frame, boxes, calib, zone_area)
                    samples.append({"t": round(t, 1), "count": round(count, 1), "density": round(density, 2)})
                    next_sample += SAMPLE_SEC
                    if count > busiest[0]:
                        busiest = (count, frame.copy(), boxes, visible)
                analysed += 1
                last_t = t
            frame_no += 1
        cap.release()
        if not samples:
            raise ValueError("The video contains no readable frames.")
        duration = max(last_t, 1.0)
        motion = flow = None
        if calib:
            paths = [ground_path(tr, calib) for tr in tracker.all_tracks()]
            motion = motion_signs(paths)
            if line:
                flow = LineCounter(line["a"], line["b"]).count(paths, duration)
        latest = samples[-1]
        _, frame, boxes, visible = busiest
        text = f"peak {busiest[0]:.0f} people  |  {busiest[0] / (calib.area_m2 if calib else zone_area):.2f} per m2"
        return {"count": latest["count"], "density": latest["density"], "method": method,
                "backend": self.detector.backend, "samples": samples, "duration_sec": round(duration, 1),
                "people_tracked": len(tracker.all_tracks()), "motion": motion, "line": flow,
                "image": self._save(self._annotate(frame, boxes, calib, visible, line, text), "result"),
                "frame": self._save(frame, "frame"), "size": [frame.shape[1], frame.shape[0]]}
