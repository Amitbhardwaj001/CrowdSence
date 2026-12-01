"""People detection and dense-crowd counting.

Two counting methods, chosen per frame:

* **YOLOv8** person detection (OpenCV HOG fallback without the ultralytics package). Accurate in
  sparse crowds and gives boxes for tracking.
* **CSRNet density map** (optional, needs PyTorch and trained weights in ``models/csrnet.pth``).
  When people block each other (roughly above 2 people/m2) detectors miss many of them, which is
  exactly the dangerous range. A density map estimates the count without needing to see each person.

The hybrid rule: if the detector already sees a dense zone and CSRNet is available, use the
density-map count for that zone. Otherwise use the detector count and mark it as a lower bound.
"""
import os
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("YOLO_OFFLINE", "1")      # never try to reach the internet during a demo

ROOT = Path(__file__).resolve().parent.parent.parent
YOLO_WEIGHTS = ROOT / "models" / "yolov8n.pt"
CSRNET_WEIGHTS = ROOT / "models" / "csrnet.pth"
PERSON_CONFIDENCE = 0.25
DENSE_SWITCH = 2.0                              # people/m2 where detection starts to undercount


class PersonDetector:
    def __init__(self, weights=YOLO_WEIGHTS):
        self.backend = "OpenCV HOG"
        try:
            from ultralytics import YOLO
            self.model = YOLO(str(weights) if Path(weights).exists() else "yolov8n.pt")
            self.backend = "YOLOv8"
        except Exception as exc:                # missing package or weights
            print(f"YOLO unavailable ({exc}); using OpenCV HOG detector instead.")
            self.model = cv2.HOGDescriptor()
            self.model.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame):
        """[(x1, y1, x2, y2, confidence)] for every person in the frame."""
        if self.backend == "YOLOv8":
            result = self.model.predict(frame, classes=[0], conf=PERSON_CONFIDENCE, verbose=False)[0]
            return [(*map(int, b.xyxy[0].tolist()), float(b.conf[0])) for b in result.boxes]
        scale = 800 / max(frame.shape[:2]) if max(frame.shape[:2]) > 800 else 1.0
        small = cv2.resize(frame, None, fx=scale, fy=scale) if scale != 1.0 else frame
        rects, weights = self.model.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
        return [(int(x / scale), int(y / scale), int((x + w) / scale), int((y + h) / scale), float(c))
                for (x, y, w, h), c in zip(rects, np.ravel(weights) if len(rects) else []) if float(c) >= 0.3]


class DensityCounter:
    """CSRNet density-map counter. ``available`` is False without PyTorch or weights."""

    def __init__(self, weights=CSRNET_WEIGHTS):
        self.available, self.model = False, None
        if not Path(weights).exists():
            return
        try:
            import torch
            from .csrnet import CSRNet
            self.torch = torch
            self.model = CSRNet()
            self.model.load_state_dict(torch.load(str(weights), map_location="cpu"))
            self.model.eval()
            self.available = True
        except Exception as exc:
            print(f"CSRNet unavailable ({exc}); dense zones use the detector count.")

    def density_map(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        x = self.torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0)
        with self.torch.no_grad():
            d = self.model(x)[0, 0].numpy()
        return cv2.resize(d, (frame.shape[1], frame.shape[0])) * (d.size / (frame.shape[0] * frame.shape[1]))

    def count_in_zone(self, frame, calib):
        """Sum of the density map inside the zone polygon (projected into the image)."""
        d = self.density_map(frame)
        mask = np.zeros(frame.shape[:2], np.uint8)
        poly = calib.to_image(calib.zone).astype(np.int32)
        cv2.fillPoly(mask, [poly], 1)
        return float((d * mask).sum())


def hybrid_count(frame, boxes, calib, density_counter=None):
    """(count, density, method). Uses CSRNet for dense zones when available."""
    count, density, _ = calib.density(boxes)
    if density >= DENSE_SWITCH and density_counter is not None and density_counter.available:
        c = density_counter.count_in_zone(frame, calib)
        return c, c / calib.area_m2, "CSRNet density map"
    method = "detector" + (" (dense: lower bound)" if density >= DENSE_SWITCH else "")
    return float(count), density, method
