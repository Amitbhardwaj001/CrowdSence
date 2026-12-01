"""Camera calibration: from pixels to metres on the ground.

People-per-frame is not a density. To get people per square metre, each camera is calibrated once:
the operator clicks the four corners of a rectangle on the floor whose real size is known (floor
tiles, a platform marking, two pillars), and types its width and length in metres. That gives a
homography H that maps any image point on the floor to ground coordinates in metres.

A person stands where their feet are, so the bottom-centre of each detection box is mapped to the
ground. The zone is a polygon in metres, so its true area is known even though the camera looks at
it at an angle.
"""
import cv2
import numpy as np


def polygon_area(poly):
    """Shoelace formula, square metres."""
    p = np.asarray(poly, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def point_in_polygon(pt, poly):
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


class CameraCalibration:
    """image_points: four (x, y) pixel corners in order; ground_points: the same corners in metres."""

    def __init__(self, image_points, ground_points, zone_polygon=None):
        self.image_points = np.asarray(image_points, dtype=np.float32)
        self.ground_points = np.asarray(ground_points, dtype=np.float32)
        if self.image_points.shape != (4, 2) or self.ground_points.shape != (4, 2):
            raise ValueError("calibration needs exactly four image points and four ground points")
        self.H = cv2.getPerspectiveTransform(self.image_points, self.ground_points)
        self.H_inv = np.linalg.inv(self.H)
        self.zone = [tuple(p) for p in (zone_polygon if zone_polygon is not None else self.ground_points)]
        if polygon_area(self.zone) <= 0:
            raise ValueError("the zone polygon has no area")

    @classmethod
    def from_rectangle(cls, image_points, width_m, length_m):
        """Four clicked corners (top-left, top-right, bottom-right, bottom-left) of a W x L rectangle."""
        if width_m <= 0 or length_m <= 0:
            raise ValueError("width and length must be positive")
        ground = [(0, 0), (width_m, 0), (width_m, length_m), (0, length_m)]
        return cls(image_points, ground)

    @property
    def area_m2(self):
        return polygon_area(self.zone)

    def to_ground(self, points):
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.zeros((0, 2))
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def to_image(self, points):
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H_inv.astype(np.float32)).reshape(-1, 2)

    def feet(self, boxes):
        """Ground position (metres) of every detection box (x1, y1, x2, y2, ...)."""
        return self.to_ground([((b[0] + b[2]) / 2, b[3]) for b in boxes])

    def in_zone(self, ground_pt):
        return point_in_polygon(ground_pt, self.zone)

    def density(self, boxes):
        """(people inside the zone, people per m2, ground positions)."""
        g = self.feet(boxes)
        inside = [p for p in g if self.in_zone(p)]
        return len(inside), len(inside) / self.area_m2, g

    def to_dict(self):
        return {"image_points": self.image_points.tolist(), "ground_points": self.ground_points.tolist(),
                "zone": [[float(x), float(y)] for x, y in self.zone], "area_m2": round(self.area_m2, 1)}

    @classmethod
    def from_dict(cls, d):
        return cls(d["image_points"], d["ground_points"], d.get("zone"))
