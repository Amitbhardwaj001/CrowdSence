"""Venue model and ready-made scenarios.

A venue is a graph: zones (areas people stand in) joined by edges (paths, stairs, gates, exits).
Edges that end in "outside" are exits. Densities are people per square metre.

Two venues ship with the project:

* ``station_footbridge``: a railway station where a concourse feeds one footbridge (FOB) that
  leads down narrow stairs to the platforms. Inspired by the platform-change rush at New Delhi
  railway station on 15 Feb 2025; the numbers are illustrative, not a reconstruction.
* ``festival_ground``: gates, plaza, corridor and stage of an open-air event.
"""
from dataclasses import dataclass, field

JAM_DENSITY = 6.0        # people / m2 at which nobody can move
CRITICAL_DENSITY = 5.0   # crowd-crush research: serious injury risk from ~5 people / m2
LEVELS = [               # (lower bound people/m2, level)
    (0.0, "LOW"), (2.0, "ELEVATED"), (4.0, "HIGH"), (CRITICAL_DENSITY, "CRITICAL"),
]
ALL = "all"


def density_level(density: float) -> str:
    level = LEVELS[0][1]
    for bound, name in LEVELS:
        if density >= bound:
            level = name
    return level


@dataclass
class Zone:
    id: str
    name: str
    area: float                 # m2
    pos: tuple                  # centre on the 3D map (x, z)
    size: tuple                 # footprint on the 3D map (w, d)
    entry: bool = False         # people arrive here from outside


@dataclass
class Edge:
    id: str
    src: str
    dst: str                    # zone id or "outside"
    cap: float                  # people per minute at free flow
    rate: float                 # share of the source crowd that wants to take it, per minute
    phases: tuple = (ALL,)      # which scenario phases use this path
    reserve: bool = False       # closed at the start, can be opened as an action
    controllable: bool = False  # staff can widen it (stewards, one-way flow, open gates)
    restrictable: bool = False  # staff can hold people back here (cordon, announcement)
    label: str = ""
    pad: tuple = None           # where an exit is drawn on the 3D map

    def active(self, phase):
        return ALL in self.phases or phase in self.phases


@dataclass
class Venue:
    key: str
    name: str
    zones: list
    edges: list
    zone_index: dict = field(init=False)
    edge_index: dict = field(init=False)

    def __post_init__(self):
        self.zone_index = {z.id: i for i, z in enumerate(self.zones)}
        self.edge_index = {e.id: i for i, e in enumerate(self.edges)}

    def zone(self, zid):
        return self.zones[self.zone_index[zid]]

    def edge(self, eid):
        return self.edges[self.edge_index[eid]]

    def to_dict(self):
        return {
            "key": self.key,
            "name": self.name,
            "zones": [z.__dict__ | {"index": self.zone_index[z.id]} for z in self.zones],
            "edges": [e.__dict__ | {"phases": list(e.phases)} for e in self.edges],
        }


def station_footbridge() -> Venue:
    wait, change, board, b16 = "wait", "change", "boarding", "board16"
    zones = [
        Zone("concourse", "Concourse", 900, (-11, 0), (6, 8), entry=True),
        Zone("fob", "Footbridge (FOB-1)", 300, (-3, 0), (2.2, 15)),
        Zone("stair16", "Stairs to P16", 70, (0.5, -6), (2.2, 2)),
        Zone("stair14", "Stairs to P14", 70, (0.5, 4), (2.2, 2)),
        Zone("p16", "Platform 16", 1300, (9, -6), (14, 3)),
        Zone("p14", "Platform 14", 1300, (9, 4), (14, 3)),
    ]
    edges = [
        Edge("conc-fob", "concourse", "fob", 260, 0.35, restrictable=True, label="Concourse to FOB"),
        Edge("fob-conc", "fob", "concourse", 120, 0.03, (wait, b16), label="FOB back to concourse"),
        Edge("fob-s16", "fob", "stair16", 70, 0.25, (wait, b16), controllable=True, label="FOB down to P16 stairs"),
        Edge("s16-p16", "stair16", "p16", 80, 0.6, (wait, b16), label="Stairs onto P16"),
        Edge("p16-s16", "p16", "stair16", 90, 0.2, (change, board), restrictable=True,
             label="P16 crowd up the stairs"),
        Edge("s16-fob", "stair16", "fob", 90, 0.6, (change, board), controllable=True, label="P16 stairs up to FOB"),
        Edge("fob-s14", "fob", "stair14", 60, 0.25, (change, board), controllable=True, label="FOB down to P14 stairs"),
        Edge("s14-p14", "stair14", "p14", 80, 0.6, (change, board), label="Stairs onto P14"),
        Edge("p14-s14", "p14", "stair14", 50, 0.06, (change,), label="Alighting passengers up P14 stairs"),
        Edge("p14-board", "p14", "outside", 220, 0.25, (board,), label="Board special train (P14)", pad=(13.5, 7.6)),
        Edge("p16-board", "p16", "outside", 220, 0.25, (b16,), label="Board train (P16)", pad=(13.5, -8.6)),
        Edge("p16-p14", "p16", "p14", 90, 0.15, (change, board), reserve=True,
             label="Second footbridge FOB-2 (reserve)", pad=None),
        Edge("conc-exit", "concourse", "outside", 100, 0.02, label="Station exit", pad=(-15, -5)),
    ]
    return Venue("station", "Railway station: footbridge and platforms 14/16", zones, edges)


def festival_ground() -> Venue:
    zones = [
        Zone("gateA", "Gate A", 120, (-10, -4), (3, 3), entry=True),
        Zone("gateB", "Gate B", 120, (-10, 4), (3, 3), entry=True),
        Zone("plaza", "Central Plaza", 500, (-4, 0), (5, 7)),
        Zone("corridor", "Corridor", 120, (1.5, 0), (3, 2)),
        Zone("stage", "Main Stage Front", 400, (7, 0), (6, 7)),
        Zone("food", "Food Court", 250, (-4, 6), (5, 3)),
    ]
    i, o = ("in",), ("out",)
    edges = [
        Edge("gateA-plaza", "gateA", "plaza", 150, 0.6, i, label="Gate A to plaza"),
        Edge("gateB-plaza", "gateB", "plaza", 150, 0.6, i, label="Gate B to plaza"),
        Edge("plaza-corridor", "plaza", "corridor", 90, 0.25, i, restrictable=True, label="Plaza to corridor"),
        Edge("corridor-stage", "corridor", "stage", 100, 0.6, i, label="Corridor to stage"),
        Edge("plaza-food", "plaza", "food", 60, 0.06, i, label="Plaza to food court"),
        Edge("food-plaza", "food", "plaza", 60, 0.1, label="Food court to plaza"),
        Edge("stage-corridor", "stage", "corridor", 100, 0.15, o, label="Stage to corridor"),
        Edge("corridor-plaza", "corridor", "plaza", 90, 0.5, o, label="Corridor to plaza"),
        Edge("plaza-exitE", "plaza", "outside", 160, 0.3, o, controllable=True, label="East exit", pad=(-6, -6.5)),
        Edge("food-exitW", "food", "outside", 80, 0.2, o, controllable=True, label="West exit", pad=(-8, 8.5)),
        Edge("stage-exitS", "stage", "outside", 180, 0.2, o, reserve=True, label="South exit (reserve)", pad=(12.5, 0)),
        Edge("plaza-exitN", "plaza", "outside", 140, 0.3, o, reserve=True, label="North exit (reserve)", pad=(-2, -6.5)),
    ]
    return Venue("festival", "Festival ground", zones, edges)


VENUES = {"station": station_footbridge, "festival": festival_ground}


def _ramp(peak, t_peak):
    def inflow(t):
        return peak * min(1.0, 0.25 + t / t_peak * 0.75) if t < 70 else 0.0
    return inflow


SCENARIOS = {
    "platform_change": {
        "venue": "station",
        "name": "Station: last-minute platform change",
        "about": "A packed special train is expected on P16. At minute 5 it is announced on P14: the P16 crowd "
                 "climbs back onto the footbridge while new arrivals pour in from the concourse.",
        "initial": {"concourse": 1300, "fob": 450, "stair16": 90, "p16": 1900, "p14": 350},
        "phases": [(0, "wait"), (5, "change"), (14, "boarding")],
        "demand": {"zone": "concourse", "start_min": 20 * 60 + 30, "event": True, "seed": 11,
                   "special": [(20 * 60 + 50, 3200)]},
        "gate": {"zone": "concourse", "lanes": 8, "per_lane": 25.0},
        "events": [(5, "log", "Announcement: special train will arrive on Platform 14, not 16")],
    },
    "station_evening": {
        "venue": "station",
        "name": "Station: busy evening, no special train",
        "about": "An ordinary busy evening. Crowds build but stay manageable: the system should stay calm "
                 "(this shows it does not cry wolf).",
        "initial": {"concourse": 500, "fob": 150, "p16": 600, "p14": 300},
        "phases": [(0, "wait"), (12, "board16")],
        "demand": {"zone": "concourse", "start_min": 18 * 60 + 30, "event": False, "seed": 5, "special": []},
        "gate": {"zone": "concourse", "lanes": 8, "per_lane": 25.0},
        "events": [],
    },
    "festival_arrival": {
        "venue": "festival",
        "name": "Festival: arrival rush",
        "about": "Gates open and a big crowd heads for the stage faster than the corridor can pass it.",
        "initial": {"plaza": 120, "stage": 120, "corridor": 20},
        "phases": [(0, "in"), (60, "out")],
        "inflow": {"gateA": _ramp(150, 18), "gateB": _ramp(130, 18)},
        "events": [],
    },
    "concert_exit": {
        "venue": "festival",
        "name": "Festival: concert ends",
        "about": "Show finishes and the whole stage crowd squeezes through the corridor at once.",
        "initial": {"stage": 1900, "corridor": 100, "plaza": 1200, "food": 150},
        "phases": [(0, "out")],
        "inflow": {},
        "events": [],
    },
    "blocked_exit": {
        "venue": "festival",
        "name": "Festival: exit blocked",
        "about": "East exit gets blocked 4 minutes into dispersal, so the plaza backs up.",
        "initial": {"stage": 1500, "corridor": 100, "plaza": 1800, "food": 100},
        "phases": [(0, "out")],
        "inflow": {},
        "events": [(4, "close_edge", "plaza-exitE")],
    },
}
