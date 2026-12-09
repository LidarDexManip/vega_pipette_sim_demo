"""Object layouts: each run places the props at random, the way the training demonstrations were drawn.

Pipette task: {stand_dxy, pip_rail, rack_dxy, hole}. Tube pick-and-place task: {rack_dxy, hole_a, hole_b}, the rack's
offset from its nominal place and the pockets the tube is taken from and put into. Two-rack task: the same with a second
rack and the racks' colours (parse_two_racks_layout).
"""
from __future__ import annotations

import json

import numpy as np

from .. import paths
from ..progress.rack import PLATE_HALF, POCKETS, TUBE_HOLES, hole_xy

STAND_X, STAND_Y, RACK_XY = (-0.05, 0.05), (-0.05, 0.0), (-0.05, 0.05)
"""Offsets from the nominal poses, metres: the stand in x and y, the rack in both x and y."""
PIP_RAIL = (-0.02, 0.04)
"""Pipette position along the stand rail, metres."""
HOLES = ([(-2, j) for j in range(0, 6)] + [(-1, j) for j in range(-1, 5)]
         + [(0, j) for j in range(0, 6)] + [(1, j) for j in range(-1, 5)])
"""The 24 rack pockets the tube can start in."""
POCKET_PITCH = (0.0205, 0.0230)
"""Pocket spacing in the rack, metres; odd columns are shifted by half a pocket."""
MAX_TUBE_SHIFT = 0.075
"""The tube starts at most this far (metres) from its nominal place, pocket (0, 0) of the unshifted rack."""


def parse_layout(d: dict) -> dict:
    """A layout dict {stand_dxy, pip_rail, rack_dxy, hole} with typed values."""
    return {"stand_dxy": tuple(float(x) for x in d["stand_dxy"]), "pip_rail": float(d.get("pip_rail", 0.0)),
            "rack_dxy": tuple(float(x) for x in d.get("rack_dxy", (0.0, 0.0))),
            "hole": tuple(int(x) for x in d.get("hole", (0, 0)))}


def tube_shift(rack_dxy, hole) -> float:
    """How far (metres) the tube starts from its nominal place: the rack offset plus the pocket's offset in the rack."""
    i, j = hole
    off = np.array([i * POCKET_PITCH[0], (j + 0.5 * (abs(i) % 2)) * POCKET_PITCH[1]])
    return float(np.linalg.norm(np.asarray(rack_dxy) + off))


def random_layout(rng: np.random.Generator | None = None) -> dict:
    """A new random layout: a pocket for the tube, then stand and rack offsets and the pipette's place on the rail,
    drawn again until the tube is within MAX_TUBE_SHIFT of its nominal place (as for the training demonstrations)."""
    rng = rng or np.random.default_rng()
    hole = HOLES[rng.integers(len(HOLES))]
    while True:
        rack = tuple(rng.uniform(*RACK_XY, 2))
        if tube_shift(rack, hole) <= MAX_TUBE_SHIFT:
            break
    return parse_layout({"stand_dxy": (rng.uniform(*STAND_X), rng.uniform(*STAND_Y)), "pip_rail": rng.uniform(*PIP_RAIL),
                         "rack_dxy": rack, "hole": hole})


PP_RACK_X, PP_RACK_Y = (-0.10, 0.10), (-0.08, 0.08)
"""Pick-and-place: the rack's offset from its nominal place, metres."""
PP_UNTRAINED_DESTINATIONS = ((-2, 4), (-1, 0))
"""Pick-and-place: the pockets the tube was never put into in the training demonstrations."""


def parse_pick_place_layout(d: dict) -> dict:
    """A pick-and-place layout dict {rack_dxy, hole_a, hole_b} with typed values."""
    return {"rack_dxy": tuple(float(x) for x in d["rack_dxy"]), "hole_a": tuple(int(x) for x in d["hole_a"]),
            "hole_b": tuple(int(x) for x in d["hole_b"])}


def random_pick_place_layout(rng: np.random.Generator | None = None) -> dict:
    """A new random pick-and-place layout: the rack offset uniform over the trained range, hole A any of the tube's
    pockets, hole B any other pocket the tube was put into in training."""
    rng = rng or np.random.default_rng()
    a = TUBE_HOLES[rng.integers(len(TUBE_HOLES))]
    dst = [h for h in TUBE_HOLES if h != a and h not in PP_UNTRAINED_DESTINATIONS]
    return parse_pick_place_layout({"rack_dxy": (rng.uniform(*PP_RACK_X), rng.uniform(*PP_RACK_Y)), "hole_a": a,
                                    "hole_b": dst[rng.integers(len(dst))]})


TWO_RACKS_CENTRES = "layouts/two_racks_centres.json"
"""Two-rack task: the feasible rack centres (assets/), one list for the source rack and one for the destination."""
TWO_RACKS_NOMINAL = (-0.35, 0.43)
"""Two-rack task: the source rack's nominal centre (world x, y, m), the pick-and-place task's rack place."""
TWO_RACKS_GAP = 0.03
"""The racks' plates are at least this far apart (m) along x or along y."""
TWO_RACKS_KEEP_Y = -0.15
"""Hole B lies at most this far to the robot's right (robot-frame y, m): farther right the left hand easily gets stuck,
so those targets are left out."""
BLUE, GREEN = (0.05, 0.10, 0.28), (0.04, 0.24, 0.07)
"""The two racks' colours (linear RGB)."""


def parse_two_racks_layout(d: dict) -> dict:
    """A two-rack layout dict {rack_dxy, rack2_dxy, rack_rgb, rack2_rgb, hole_a, hole_b} with typed values: the source
    rack's offset from TWO_RACKS_NOMINAL, the destination rack's offset from the source rack, their colours, and the
    pockets the tube is taken from (source rack) and put into (destination rack)."""
    return {"rack_dxy": tuple(float(x) for x in d["rack_dxy"]), "rack2_dxy": tuple(float(x) for x in d["rack2_dxy"]),
            "rack_rgb": tuple(float(x) for x in d["rack_rgb"]), "rack2_rgb": tuple(float(x) for x in d["rack2_rgb"]),
            "hole_a": tuple(int(x) for x in d["hole_a"]), "hole_b": tuple(int(x) for x in d["hole_b"])}


def colour_name(rgb: tuple[float, float, float]) -> str:
    """'blue' or 'green', as the instructions name a rack."""
    return "blue" if rgb[2] > rgb[1] else "green"


def random_two_racks_layout(rng: np.random.Generator | None = None) -> dict:
    """A new random two-rack layout: each rack's centre uniform over its feasible cells (TWO_RACKS_CENTRES, jittered
    inside the cell), any source and any destination pocket, a random direction (blue -> green or green -> blue); drawn
    again whole while the plates are closer than TWO_RACKS_GAP or hole B lies right of TWO_RACKS_KEEP_Y."""
    rng = rng or np.random.default_rng()
    cells = json.loads((paths.ASSETS / TWO_RACKS_CENTRES).read_text())
    half = 0.5 * cells["cell"]

    def centre(key: str) -> np.ndarray:
        c = cells[key][rng.integers(len(cells[key]))]
        return np.array(c) + rng.uniform(-half, half, 2)

    while True:
        src, dst = centre("source"), centre("destination")
        a, b = POCKETS[rng.integers(len(POCKETS))], POCKETS[rng.integers(len(POCKETS))]
        apart = np.abs(dst - src) >= 2 * np.array(PLATE_HALF) + TWO_RACKS_GAP
        if apart.any() and -dst[0] - hole_xy(b)[0] >= TWO_RACKS_KEEP_Y:
            break
    blue_first = bool(rng.integers(2))
    return parse_two_racks_layout({
        "rack_dxy": src - np.array(TWO_RACKS_NOMINAL), "rack2_dxy": dst - src, "hole_a": a, "hole_b": b,
        "rack_rgb": BLUE if blue_first else GREEN, "rack2_rgb": GREEN if blue_first else BLUE})
