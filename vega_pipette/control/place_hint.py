"""The numbers in the tube pick-and-place policies' place instruction.

While placing, the instruction ends in "Pocket: bx by", the hand position (L_ee, robot root frame) that puts the tube
into hole B, in bins of about 0.7 mm on the task's grid (PocketGrid). The policy server appends "Rel: dx dy", that
position minus the current hand position in 0.5 mm units (rel_text; the server's copy is
policy_server/openpi_overlay/.../vega_policy.py).

Both tasks remember the grasp from the robot's own joints (GraspMemory): from the first row the left hand's 20 joints
sum to at least HAND_CLOSED rad, the hand position is remembered on every row, until the hand has risen more than LIFTED
above its height on that first row; the memory then keeps the last row before that.

One rack (PlaceHint):
  target         the remembered hand position + the offset from hole A to hole B, from their numbers (hole_offset);
  correction     from the second place query on, the target moves against the tube's slip in the hand since the grasp:
                 the tube bottom relative to the hand, estimated from the finger joints (control/tube_in_hand.py),
                 now minus at the grasp. The grasp's estimate is made at that second query from the joints and link
                 poses saved with the memory.
  If no grasp was remembered when placing starts, the target is hole A's position from the simulation (in 0.5 mm steps)
  + the typical hand offset at a grasp (GRASP_OFFSET) + the A -> B offset, without correction, and no_grasp is set.

Two racks (TwoRackPlaceHint):
  holes          the mouths of hole A (rack A at the first pick row) and hole B (rack B at the first place query), in
                 the robot frame, from the simulated racks' poses;
  target         the remembered hand position + (hole B - hole A); without a remembered grasp, hole A + (B - A) and
                 no_grasp is set (no correction);
  correction     from the second place query on, as with one rack, but the finger-joint estimate's bottom is the point
                 of the fitted tube axis at the seat height SEAT_Z at the grasp (the tube still stands in hole A), and
                 the wrist camera's image of the query may correct it (control/tube_camera.py): once the camera has
                 seen the bottom, the target puts the camera-corrected bottom (estimate + the latest camera offset)
                 over hole B. If the fitted axis lies nearly flat at the grasp the height cannot fix the point:
                 sentence() raises an error before the query is sent and the run stops, as in our evaluation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ..progress import rack
from ..progress.geometry import quat_matrix
from . import kinematics, tube_camera
from .tube_in_hand import TubeInHand


@dataclass(frozen=True)
class PocketGrid:
    """A task's Pocket grid: robot-frame x, y of bin 0's corner (m), bin sizes (m), bin counts, and the Rel clip (in
    REL_UNIT)."""
    origin: tuple[float, float]
    bin: tuple[float, float]
    bins: tuple[int, int]
    rel_clip: int


POCKET_BIN = ((0.34 - 0.17) / 256, (0.55 - 0.37) / 256)
ONE_RACK = PocketGrid((0.20, 0.21), POCKET_BIN, (512, 456), 80)
TWO_RACKS = PocketGrid((0.18, -0.26), POCKET_BIN, (850, 1227), 1500)
"""Two racks stand anywhere on the table in front of the robot: a grid from x 0.18 to 0.74 m, y -0.26 to 0.60 m, and a
Rel clip of 0.75 m."""
REL_UNIT = 0.0005
HAND_CLOSED = 17.96
LIFTED = 0.002
GRASP_OFFSET = np.array([-0.050590347377416384, 0.017031265518046013])
"""The hand (L_ee) minus hole A at the grasp in the one-rack training demonstrations, robot frame (m)."""
HOLE_ORIGIN, HOLE_STEP = (-0.60, 0.20), 0.0005
SEAT_Z = 0.8021452557256746
"""Two racks: the tube bottom's height in the robot frame (m) while the tube stands in a pocket (median over 94
evaluation runs at the grasp, from the simulator's tube pose)."""
FLAT = 0.2
"""Two racks: a fitted tube axis whose upward component is below this cannot be cut at SEAT_Z."""
_POCKET = re.compile(r"Pocket: (\d+) (\d+)")


def pocket_text(xy: ArrayLike, grid: PocketGrid = ONE_RACK) -> str:
    """'Pocket: bx by' for a hand position (robot frame, m)."""
    b = [int(np.clip(np.floor((float(v) - o) / s), 0, n - 1)) for v, o, s, n in zip(xy, grid.origin, grid.bin,
                                                                                    grid.bins)]
    return f"Pocket: {b[0]} {b[1]}"


def pocket_xy(sentence: str, grid: PocketGrid = ONE_RACK) -> np.ndarray | None:
    """The hand position a sentence's Pocket stands for (its bins' centres), or None."""
    m = _POCKET.search(sentence)
    return None if m is None else np.array([o + (int(b) + 0.5) * s for b, o, s in zip(m.groups(), grid.origin,
                                                                                     grid.bin)])


def rel_text(xy: ArrayLike, state: ArrayLike, grid: PocketGrid = ONE_RACK) -> str:
    """'Rel: dx dy': a hand position minus the hand position of a 54-D state, in REL_UNIT, clipped to the grid's
    rel_clip."""
    ee = kinematics.left_ee(np.asarray(state, np.float64)[:7])
    c = grid.rel_clip
    d = [int(np.clip(np.round((float(m) - float(e)) / REL_UNIT), -c, c)) for m, e in zip(xy, ee[:2])]
    return f"Rel: {d[0]} {d[1]}"


def as_read(sentence: str, state: ArrayLike, grid: PocketGrid = ONE_RACK) -> str:
    """The sentence as the policy reads it: with Rel appended when it carries a Pocket."""
    xy = pocket_xy(sentence, grid)
    return sentence if xy is None else f"{sentence}. {rel_text(xy, state, grid)}"


def hole_offset(hole_a: tuple[int, int], hole_b: tuple[int, int]) -> np.ndarray:
    """Hole B minus hole A in the robot frame (m), from the hole numbers (the rack stands square to the robot: robot x =
    rack y, robot y = -rack x)."""
    a, b = rack.hole_xy(hole_a), rack.hole_xy(hole_b)
    return np.array([b[1] - a[1], -(b[0] - a[0])])


def hand_move(xy: ArrayLike, state: ArrayLike, poses: dict, rack_quat_key: str = "rack_quat") -> np.ndarray:
    """Where a hand position lies from the hand of a 54-D state, in a rack's frame (mm; x right, y away from the
    robot); the destination rack's (rackb_quat) with two racks."""
    v = np.asarray(xy, np.float64) - kinematics.left_ee(np.asarray(state, np.float64)[:7])[:2]
    world = quat_matrix(poses["root_quat"]) @ np.array([v[0], v[1], 0.0])
    return 1e3 * (quat_matrix(poses[rack_quat_key]).T @ world)[:2]


def to_root(p: np.ndarray, poses: dict) -> np.ndarray:
    """A world point in the robot's root frame (poses: root_pos, root_quat)."""
    return quat_matrix(poses["root_quat"]).T @ (p - poses["root_pos"])


def mouth_xy(hole: tuple[int, int], rack_pos: ArrayLike, rack_quat: ArrayLike, poses: dict) -> np.ndarray:
    """A pocket's mouth centre (on the rack's top) in the robot frame, x / y (m)."""
    w = np.asarray(rack_pos, np.float64) + quat_matrix(rack_quat) @ np.array([*rack.hole_xy(hole), rack.TOP])
    return to_root(w, poses)[:2]


class GraspMemory:
    """The hand position at the grasp, remembered from the robot's joints alone (module docstring), with the joints and
    link poses of that row."""

    def __init__(self) -> None:
        self.xy: np.ndarray | None = None
        self.row: int | None = None
        self.snap: dict | None = None
        self._z0: float | None = None
        self._lifted = False

    def observe(self, row: int, state: np.ndarray, poses: dict) -> None:
        """One row while picking (state as float64)."""
        ee = kinematics.left_ee(state[:7])
        if self._z0 is None and float(state[7:27].sum()) >= HAND_CLOSED:
            self._z0 = float(ee[2])
        if self._z0 is not None and float(ee[2]) - self._z0 > LIFTED:
            self._lifted = True
        if self._z0 is not None and not self._lifted:
            self.xy, self.row = ee[:2].copy(), row
            self.snap = {"q": state.copy(), **{k: np.asarray(poses[k], np.float64).copy()
                                               for k in ("lw_pos", "lw_quat", "root_pos", "root_quat")}}


def _state64(state: ArrayLike) -> np.ndarray:
    return np.asarray(np.asarray(state, np.float32), np.float64)


class PlaceHint:
    """One rack: the place instruction's numbers for one run. Call observe() on every row before the stage update,
    sentence() at every place query."""
    grid = ONE_RACK

    def __init__(self, hole_a: tuple[int, int], hole_b: tuple[int, int]) -> None:
        self.hole_a, self.hole_b = tuple(hole_a), tuple(hole_b)
        self.row = -1
        self.memory = GraspMemory()
        self.no_grasp = False
        self.target: np.ndarray | None = None         # the uncorrected target (x, y)
        self.shift: np.ndarray | None = None          # the latest target minus the corrected one (x, y)
        self.corrections = 0
        self.first: str | None = None                 # the first place sentence
        self._inhand0: np.ndarray | None = None       # tube bottom minus hand at the grasp (x, y)
        self._est = TubeInHand()

    def observe(self, stage: str, state: ArrayLike, poses: dict) -> None:
        """One row (state = the 54 joint positions, poses = the session's poses) while `stage` is the stage before
        this row's update."""
        self.row += 1
        if stage == "pick":
            self.memory.observe(self.row, _state64(state), poses)

    def sentence(self, base: str, state: ArrayLike, poses: dict, image: ArrayLike | None = None) -> str:
        """The place sentence for a query: `base` with the Pocket of the (corrected) target (`image` is not used)."""
        grasp = self.memory.xy
        if self.target is None:
            if grasp is None:
                self.no_grasp = True
                hole = poses["rack_pos"] + quat_matrix(poses["rack_quat"]) @ np.array([*rack.hole_xy(self.hole_a),
                                                                                       rack.TOP])
                h = to_root(hole, poses)
                start = np.array([int(round((h[0] - HOLE_ORIGIN[0]) / HOLE_STEP)) * HOLE_STEP + HOLE_ORIGIN[0],
                                  int(round((h[1] - HOLE_ORIGIN[1]) / HOLE_STEP)) * HOLE_STEP + HOLE_ORIGIN[1]])
                start = start + GRASP_OFFSET
            else:
                start = grasp
            self.target = start + hole_offset(self.hole_a, self.hole_b)
            self.first = f"{base.rstrip('.')}. {pocket_text(self.target)}"
            return self.first
        if grasp is None:
            return self.first
        q = _state64(state)
        if self._inhand0 is None:
            s = self.memory.snap
            self._est.new_grasp()
            b, _ = self._est.bottom(s["q"][7:27])
            bottom = s["lw_pos"] + quat_matrix(s["lw_quat"]) @ b
            self._inhand0 = to_root(bottom, s)[:2] - grasp
        b, _ = self._est.bottom(q[7:27])
        bottom = np.asarray(poses["lw_pos"], np.float64) + quat_matrix(np.asarray(poses["lw_quat"], np.float64)) @ b
        self.shift = (to_root(bottom, poses)[:2] - kinematics.left_ee(q[:7])[:2]) - self._inhand0
        self.corrections += 1
        return f"{base.rstrip('.')}. {pocket_text(self.target - self.shift)}"

    def record(self) -> dict:
        """What run.json keeps of the hint."""
        f = (lambda v: None if v is None else [float(x) for x in v])
        return {"grasp_row": self.memory.row, "grasp_xy": f(self.memory.xy), "target_xy": f(self.target),
                "no_grasp": self.no_grasp, "corrections": self.corrections,
                "last_shift_mm": None if self.shift is None else [1e3 * float(x) for x in self.shift]}


class TwoRackPlaceHint:
    """Two racks: the place instruction's numbers for one run (module docstring). Call observe() on every row before
    the stage update, sentence() at every place query with the wrist camera's image of that query."""
    grid = TWO_RACKS

    def __init__(self, hole_a: tuple[int, int], hole_b: tuple[int, int]) -> None:
        self.hole_a, self.hole_b = tuple(hole_a), tuple(hole_b)
        self.row = -1
        self.memory = GraspMemory()
        self.mouth_a: np.ndarray | None = None        # hole A's mouth, robot frame x / y, at the first pick row
        self.mouth_b: np.ndarray | None = None        # hole B's mouth at the first place query
        self.no_grasp = False
        self.target: np.ndarray | None = None
        self.shift: np.ndarray | None = None          # the first target minus the latest one (x, y)
        self.est_shift: np.ndarray | None = None      # the finger-joint estimate's slip since the grasp (x, y)
        self.camera_offset: np.ndarray | None = None  # the latest camera bottom minus the estimate (x, y)
        self.corrections = 0
        self.camera_reads = 0
        self.camera_refused: dict[str, int] = {}
        self.first: str | None = None
        self._seat_s: float | None = None             # the bottom's coordinate along the fitted axis
        self._inhand0: np.ndarray | None = None
        self._est = TubeInHand()

    def observe(self, stage: str, state: ArrayLike, poses: dict) -> None:
        """One row (state = the 54 joint positions, poses = the session's poses, rack B's included) while `stage` is
        the stage before this row's update."""
        self.row += 1
        if stage != "pick":
            return
        if self.mouth_a is None:
            self.mouth_a = mouth_xy(self.hole_a, poses["rack_pos"], poses["rack_quat"], poses)
        self.memory.observe(self.row, _state64(state), poses)

    def _anchor(self) -> bool:
        """At the second place query: the along-axis coordinate that puts the grasp's bottom at SEAT_Z, and the bottom
        relative to the hand then. False when the axis lies too flat."""
        s = self.memory.snap
        Rw = quat_matrix(s["lw_quat"])
        self._est.new_grasp()
        p, a, _ = self._est.axis(s["q"][7:27])
        Rr = quat_matrix(s["root_quat"])
        c0, c1 = Rr.T @ (s["lw_pos"] + Rw @ p - s["root_pos"]), Rr.T @ (Rw @ a)
        if abs(float(c1[2])) < FLAT:
            return False
        self._seat_s = (SEAT_Z - float(c0[2])) / float(c1[2])
        self._inhand0 = to_root(s["lw_pos"] + Rw @ (p + self._seat_s * a), s)[:2] - self.memory.xy
        return True

    def sentence(self, base: str, state: ArrayLike, poses: dict, image: ArrayLike | None = None) -> str:
        """The place sentence for a query: `base` with the Pocket of the (corrected) target. image: the wrist camera's
        RGB image the policy gets with this query (None: no camera correction at this query)."""
        grasp = self.memory.xy
        if self.target is None:
            self.mouth_b = mouth_xy(self.hole_b, poses["rackb_pos"], poses["rackb_quat"], poses)
            self.no_grasp = grasp is None
            self.target = (self.mouth_a if grasp is None else grasp) + (self.mouth_b - self.mouth_a)
            self.first = f"{base.rstrip('.')}. {pocket_text(self.target, TWO_RACKS)}"
            return self.first
        if grasp is None:
            return self.first
        if self._inhand0 is None and not self._anchor():
            raise RuntimeError("place hint: the tube lies nearly flat in the hand, so its bottom cannot be found")
        q = _state64(state)
        b, _ = self._est.bottom(q[7:27], self._seat_s)
        bottom_w = np.asarray(poses["lw_pos"], np.float64) + quat_matrix(np.asarray(poses["lw_quat"], np.float64)) @ b
        est = to_root(bottom_w, poses)[:2]
        ee = kinematics.left_ee(q[:7])[:2]
        self.est_shift = (est - ee) - self._inhand0
        tgt = self.target - self.est_shift
        if image is not None:
            seen, why = tube_camera.seen_bottom(image, bottom_w, poses)
            if seen is None:
                self.camera_refused[why] = self.camera_refused.get(why, 0) + 1
            else:
                self.camera_offset = seen - est
                self.camera_reads += 1
        if self.camera_offset is not None:
            tgt = ee + self.mouth_b - (est + self.camera_offset)
        self.shift = self.target - tgt
        self.corrections += 1
        return f"{base.rstrip('.')}. {pocket_text(tgt, TWO_RACKS)}"

    def record(self) -> dict:
        """What run.json keeps of the hint."""
        f = (lambda v, k=1.0: None if v is None else [k * float(x) for x in v])
        return {"grasp_row": self.memory.row, "grasp_xy": f(self.memory.xy), "target_xy": f(self.target),
                "hole_a_xy": f(self.mouth_a), "hole_b_xy": f(self.mouth_b), "no_grasp": self.no_grasp,
                "seat_s_mm": None if self._seat_s is None else 1e3 * self._seat_s,
                "corrections": self.corrections,
                "camera_reads": self.camera_reads, "camera_refused": dict(self.camera_refused),
                "last_camera_offset_mm": f(self.camera_offset, 1e3), "last_estimate_shift_mm": f(self.est_shift, 1e3),
                "last_shift_mm": f(self.shift, 1e3)}
