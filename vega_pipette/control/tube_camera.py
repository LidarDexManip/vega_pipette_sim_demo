"""The tube bottom seen by the left wrist camera (two-rack task's place hint, control/place_hint.py).

The finger-joint estimate (control/tube_in_hand.py) gives a bottom; this module looks for the tube in the wrist
camera's 224 x 224 policy image and, when it can, returns the bottom the camera sees, as robot-frame x, y at the
estimate's height:
  mask      pixels whose OpenCV-style 8-bit HSV lies in TUBE_HSV (the tube's amber), then a 3 x 3 opening;
  blob      the largest 8-connected region, at least MIN_PX pixels (of equally large ones the one whose first 2 x 2
            pixel block comes first in a row-by-row scan, the order in which OpenCV numbers regions);
  end       the region's long axis (principal component) ends at the 1st and 99th percentiles of the pixels along it;
            the end nearer the estimate's projection is the bottom;
  refused   when that end is within BORDER_PX of the image edge, more than MAX_PX_FROM_EST from the estimate's
            projection, the estimate lies below Z_TOP (the tube is down in the rack and its bottom hidden), the camera
            ray is nearly horizontal, or the result lies more than GUARD_M from the estimate;
  ray       through the end pixel minus OFFSET_PX, cut at the estimate's height.
OFFSET_PX and Z_TOP were calibrated on runs with the simulator's true tube pose, before this rule was scored.
The image is 8-bit RGB; the HSV conversion, the opening and the labelling reproduce OpenCV's (cv2.cvtColor
COLOR_RGB2HSV, cv2.morphologyEx MORPH_OPEN, cv2.connectedComponentsWithStats) without depending on it.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage

from ..env.constants import PALM_CAM_APERTURE, PALM_CAM_FOCAL, PALM_CAM_POS, PALM_CAM_ROT, PALM_CAM_SIZE
from ..progress.geometry import quat_matrix

TUBE_HSV = ((15, 32), 70, 110)
"""Hue range (OpenCV's 0..179 scale), least saturation and least value (0..255) of a tube pixel."""
MIN_PX, BORDER_PX, MAX_PX_FROM_EST = 30, 4, 40
OFFSET_PX = (2.28, -0.56)
Z_TOP = 0.85
"""Robot-frame height (m) below which the bottom is inside the rack and not looked for."""
GUARD_M = 0.03
CAM_R = quat_matrix(PALM_CAM_ROT)
FX = PALM_CAM_SIZE * PALM_CAM_FOCAL / PALM_CAM_APERTURE
_SHIFT = 12
_V = np.arange(256)
_SDIV = np.where(_V > 0, np.rint((255 << _SHIFT) / np.maximum(_V, 1)), 0).astype(np.int64)
_HDIV = np.where(_V > 0, np.rint((180 << _SHIFT) / (6.0 * np.maximum(_V, 1))), 0).astype(np.int64)


def rgb_to_hsv8(img: ArrayLike) -> np.ndarray:
    """OpenCV's 8-bit RGB -> HSV (H 0..179, S and V 0..255), integer arithmetic as cv2.cvtColor does it."""
    a = np.asarray(img, np.int64)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    v = np.maximum(np.maximum(r, g), b)
    diff = v - np.minimum(np.minimum(r, g), b)
    s = (diff * _SDIV[v] + (1 << (_SHIFT - 1))) >> _SHIFT
    h = np.where(v == r, g - b, np.where(v == g, b - r + 2 * diff, r - g + 4 * diff))
    h = (h * _HDIV[diff] + (1 << (_SHIFT - 1))) >> _SHIFT
    h = np.where(h < 0, h + 180, h)
    return np.stack([h, s, v], -1).astype(np.uint8)


def tube_pixels(img: ArrayLike) -> np.ndarray | None:
    """(x, y) of every pixel of the largest tube-coloured region after the opening, or None when there is none."""
    hsv = rgb_to_hsv8(np.asarray(img)[..., :3])
    (h0, h1), s0, v0 = TUBE_HSV
    mask = (hsv[..., 0] >= h0) & (hsv[..., 0] <= h1) & (hsv[..., 1] >= s0) & (hsv[..., 2] >= v0)
    box = np.ones((3, 3), bool)
    mask = ndimage.binary_dilation(ndimage.binary_erosion(mask, box, border_value=1), box, border_value=0)
    lab, n = ndimage.label(mask, box)
    if n == 0:
        return None
    area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    ys, xs = np.nonzero(lab)
    first = np.full(n, np.iinfo(np.int64).max)
    np.minimum.at(first, lab[ys, xs] - 1, (ys // 2) * mask.shape[1] + xs // 2)
    tied = np.flatnonzero(area == area.max())
    j = 1 + int(tied[np.argmin(first[tied])])
    ys, xs = np.nonzero(lab == j)
    return np.stack([xs, ys], 1).astype(np.float64)


def camera_pose(lw_pos: ArrayLike, lw_quat: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """The wrist camera's position and rotation (OpenGL axes) in the world, from the left wrist's pose."""
    Rw = quat_matrix(lw_quat)
    return np.asarray(lw_pos, np.float64) + Rw @ np.asarray(PALM_CAM_POS), Rw @ CAM_R


def seen_bottom(img: ArrayLike, est_w: ArrayLike, poses: dict) -> tuple[np.ndarray | None, str | None]:
    """The tube bottom the camera sees (robot-frame x, y at the height of the estimate est_w, a world point), or None
    and why not. poses: lw_pos, lw_quat (the left wrist, which carries the camera), root_pos, root_quat."""
    Rr, r0 = quat_matrix(poses["root_quat"]), np.asarray(poses["root_pos"], np.float64)
    est_w = np.asarray(est_w, np.float64)
    est = Rr.T @ (est_w - r0)
    cp, cR = camera_pose(poses["lw_pos"], poses["lw_quat"])
    q = (est_w - cp) @ cR
    depth = max(-q[2], 1e-6)
    est_px = np.array([PALM_CAM_SIZE / 2 + FX * q[0] / depth, PALM_CAM_SIZE / 2 - FX * q[1] / depth])
    P = tube_pixels(img)
    if P is None:
        return None, "no tube-coloured region"
    if len(P) < MIN_PX:
        return None, "region too small"
    c = P.mean(0)
    _, V = np.linalg.eigh(np.cov((P - c).T))
    e = V[:, 1]
    t = (P - c) @ e
    ends = [c + np.percentile(t, 99) * e, c + np.percentile(t, 1) * e]
    end = ends[int(np.argmin([np.linalg.norm(x - est_px) for x in ends]))]
    if min(end[0], end[1], PALM_CAM_SIZE - 1 - end[0], PALM_CAM_SIZE - 1 - end[1]) < BORDER_PX:
        return None, "end at the image border"
    if np.linalg.norm(end - est_px) > MAX_PX_FROM_EST:
        return None, "end far from the estimate"
    if est[2] < Z_TOP:
        return None, "estimate below the rack top"
    u, v = end - np.asarray(OFFSET_PX)
    ray = Rr.T @ (cR @ np.array([(u - PALM_CAM_SIZE / 2) / FX, -(v - PALM_CAM_SIZE / 2) / FX, -1.0]))
    if abs(ray[2]) < 0.2:
        return None, "ray nearly horizontal"
    c0 = Rr.T @ (cp - r0)
    seen = c0 + (est[2] - c0[2]) / ray[2] * ray
    if np.linalg.norm((seen - est)[:2]) > GUARD_M:
        return None, "more than 30 mm from the estimate"
    return seen[:2], None
