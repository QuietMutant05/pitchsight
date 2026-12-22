"""Refine a homography by snapping the projected pitch template onto painted lines.

1. Find white line pixels on the grass (bright, unsaturated, next to green),
   with players masked out so white shirts don't attract the template.
2. Build a distance transform: every pixel's distance to the nearest line pixel.
3. Sample the pitch template (touchlines, halfway line, boxes, centre circle,
   penalty arcs) in metres, project it into the image, and solve for a small
   image-space correction homography that minimises the distance to the lines
   (robust least squares).

This removes the slow drift that frame-to-frame camera motion accumulates.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

from .pitch import PITCH


def _template(step: float = 0.75) -> np.ndarray:
    L, W = PITCH.length, PITCH.width
    segs = [((0, 0), (L, 0)), ((0, W), (L, W)), ((0, 0), (0, W)), ((L, 0), (L, W)), ((L / 2, 0), (L / 2, W))]
    for x0, sg in ((0, 1), (L, -1)):
        pb, gb = PITCH.penalty_box_length, PITCH.goal_box_length
        y1, y2 = (W - PITCH.penalty_box_width) / 2, (W + PITCH.penalty_box_width) / 2
        g1, g2 = (W - PITCH.goal_box_width) / 2, (W + PITCH.goal_box_width) / 2
        segs += [((x0, y1), (x0 + sg * pb, y1)), ((x0, y2), (x0 + sg * pb, y2)), ((x0 + sg * pb, y1), (x0 + sg * pb, y2)),
                 ((x0, g1), (x0 + sg * gb, g1)), ((x0, g2), (x0 + sg * gb, g2)), ((x0 + sg * gb, g1), (x0 + sg * gb, g2))]
    pts = []
    for a, b in segs:
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step))
        pts.append(np.linspace(a, b, n))
    r = PITCH.centre_circle_radius
    th = np.linspace(0, 2 * np.pi, int(2 * np.pi * r / step))
    pts.append(np.stack([L / 2 + r * np.cos(th), W / 2 + r * np.sin(th)], 1))
    # penalty arcs: the part of the 9.15 m circle around each spot outside the box
    for spot, sg in ((PITCH.penalty_spot_distance, 1), (L - PITCH.penalty_spot_distance, -1)):
        th = np.linspace(-np.pi / 2, np.pi / 2, 40)
        arc = np.stack([spot + sg * r * np.cos(th), W / 2 + r * np.sin(th)], 1)
        keep = (arc[:, 0] > PITCH.penalty_box_length) if sg > 0 else (arc[:, 0] < L - PITCH.penalty_box_length)
        pts.append(arc[keep])
    return np.concatenate(pts).astype(np.float32)


TEMPLATE = _template()


def line_distance_map(frame: np.ndarray, person_boxes: np.ndarray, clip: float = 25.0) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (30, 50, 40), (90, 255, 230))
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    near_grass = cv2.dilate(grass, np.ones((9, 9), np.uint8))
    white = cv2.inRange(hsv, (0, 0, 165), (180, 70, 255))
    # thin bright structures only (lines are a few px wide); a top-hat drops big bright blobs
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
    lines = (white > 0) & (near_grass > 0) & (tophat > 25)
    for x1, y1, x2, y2 in person_boxes.astype(int):
        lines[max(0, y1 - 6): y2 + 10, max(0, x1 - 6): x2 + 6] = False
    h, w = gray.shape
    lines[: int(h * 0.12), int(w * 0.6):] = False   # score bug area
    mask = np.where(lines, 0, 255).astype(np.uint8)
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    return np.minimum(dt, clip)


def _sample(dt: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h, w = dt.shape
    x = np.clip(pts[:, 0], 0, w - 1.001)
    y = np.clip(pts[:, 1], 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    v = (dt[y0, x0] * (1 - fx) * (1 - fy) + dt[y0, x0 + 1] * fx * (1 - fy)
         + dt[y0 + 1, x0] * (1 - fx) * fy + dt[y0 + 1, x0 + 1] * fx * fy)
    return v


def refine(H_img2pitch: np.ndarray, frame: np.ndarray, person_boxes: np.ndarray):
    """Return (refined H, mean line distance before, after) or (None, before, None) if it fails."""
    h, w = frame.shape[:2]
    dt = line_distance_map(frame, person_boxes)
    Hi = np.linalg.inv(H_img2pitch)
    img = cv2.perspectiveTransform(TEMPLATE.reshape(-1, 1, 2), Hi).reshape(-1, 2)
    vis = (img[:, 0] > 5) & (img[:, 0] < w - 5) & (img[:, 1] > h * 0.22) & (img[:, 1] < h * 0.95)
    if vis.sum() < 80:
        return None, None, None
    p = img[vis]
    # work in normalised coordinates for a well-conditioned correction
    s = np.array([w, h], np.float32)
    pn = p / s

    def warp(params, q):
        C = np.array([[1 + params[0], params[1], params[2]],
                      [params[3], 1 + params[4], params[5]],
                      [params[6], params[7], 1.0]])
        qh = np.concatenate([q, np.ones((len(q), 1))], 1) @ C.T
        return qh[:, :2] / qh[:, 2:3]

    def resid(params):
        return _sample(dt, warp(params, pn) * s) / 25.0

    before = float(_sample(dt, p).mean())
    sol = least_squares(resid, np.zeros(8), loss="soft_l1", f_scale=0.2, max_nfev=60,
                        x_scale=[0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.05, 0.05])
    after = float(_sample(dt, warp(sol.x, pn) * s).mean())
    if not np.isfinite(after) or after > before - 0.2:
        return None, before, after
    c = sol.x
    C = np.array([[1 + c[0], c[1], c[2]], [c[3], 1 + c[4], c[5]], [c[6], c[7], 1.0]])
    S = np.diag([w, h, 1.0])
    C_px = S @ C @ np.linalg.inv(S)          # correction in pixel coordinates: old img -> new img
    H_new = H_img2pitch @ np.linalg.inv(C_px)
    return H_new / H_new[2, 2], before, after
