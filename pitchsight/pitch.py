"""Pitch model: the 32 landmark points and the camera-to-pitch homography.

Coordinates are in metres on a 105 m x 68 m pitch. x runs along the length
(goal to goal), y across the width. The 32-point order matches the Roboflow
football-field-detection dataset (CC BY 4.0) and the point layout in
roboflow/sports (MIT), rescaled here to a standard 105 x 68 pitch.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Pitch:
    length: float = 105.0
    width: float = 68.0
    penalty_box_width: float = 40.32
    penalty_box_length: float = 16.5
    goal_box_width: float = 18.32
    goal_box_length: float = 5.5
    centre_circle_radius: float = 9.15
    penalty_spot_distance: float = 11.0

    @property
    def vertices(self) -> np.ndarray:
        L, W = self.length, self.width
        pbw, pbl = self.penalty_box_width, self.penalty_box_length
        gbw, gbl = self.goal_box_width, self.goal_box_length
        r, ps = self.centre_circle_radius, self.penalty_spot_distance
        pts = [
            (0, 0), (0, (W - pbw) / 2), (0, (W - gbw) / 2), (0, (W + gbw) / 2),
            (0, (W + pbw) / 2), (0, W),
            (gbl, (W - gbw) / 2), (gbl, (W + gbw) / 2),
            (ps, W / 2),
            (pbl, (W - pbw) / 2), (pbl, (W - gbw) / 2), (pbl, (W + gbw) / 2), (pbl, (W + pbw) / 2),
            (L / 2, 0), (L / 2, W / 2 - r), (L / 2, W / 2 + r), (L / 2, W),
            (L - pbl, (W - pbw) / 2), (L - pbl, (W - gbw) / 2), (L - pbl, (W + gbw) / 2), (L - pbl, (W + pbw) / 2),
            (L - ps, W / 2),
            (L - gbl, (W - gbw) / 2), (L - gbl, (W + gbw) / 2),
            (L, 0), (L, (W - pbw) / 2), (L, (W - gbw) / 2), (L, (W + gbw) / 2), (L, (W + pbw) / 2), (L, W),
            (L / 2 - r, W / 2), (L / 2 + r, W / 2),
        ]
        return np.array(pts, dtype=np.float32)

    def contains(self, xy: np.ndarray, margin: float = 3.0) -> np.ndarray:
        xy = np.atleast_2d(xy)
        return (
            (xy[:, 0] > -margin) & (xy[:, 0] < self.length + margin)
            & (xy[:, 1] > -margin) & (xy[:, 1] < self.width + margin)
        )


PITCH = Pitch()


def estimate_homography(keypoints: np.ndarray, conf_thr: float = 0.5, min_points: int = 4):
    """keypoints: (32, 3) array of x, y, confidence in image pixels.

    Returns (H, n_points) where H maps image pixels to pitch metres, or (None, n).
    """
    if keypoints is None or len(keypoints) != 32:
        return None, 0
    mask = keypoints[:, 2] > conf_thr
    n = int(mask.sum())
    if n < min_points:
        return None, n
    src = keypoints[mask, :2].astype(np.float32)
    dst = PITCH.vertices[mask]
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 1.5)
    if H is None:
        return None, n
    n_in = int(inliers.sum()) if inliers is not None else n
    if n_in < min_points:
        return None, n_in
    return H, n_in


def reprojection_error(H: np.ndarray, keypoints: np.ndarray, conf_thr: float = 0.5) -> float:
    """Mean distance in metres between projected detected landmarks and their true pitch positions."""
    mask = keypoints[:, 2] > conf_thr
    if mask.sum() == 0:
        return float("inf")
    proj = to_pitch(H, keypoints[mask, :2])
    return float(np.median(np.linalg.norm(proj - PITCH.vertices[mask], axis=1)))


def homography_disagreement(Ha: np.ndarray, Hb: np.ndarray, frame_shape) -> float:
    """Mean distance in metres between where two homographies put a grid of lower-frame pixels."""
    h, w = frame_shape[:2]
    xs, ys = np.meshgrid(np.linspace(0.1 * w, 0.9 * w, 5), np.linspace(0.35 * h, 0.85 * h, 4))
    grid = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    return float(np.linalg.norm(to_pitch(Ha, grid) - to_pitch(Hb, grid), axis=1).mean())


def to_pitch(H, pts: np.ndarray) -> np.ndarray:
    """Image pixels -> pitch metres. H is a 3x3 homography or a PanoramaCamera."""
    if hasattr(H, "to_pitch"):
        return H.to_pitch(pts)
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2), np.float32)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def to_image(H, pts: np.ndarray) -> np.ndarray:
    if hasattr(H, "to_image"):
        return H.to_image(pts)
    return to_pitch(np.linalg.inv(H), pts)


def homography_is_sane(H: np.ndarray, frame_shape) -> bool:
    """Reject homographies that put the visible bottom of the frame far off the pitch."""
    h, w = frame_shape[:2]
    probe = np.array([[w * 0.5, h * 0.75], [w * 0.2, h * 0.6], [w * 0.8, h * 0.6]], np.float32)
    p = to_pitch(H, probe)
    return bool(np.all(PITCH.contains(p, margin=25.0)))
