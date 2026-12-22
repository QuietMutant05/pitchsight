"""Pitch control: which team would win the race to each part of the pitch.

A simplified version of the time-to-intercept model (Spearman 2017; Fernandez &
Bornn 2018). For every 1.5 m cell we estimate how long each player needs to get
there: a short reaction time during which they keep their current velocity,
then a straight run at a top speed. The team whose nearest player arrives
first controls the cell, smoothed with a logistic so near-ties read as
contested.

Only the part of the pitch the camera can see is scored, because players off
screen are unknown.
"""
from __future__ import annotations

import numpy as np

from .pitch import PITCH

REACTION_S = 0.7
MAX_SPEED = 5.0      # m/s, a jog-to-sprint average for the race
SIGMA_S = 0.45       # uncertainty in arrival time; larger = softer boundaries
CELL = 1.5

_xs = np.arange(CELL / 2, PITCH.length, CELL)
_ys = np.arange(CELL / 2, PITCH.width, CELL)
GX, GY = np.meshgrid(_xs, _ys)               # (ny, nx)
GRID = np.stack([GX.ravel(), GY.ravel()], 1)


def arrival_times(xy: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(P, 2) positions and velocities -> (P, cells) arrival times in seconds."""
    start = xy + v * REACTION_S
    d = np.linalg.norm(GRID[None, :, :] - start[:, None, :], axis=2)
    return REACTION_S + d / MAX_SPEED


def control(xy_a, v_a, xy_b, v_b) -> np.ndarray:
    """Probability that team A controls each cell, shape (ny, nx). nan where nobody is known."""
    if len(xy_a) == 0 or len(xy_b) == 0:
        return np.full(GX.shape, np.nan)
    ta = arrival_times(np.asarray(xy_a), np.asarray(v_a)).min(0)
    tb = arrival_times(np.asarray(xy_b), np.asarray(v_b)).min(0)
    p = 1.0 / (1.0 + np.exp(-(tb - ta) / SIGMA_S))
    return p.reshape(GX.shape)


def visible_mask(H_img2pitch: np.ndarray, frame_shape) -> np.ndarray:
    """Cells of the pitch inside the camera view, shape (ny, nx)."""
    import cv2

    if hasattr(H_img2pitch, "to_pitch"):      # a panorama sees the whole pitch
        return np.ones(GX.shape, bool)
    h, w = frame_shape[:2]
    corners = np.float32([[0, h * 0.2], [w, h * 0.2], [w, h], [0, h]]).reshape(-1, 1, 2)
    depth = np.c_[corners.reshape(-1, 2), np.ones(4)] @ H_img2pitch[2]
    if depth.min() * depth.max() <= 0:       # the view reaches the horizon: test each cell in the image instead
        uv = cv2.perspectiveTransform(GRID.reshape(-1, 1, 2).astype(np.float32), np.linalg.inv(H_img2pitch)).reshape(-1, 2)
        return ((uv[:, 0] > 0) & (uv[:, 0] < w) & (uv[:, 1] > 0) & (uv[:, 1] < h)).reshape(GX.shape)
    poly = cv2.perspectiveTransform(corners, H_img2pitch).reshape(-1, 2)
    path_ok = np.isfinite(poly).all()
    if not path_ok:
        return np.zeros(GX.shape, bool)
    from matplotlib.path import Path

    return Path(poly).contains_points(GRID).reshape(GX.shape)
