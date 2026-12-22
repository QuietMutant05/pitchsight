"""Pixel <-> pitch mapping for a stitched panoramic camera.

A homography assumes straight lines stay straight. A panorama wraps the view
around a cylinder, so the touchlines bend and no homography fits. Here a pixel
is first turned back into the direction it was seen from,

    angle = (x - cx) / f        ray = (sin angle, (y - cy) / f, cos angle)

and the pitch plane is a homography of that RAY instead of the pixel. That is
three lens numbers plus the usual eight, solved together from a handful of
pitch landmarks (corners, box corners, halfway line).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

_C, _S = np.array([52.5, 34.0]), 50.0    # keeps the pitch side of the fit well scaled


class PanoramaCamera:
    def __init__(self, cx: float, cy: float, f: float, G: np.ndarray):
        self.cx, self.cy, self.f = float(cx), float(cy), float(f)
        self.G = np.asarray(G, float)             # scaled pitch (x, y, 1) -> ray
        self.Gi = np.linalg.inv(self.G)

    def to_pitch(self, px) -> np.ndarray:
        px = np.asarray(px, float).reshape(-1, 2)
        a = (px[:, 0] - self.cx) / self.f
        ray = np.stack([np.sin(a), (px[:, 1] - self.cy) / self.f, np.cos(a)], 1)
        p = ray @ self.Gi.T
        return p[:, :2] / p[:, 2:3] * _S + _C

    def to_image(self, xy) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2)
        r = np.c_[(xy - _C) / _S, np.ones(len(xy))] @ self.G.T
        n = np.hypot(r[:, 0], r[:, 2])
        return np.stack([self.cx + self.f * np.arctan2(r[:, 0], r[:, 2]), self.cy + self.f * r[:, 1] / n], 1)

    @classmethod
    def fit(cls, img_pts, pitch_pts, width: int, height: int):
        """Least-squares fit from 8 or more landmarks. Returns (camera, mean error px, max error px)."""
        I, W = np.asarray(img_pts, float), np.asarray(pitch_pts, float)
        if len(I) < 8:
            raise ValueError("a panorama needs at least 8 landmarks spread over the pitch")
        q = np.c_[(W - _C) / _S, np.ones(len(W))]

        def unpack(x):
            return cls(x[0] * 1000, x[1] * 1000, x[2] * 1000, np.append(x[3:], 1).reshape(3, 3))

        best = None
        for f in (0.25, 0.32, 0.42, 0.54):            # focal length guesses, as a share of the width
            for cy in (0.0, 0.3, 0.6):
                l = np.array([width / 2, cy * height, f * width])
                a = (I[:, 0] - l[0]) / l[2]
                R = np.stack([np.sin(a), (I[:, 1] - l[1]) / l[2], np.cos(a)], 1)
                A = []
                for r, w in zip(R, q):
                    A += [np.r_[0 * w, -r[2] * w, r[1] * w], np.r_[r[2] * w, 0 * w, -r[0] * w]]
                G = np.linalg.svd(np.array(A))[2][-1]
                try:
                    s = least_squares(lambda x: (unpack(x).to_image(W) - I).ravel(), np.r_[l / 1000, G[:8] / G[8]],
                                      loss="soft_l1", f_scale=5, x_scale="jac", max_nfev=300)
                except (np.linalg.LinAlgError, ValueError):
                    continue
                e = np.linalg.norm(unpack(s.x).to_image(W) - I, axis=1)
                if best is None or e.mean() < best[1]:
                    best = (unpack(s.x), float(e.mean()), float(e.max()))
        return best
