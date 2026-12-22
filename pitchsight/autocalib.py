"""Automatic pitch calibration for a broadcast main camera, with no clicks.

Idea: the main broadcast camera sits high in the stand on the halfway side of
the pitch and only pans, tilts and zooms. So instead of hand-picking points we
search over a small physical camera model:

    camera position  (x, behind the near touchline, height)
    where it looks   (a target point on the pitch)
    zoom             (focal length in pixels)

Each hypothesis is projected onto the frame and scored by how well the pitch
template lands on the painted white lines (chamfer distance on the line map).
The best few are refined with the same robust line-snapping solver used for
tracking, and the winner is checked in both directions: template -> lines and
lines -> template, so a hypothesis can't win by squeezing the pitch into a
corner of the image.

Optionally the pitch-landmark model adds its own proposals (and their
left/right mirror, which fixes the common half-swap mistake).
"""
from __future__ import annotations

import cv2
import numpy as np

from .lines import TEMPLATE, _sample, line_distance_map, refine
from .pitch import PITCH, estimate_homography, homography_is_sane


def _look_at(C: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Rotation (world->camera) for cameras at C looking at targets T, no roll. Shapes (N, 3)."""
    z = T - C
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    # pitch axes: x along the length, y towards the near (camera) touchline, so z points DOWN
    up = np.array([0.0, 0.0, -1.0])
    x = np.cross(z, up)          # camera right
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)           # camera down
    return np.stack([x, y, z], axis=1)  # rows are camera axes


def _hypotheses():
    rows = []
    for cx in (42.0, 52.5, 63.0):
        for d in (15.0, 25.0, 40.0):
            for h in (10.0, 16.0, 25.0):
                for tx in np.arange(5, 101, 5.0):
                    for ty in np.arange(8, 61, 6.0):
                        rows.append((cx, PITCH.width + d, -h, tx, ty))  # z down: height is negative z
    return np.array(rows)


HYP = _hypotheses()
FOCALS = np.geomspace(700, 6000, 16)


def _homographies(params: np.ndarray, f: np.ndarray, w: int, h: int) -> np.ndarray:
    """pitch(x, y, 1) -> image homographies, shape (N, 3, 3)."""
    C = params[:, :3]
    T = np.concatenate([params[:, 3:5], np.zeros((len(params), 1))], 1)
    R = _look_at(C, T)
    t = -np.einsum("nij,nj->ni", R, C)
    K = np.zeros((len(params), 3, 3))
    K[:, 0, 0] = f
    K[:, 1, 1] = f
    K[:, 0, 2] = w / 2
    K[:, 1, 2] = h / 2
    K[:, 2, 2] = 1
    P = np.concatenate([R[:, :, 0:1], R[:, :, 1:2], t[:, :, None]], 2)  # columns for X, Y and translation
    return K @ P


def _score_batch(Hs: np.ndarray, dt: np.ndarray, w: int, h: int, sub: np.ndarray):
    pts = np.concatenate([sub, np.ones((len(sub), 1))], 1)          # (M, 3)
    proj = np.einsum("nij,mj->nmi", Hs, pts)                          # (N, M, 3)
    zc = proj[..., 2]
    uv = proj[..., :2] / np.where(np.abs(zc) < 1e-6, 1e-6, zc)[..., None]
    vis = (zc > 0) & (uv[..., 0] > 5) & (uv[..., 0] < w - 5) & (uv[..., 1] > h * 0.22) & (uv[..., 1] < h * 0.95)
    nvis = vis.sum(1)
    d = _sample(dt, uv.reshape(-1, 2)).reshape(uv.shape[:2])
    hit = np.where(vis, np.exp(-(d / 4.0) ** 2), 0).sum(1)
    mean_d = np.where(nvis > 0, np.where(vis, d, 0).sum(1) / np.maximum(nvis, 1), 99)
    score = hit / np.sqrt(np.maximum(nvis, 1)) * (nvis > 60)
    return score, mean_d, nvis


def _coverage(H_img2pitch: np.ndarray, line_mask: np.ndarray) -> float:
    """Share of detected line pixels that lie within 4 px of the projected template."""
    h, w = line_mask.shape
    tpl = np.zeros((h, w), np.uint8)
    img = cv2.perspectiveTransform(TEMPLATE.reshape(-1, 1, 2), np.linalg.inv(H_img2pitch)).reshape(-1, 2)
    for p, q in zip(img[:-1], img[1:]):
        if np.hypot(*(p - q)) < 40 and np.all(np.isfinite(p)) and np.all(np.isfinite(q)):
            cv2.line(tpl, tuple(p.astype(int)), tuple(q.astype(int)), 255, 1)
    near = cv2.dilate(tpl, np.ones((9, 9), np.uint8)) > 0
    lm = line_mask > 0
    lm[: int(h * 0.22)] = False      # same region the template is scored on
    lm[int(h * 0.95):] = False
    return float((lm & near).sum() / max(1, lm.sum()))


def auto_calibrate(frame: np.ndarray, person_boxes: np.ndarray, pitch_model=None, top_k: int = 20, log=None,
                   min_coverage: float = 0.4, max_line_dist: float = 9.0):
    """Return (H_img2pitch, info) or (None, info)."""
    h, w = frame.shape[:2]
    dt = line_distance_map(frame, person_boxes)
    line_mask = (dt < 1).astype(np.uint8)
    sub = TEMPLATE[::3].astype(np.float64)

    cands = []
    for f in FOCALS:
        Hs = _homographies(HYP, np.full(len(HYP), f), w, h)
        score, mean_d, nvis = _score_batch(Hs, dt, w, h, sub)
        best = np.argsort(-score)[:top_k]
        for i in best:
            if score[i] > 0:
                cands.append((score[i], Hs[i]))
    cands.sort(key=lambda c: -c[0])
    seeds = []
    for _, H_p2i in cands[: top_k * 2]:
        try:
            seeds.append(("search", np.linalg.inv(H_p2i)))
        except np.linalg.LinAlgError:
            pass

    if pitch_model is not None:
        r = pitch_model.predict(frame, imgsz=640, conf=0.25, verbose=False)[0]
        if r.keypoints is not None and r.keypoints.data.shape[0] > 0:
            k = r.keypoints.data[0].cpu().numpy()
            H, _ = estimate_homography(k, conf_thr=0.4)
            if H is not None:
                seeds.append(("landmarks", H))
                M = np.array([[-1, 0, PITCH.length], [0, 1, 0], [0, 0, 1.0]])  # mirror left/right halves
                seeds.append(("landmarks-mirrored", M @ H))

    best, best_val, best_info = None, -1.0, {}
    for src, H in seeds:
        Hc = H / H[2, 2]
        for _ in range(6):
            Hn, before, after = refine(Hc, frame, person_boxes)
            if Hn is None:
                break
            Hc = Hn
        if not homography_is_sane(Hc, frame.shape):
            continue
        img = cv2.perspectiveTransform(TEMPLATE.reshape(-1, 1, 2), np.linalg.inv(Hc)).reshape(-1, 2)
        vis = (img[:, 0] > 5) & (img[:, 0] < w - 5) & (img[:, 1] > h * 0.22) & (img[:, 1] < h * 0.95)
        if vis.sum() < 80:
            continue
        mean_d = float(_sample(dt, img[vis]).mean())
        cov = _coverage(Hc, line_mask)
        val = cov * np.exp(-mean_d / 6.0)
        if val > best_val:
            best, best_val = Hc, val
            best_info = {"source": src, "line_dist_px": round(mean_d, 2), "line_coverage": round(cov, 3),
                         "score": round(float(val), 3)}
    if log:
        log(f"auto-calibration: {best_info}")
    best_info["H"] = best
    if best is None or best_info.get("line_coverage", 0) < min_coverage or best_info.get("line_dist_px", 99) > max_line_dist:
        return None, best_info
    return best, best_info
