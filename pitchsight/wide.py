"""Detection for wide, fixed cameras that show the whole pitch in one very wide frame.

On a 4K to 6.5K panorama the far players are only 12 x 30 px, and shrinking the
frame to the detector's input size makes them vanish. So the pitch is cut into
overlapping tiles (the far band is enlarged), each tile is detected on its own,
and duplicates from the overlaps are merged.

A fixed camera has one more trap: spare balls lying beside the pitch. A ball
that sits on the same few pixels for a large part of the clip isn't the match
ball, so it is dropped. Even so a 6 px ball is often missed: check `focus.ball_usable` before
trusting anything that needs it.
"""
from __future__ import annotations

import cv2
import numpy as np

COCO_PERSON, COCO_BALL = 0, 32


def tile_rows(rows: list[dict]) -> list[list[tuple]]:
    """[{x0, x1, y, w, h, step, zoom}] -> per row a list of (x, y, w, h, zoom)."""
    out = []
    for r in rows:
        xs = list(range(r["x0"], max(r["x0"] + 1, r["x1"] - r["w"]), r["step"])) + [max(r["x0"], r["x1"] - r["w"])]
        out.append([(x, r["y"], r["w"], r["h"], float(r.get("zoom", 1))) for x in dict.fromkeys(xs)])
    return out


def merge(boxes: np.ndarray, thr: float = 0.6) -> np.ndarray:
    """Greedy NMS on intersection over the SMALLER box, so a player cut by a tile edge is merged too.
    boxes rows: x1, y1, x2, y2, conf, ..."""
    order = np.argsort(-boxes[:, 4])
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(i)
        iw = np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0])
        ih = np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1])
        inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
        order = rest[inter / np.minimum(area[i], area[rest]) < thr]
    return boxes[keep]


def detect_wide(model, video_path: str, rows: list[dict], ignore: list | None = None, conf: float = 0.15,
                log=None) -> np.ndarray:
    """Same output as scripts/cache_detections.py: frame, x1, y1, x2, y2, conf, is_ball."""
    cap = cv2.VideoCapture(video_path)
    out, f = [], 0
    trows = tile_rows(rows)
    while True:
        ok, im = cap.read()
        if not ok:
            break
        found = {COCO_PERSON: [], COCO_BALL: []}
        for tr in trows:
            crops = [im[y:y + h, x:x + w] for x, y, w, h, _ in tr]
            z = tr[0][4]
            if z != 1:
                crops = [cv2.resize(c, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC) for c in crops]
            hh, ww = crops[0].shape[:2]
            size = (int(np.ceil(hh / 32) * 32), int(np.ceil(ww / 32) * 32))
            for (x, y, w, h, _), r in zip(tr, model.predict(crops, imgsz=size, conf=conf, verbose=False,
                                                            classes=[COCO_PERSON, COCO_BALL])):
                b = r.boxes
                for box, c, k in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
                    found[int(k)].append([*(box / z + [x, y, x, y]), c])
        for k, bs in found.items():
            if not bs:
                continue
            for b in merge(np.array(bs)):
                cx, cy = (b[0] + b[2]) / 2, b[3]
                if any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in (ignore or [])):
                    continue
                out.append([f, *b, 1 if k == COCO_BALL else 0])
        f += 1
        if log and f % 25 == 0:
            log(f"frame {f}")
    cap.release()
    return np.array(out, np.float32).reshape(-1, 7)


def clean_balls(dets: np.ndarray, fps: float, parked_s: float = 3.0, cell: float = 6.0, reach: float = 70.0) -> np.ndarray:
    """Remove ball detections that can't be the match ball: one that sits on the same spot for more
    than `parked_s` seconds in all (a spare ball, a white mark), or a lone flash with no other
    detection within `reach` pixels in the three frames either side."""
    ball = np.flatnonzero(dets[:, 6] == 1)
    f = dets[ball, 0]
    c = np.stack([(dets[ball, 1] + dets[ball, 3]) / 2, (dets[ball, 2] + dets[ball, 4]) / 2], 1)
    far = np.linalg.norm(c[:, None] - c[None], axis=2)
    parked = np.array([len(np.unique(f[d < cell])) > parked_s * fps for d in far], bool)
    dt = np.abs(f[:, None] - f[None])
    near = (dt > 0) & (dt <= 3) & (far < reach) & ~parked[None]
    return np.delete(dets, ball[parked | ~near.any(1)], axis=0)
