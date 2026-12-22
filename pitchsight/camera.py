"""Camera motion between frames, used to keep the homography steady.

The learned pitch-landmark model gives a fresh homography when it sees enough
landmarks. Between those frames (or when it is unsure) we carry the last good
homography forward with the frame-to-frame camera motion, estimated from ORB
features on the grass and stands with players masked out.
"""
from __future__ import annotations

import cv2
import numpy as np


class CameraMotion:
    def __init__(self, n_features: int = 1500):
        self.orb = cv2.ORB_create(n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.prev = None  # (keypoints, descriptors)

    def step(self, frame: np.ndarray, person_boxes: np.ndarray) -> np.ndarray | None:
        """Return the 3x3 homography mapping the previous frame's pixels to this frame's pixels."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in person_boxes.astype(int):
            cv2.rectangle(mask, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), 0, -1)
        # broadcast overlays (score bug, watermark) do not move with the camera
        h, w = gray.shape
        mask[: int(h * 0.12), int(w * 0.6):] = 0
        mask[int(h * 0.88):, int(w * 0.65):] = 0
        kp, des = self.orb.detectAndCompute(gray, mask)
        M = None
        if self.prev is not None and des is not None and self.prev[1] is not None and len(kp) > 20:
            matches = self.matcher.match(self.prev[1], des)
            if len(matches) > 20:
                src = np.float32([self.prev[0][m.queryIdx].pt for m in matches])
                dst = np.float32([kp[m.trainIdx].pt for m in matches])
                M, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
                if M is not None and (inl is None or inl.sum() < 15):
                    M = None
        self.prev = (kp, des)
        return M


def propagate(H_prev_img2pitch: np.ndarray, M_prev2cur: np.ndarray) -> np.ndarray:
    """img->pitch homography for the current frame from the previous one and camera motion."""
    return H_prev_img2pitch @ np.linalg.inv(M_prev2cur)
