"""Measure homography accuracy against a hand-calibrated check frame.

Reports how far (in pitch metres) the pipeline's homography puts each hand-picked
landmark, and the mean disagreement over a grid covering the visible pitch.
"""
import argparse
import json
import os
import pickle
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pitchsight.pitch import homography_disagreement, to_pitch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("check")
    a = ap.parse_args()
    st = pickle.load(open(a.state, "rb"))
    c = json.load(open(a.check))
    src = np.float32([p[0] for p in c["points"]])
    dst = np.float32([p[1] for p in c["points"]])
    H_ref = cv2.findHomography(src, dst, 0)[0]
    fit = np.linalg.norm(to_pitch(H_ref, src) - dst, axis=1)
    H = st.H[c["frame"]]
    err = np.linalg.norm(to_pitch(H, src) - dst, axis=1)
    grid = homography_disagreement(H, H_ref, st.frame_shape)
    print(json.dumps({
        "frame": c["frame"],
        "seconds": round(c["frame"] / st.fps, 1),
        "hand_fit_mean_m": round(float(fit.mean()), 2),
        "landmark_error_mean_m": round(float(err.mean()), 2),
        "landmark_error_max_m": round(float(err.max()), 2),
        "grid_disagreement_mean_m": round(grid, 2),
        "homography_sources": {k: st.h_source.count(k) for k in set(st.h_source)},
    }, indent=2))


if __name__ == "__main__":
    main()
