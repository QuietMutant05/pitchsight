"""Full-pitch fixed camera or stitched panorama -> game state, runs and playbook.

    python scripts/run_wide.py match.mp4 configs/soccertrackv2.json out/

The camera never moves, so the pitch is mapped once from the landmarks in the config
(4 or more for a flat view, 8 or more for a panorama). Writes state.pkl, runs.json and playbook.txt.
"""
import argparse
import json
import os
import pickle
import sys

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pitchsight.analysis import build_state  # noqa: E402
from pitchsight.focus import all_reports  # noqa: E402
from pitchsight.panorama import PanoramaCamera  # noqa: E402
from pitchsight.playbook import as_text, build_playbook  # noqa: E402
from pitchsight.render import team_display_names  # noqa: E402
from pitchsight.wide import clean_balls, detect_wide  # noqa: E402


def camera_from(cfg: dict):
    img, pitch = [p[0] for p in cfg["points"]], [p[1] for p in cfg["points"]]
    if cfg["camera"] == "panorama":
        cam, mean, worst = PanoramaCamera.fit(img, pitch, *cfg["size"])
        print(f"panorama fitted: {mean:.1f} px mean error, {worst:.1f} px worst")
        return cam
    return cv2.findHomography(np.float32(img), np.float32(pitch), 0)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--detector", default="yolo26s.pt")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    os.makedirs(a.out, exist_ok=True)
    det = os.path.join(a.out, "dets.npy")
    if not os.path.exists(det):
        np.save(det, detect_wide(YOLO(a.detector), a.video, cfg["tiles"], log=print))
    dets = np.load(det)
    fps = cv2.VideoCapture(a.video).get(cv2.CAP_PROP_FPS) or 25.0
    st = build_state(a.video, clean_balls(dets, fps), None, fixed=camera_from(cfg))
    with open(os.path.join(a.out, "state.pkl"), "wb") as fh:
        pickle.dump(st, fh)
    names = team_display_names(st)
    reports = all_reports(st, names)
    with open(os.path.join(a.out, "runs.json"), "w") as fh:
        json.dump(reports, fh, indent=1)
    text = as_text(build_playbook(st, names, reports=reports))
    with open(os.path.join(a.out, "playbook.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
