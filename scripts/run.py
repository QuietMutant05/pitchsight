"""End-to-end: clip -> detections cache -> game state -> rendered tactics video.

Usage:
    python scripts/run.py input.mp4 output.mp4 \
        --pitch-model weights/pitch-keypoints-yolo26n.pt \
        [--detector yolo26m.pt] [--start 0 --end 750]
"""
import argparse
import os
import pickle
import subprocess
import sys
import time

import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pitchsight.analysis import build_state  # noqa: E402
from pitchsight.render import render  # noqa: E402


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--pitch-model", default=None, help="YOLO pose weights for the 32 pitch landmarks")
    ap.add_argument("--calib", default=None, help="optional JSON of hand-picked landmarks on one frame")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--detector", default="yolo26m.pt")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--note", default="")
    ap.add_argument("--credit", default="")
    ap.add_argument("--team-names", default="", help='kit colour to name, e.g. "Red=FC Barcelona,White=Opponent"')
    a = ap.parse_args()
    os.makedirs(a.cache_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.video))[0]
    det_path = os.path.join(a.cache_dir, f"{stem}_dets.npy")
    state_path = os.path.join(a.cache_dir, f"{stem}_state_{a.max_frames or 'all'}{'_calib' if a.calib else ''}{'_kp' if a.pitch_model else ''}.pkl")
    if not os.path.exists(det_path):
        log("detecting (cached for later runs)")
        subprocess.check_call([sys.executable, os.path.join(os.path.dirname(__file__), "cache_detections.py"),
                               a.video, det_path, "--model", a.detector])
    dets = np.load(det_path)
    if os.path.exists(state_path):
        with open(state_path, "rb") as fh:
            st = pickle.load(fh)
    else:
        seed = None
        if a.calib:
            import json
            import cv2
            c = json.load(open(a.calib))
            src = np.float32([p[0] for p in c["points"]])
            dst = np.float32([p[1] for p in c["points"]])
            seed = {"frame": c["frame"], "H": cv2.findHomography(src, dst, 0)[0]}
        pm = YOLO(a.pitch_model) if a.pitch_model else None
        st = build_state(a.video, dets, pm, log=log, seed=seed, max_frames=a.max_frames)
        with open(state_path, "wb") as fh:
            pickle.dump(st, fh)
    log(f"tracks/frame ~{np.mean([len(r) for r in st.tracks]):.1f}, passes {len(st.passes)}")
    tmp = a.out + ".raw.mp4"
    names = dict(kv.split("=", 1) for kv in a.team_names.split(",") if "=" in kv) or None
    render(a.video, st, tmp, title_note=a.note, credit=a.credit, start=a.start, end=a.end, log=log, team_names=names)
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-c:v", "libx264", "-crf", "21",
                           "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out])
    os.remove(tmp)
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
