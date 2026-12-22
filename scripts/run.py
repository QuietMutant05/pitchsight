"""End-to-end: clip -> detections cache -> game state -> rendered tactics video.

Usage:
    python scripts/run.py input.mp4 output.mp4 \
        --pitch-model weights/pitch-keypoints-yolo26n.pt \
        [--detector yolo26m.pt] [--start 0 --end 750]
"""
import argparse
import json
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
    ap.add_argument("--no-auto", action="store_true", help="disable automatic pitch calibration")
    ap.add_argument("--analyze-only", action="store_true", help="build and cache the game state, skip rendering")
    ap.add_argument("--no-jersey", action="store_true", help="skip jersey-number reading")
    ap.add_argument("--roster", default=None, help="CSV with team,number,name to show names instead of numbers")
    ap.add_argument("--no-llm", action="store_true", help="write commentary from templates instead of Claude")
    ap.add_argument("--detector", default="yolo26m.pt")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--focus", type=int, default=None, help="player (tracker ID) to follow; default: the best run in the clip")
    ap.add_argument("--note", default="")
    ap.add_argument("--credit", default="")
    ap.add_argument("--team-names", default="", help='kit colour to name, e.g. "Red=FC Barcelona,White=Opponent"')
    a = ap.parse_args()
    os.makedirs(a.cache_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.video))[0]
    det_path = os.path.join(a.cache_dir, f"{stem}_dets.npy")
    state_path = os.path.join(a.cache_dir, f"{stem}_state_{a.max_frames or 'all'}{'_calib' if a.calib else ''}{'_kp' if a.pitch_model else ''}{'' if a.no_auto or a.calib else '_auto'}.pkl")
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
            import cv2
            c = json.load(open(a.calib))
            src = np.float32([p[0] for p in c["points"]])
            dst = np.float32([p[1] for p in c["points"]])
            seed = {"frame": c["frame"], "H": cv2.findHomography(src, dst, 0)[0]}
        pm = YOLO(a.pitch_model) if a.pitch_model else None
        st = build_state(a.video, dets, pm, log=log, seed=seed, max_frames=a.max_frames, auto=not a.no_auto)
        with open(state_path, "wb") as fh:
            pickle.dump(st, fh)
    log(f"tracks/frame ~{np.mean([len(r) for r in st.tracks]):.1f}, passes {len(st.passes)}")
    if a.analyze_only:
        log(f"state cached at {state_path}")
        return
    tmp = a.out + ".raw.mp4"
    names = dict(kv.split("=", 1) for kv in a.team_names.split(",") if "=" in kv) or None
    from pitchsight.commentary import commentary
    from pitchsight.render import team_display_names
    tnames = team_display_names(st, names)
    jersey, roster = {}, {}
    if not a.no_jersey:
        try:
            from pitchsight.jersey import load_roster, read_numbers
            jersey, jstats = read_numbers(a.video, st, log=log)
            roster = load_roster(a.roster)
        except ImportError:
            log("jersey numbers: easyocr not installed, skipping")
    lines, phases, source = commentary(st, tnames, use_llm=not a.no_llm, log=log)
    log(f"commentary ({source}):")
    for t, line in lines:
        log(f"  {t:5.1f}s  {line}")
    side = os.path.splitext(a.out)[0]
    with open(side + "_commentary.json", "w") as fh:
        json.dump({"source": source, "lines": lines,
                   "phases": [{k: v for k, v in p.items() if not k.startswith("_")} for p in phases]}, fh, indent=2)
    from pitchsight.ask import build_index
    with open(side + "_index.json", "w") as fh:  # for scripts/ask.py ("ask the match")
        json.dump(build_index(st, tnames), fh, indent=1)
    from pitchsight.focus import all_reports, describe, pick_player
    from pitchsight.playbook import as_text, build_playbook
    from pitchsight.render_focus import focus_clip
    reports = all_reports(st, tnames)
    with open(side + "_runs.json", "w") as fh:
        json.dump(reports, fh, indent=1)
    with open(side + "_playbook.txt", "w") as fh:
        fh.write(as_text(build_playbook(st, tnames, reports=reports)) + "\n")
    chosen = next((r for r in reports if r["id"] == a.focus), None) if a.focus is not None else pick_player(reports)
    if a.focus is not None and chosen is None:
        log(f"no player {a.focus}; choose from {[r['id'] for r in reports]}")
    if chosen:
        focus_clip(a.video, st, chosen, side + f"_focus_{chosen['id']}.mp4", tnames, a.credit)
        for r in chosen["runs"]:
            log(f"  player {chosen['id']}  {describe(r)}")
    render(a.video, st, tmp, title_note=a.note, credit=a.credit, start=a.start, end=a.end, log=log, team_names=names,
           jersey=jersey, roster=roster, commentary=lines)
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-c:v", "libx264", "-crf", "21",
                           "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out])
    os.remove(tmp)
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
