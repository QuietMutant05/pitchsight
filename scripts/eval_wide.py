"""Compare a full-pitch clip with its published ground truth, player by player.

    python scripts/eval_wide.py state.pkl tracks.csv --calib configs/soccertrack22.json --stride 2
    # SoccerTrack v2 demo: the truth is the dots on its own map, which run 12 frames (1 s) ahead of the picture
    python scripts/eval_wide.py state.pkl --minimap clip.mp4 --lag 12 --radius 3

Reports how many true players were found (within --radius, 2 m by default), how far off they were, how many
detections were extra, whether the team was right, and into how many IDs each player was split.
"""
import argparse
import csv
import json
import os
import pickle
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pitchsight.analysis import TEAM_A, TEAM_B  # noqa: E402
from pitchsight.pitch import PITCH, to_pitch  # noqa: E402

# the map drawn into the SoccerTrack v2 demo video, in pixels: left, top, right, bottom of the pitch
MINIMAP = (1681.0, 553.0, 2408.0, 1020.0)


def truth_from_csv(path, calib, stride):
    c = json.load(open(calib))
    H = cv2.findHomography(np.float32([p[0] for p in c["points"]]), np.float32([p[1] for p in c["points"]]), 0)[0]
    out = defaultdict(list)
    for r in csv.DictReader(open(path)):
        f = int(r["frame"])
        if r["team"] == "ball" or f % stride:
            continue
        x, y, w, h = (float(r[k]) for k in ("left", "top", "width", "height"))
        out[f // stride].append((r["team"], r["team"] + r["track_id"], to_pitch(H, [[x + w / 2, y + h]])[0]))
    return out


def truth_from_minimap(video):
    x0, y0, x1, y1 = MINIMAP
    out, cap, f = {}, cv2.VideoCapture(video), 0
    while True:
        ok, im = cap.read()
        if not ok:
            return out
        roi = im[int(y0) - 12:int(y1) + 12, int(x0) - 12:int(x1) + 12].astype(int)
        b, g, r = roi[..., 0], roi[..., 1], roi[..., 2]
        rows = []
        for team, m in (("blue", (b > 170) & (r < 110) & (g < 110)), ("red", (r > 170) & (b < 110) & (g < 110))):
            n, _, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
            for i in range(1, n):
                if 20 <= st[i, cv2.CC_STAT_AREA] <= 200:
                    px, py = cen[i][0] + int(x0) - 12, cen[i][1] + int(y0) - 12
                    rows.append((team, None, np.array([(px - x0) / (x1 - x0) * PITCH.length, (py - y0) / (y1 - y0) * PITCH.width])))
        out[f] = rows
        f += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("tracks", nargs="?")
    ap.add_argument("--calib")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--minimap")
    ap.add_argument("--lag", type=int, default=0, help="the truth for frame f is stored at frame f + lag")
    ap.add_argument("--radius", type=float, default=2.0)
    a = ap.parse_args()
    st = pickle.load(open(a.state, "rb"))
    gt = truth_from_minimap(a.minimap) if a.minimap else truth_from_csv(a.tracks, a.calib, a.stride)
    err, found, total, extra, frames = [], 0, 0, 0, 0
    pairs, ids = Counter(), defaultdict(Counter)
    for f in range(st.n_frames):
        g, p = gt.get(f + a.lag, []), [q for q in st.tracks[f] if q["team"] in (TEAM_A, TEAM_B)]
        everyone = st.tracks[f]
        if not g:
            continue
        frames += 1
        total += len(g)
        D = np.array([[np.linalg.norm(q["xy"] - x[2]) for q in everyone] for x in g]).reshape(len(g), len(everyone))
        used = set()
        for i, j in zip(*linear_sum_assignment(np.minimum(D, 50))):
            if D[i, j] < a.radius:
                found += 1
                err.append(D[i, j])
                used.add(everyone[j]["id"])
                pairs[(g[i][0], everyone[j]["team"])] += 1
                if g[i][1]:
                    ids[g[i][1]][everyone[j]["id"]] += 1
        extra += sum(q["id"] not in used for q in p)
    names = {g for g, _ in pairs}
    best = {n: max((TEAM_A, TEAM_B), key=lambda t: pairs[(n, t)]) for n in names}
    team_seen = sum(v for (n, t), v in pairs.items() if t in (TEAM_A, TEAM_B))
    res = {"frames": frames, "true_players_per_frame": round(total / frames, 1), "found_%": round(100 * found / total, 1),
           "position_error_median_m": round(float(np.median(err)), 2), "position_error_90th_m": round(float(np.percentile(err, 90)), 2),
           "extra_team_players_per_frame": round(extra / frames, 2),
           "right_team_%": round(100 * sum(pairs[(n, best[n])] for n in names) / max(1, team_seen), 1)}
    if ids:
        res["ids_per_player_mean"] = round(float(np.mean([sum(v >= st.fps * 0.5 for v in c.values()) for c in ids.values()])), 2)
        res["time_on_main_id_%"] = round(100 * float(np.mean([max(c.values()) / frames for c in ids.values()])), 1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
