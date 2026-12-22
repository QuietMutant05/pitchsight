"""Write the JSON that the web demo reads for one clip: positions, runs and playbook.

    python scripts/export_web.py cache/clip_state.pkl out.json --crop 1500 440 3500 470
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pitchsight.focus import all_reports, ball_usable, collect, describe, pick_player  # noqa: E402
from pitchsight.playbook import build_playbook  # noqa: E402
from pitchsight.render import team_display_names  # noqa: E402


def export(st, crop=None, names=None) -> dict:
    """crop: (x, y, w, h) of the original frame that the web video shows. Boxes are stored relative to it."""
    names = names or team_display_names(st)
    x0, y0, w, h = crop or (0, 0, st.frame_shape[1], st.frame_shape[0])
    step = max(1, round(st.fps / 6))
    fr = np.arange(0, st.n_frames, step)
    tracks, reports = collect(st), all_reports(st, names)
    team_no = {names[0]: 0, names[1]: 1}

    def ints(a, k):
        return [None if np.isnan(v) else int(round(v * k)) for v in a]

    players = []
    for r in reports:
        d = tracks[r["id"]]
        b = d["box"][fr]
        p = {**r, "team": team_no[r["team"]], "x": ints(d["xy"][fr, 0], 10), "y": ints(d["xy"][fr, 1], 10),
             "v": ints(d["kmh"][fr], 10), "bx": ints(((b[:, 0] + b[:, 2]) / 2 - x0) / w, 1e4),
             "by": ints((b[:, 3] - y0) / h, 1e4), "bh": ints((b[:, 3] - b[:, 1]) / h, 1e4)}
        p["runs"] = [{**q, "text": describe(q).split(": ", 1)[1].split(" Check by eye")[0]} for q in r["runs"]]
        players.append(p)
    best = pick_player(reports)
    return {"hz": round(st.fps / step, 4), "seconds": round(st.n_frames / st.fps, 2),
            "teams": [{"name": names[t], "attacks": "right" if st.defends_left[t] else "left"} for t in (0, 1)],
            "pick": best and best["id"], "players": players,
            "ball": {k: ints(st.ball_xy[fr, i], 10) if ball_usable(st) else [None] * len(fr)
                     for i, k in enumerate("xy")},
            "playbook": build_playbook(st, names, reports=reports)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("out")
    ap.add_argument("--crop", type=int, nargs=4, default=None, metavar=("X", "Y", "W", "H"))
    a = ap.parse_args()
    with open(a.state, "rb") as fh:
        data = export(pickle.load(fh), a.crop)
    with open(a.out, "w") as fh:
        json.dump(data, fh, separators=(",", ":"))
    print(f"{a.out}: {len(data['players'])} players, {sum(len(p['runs']) for p in data['players'])} runs")
