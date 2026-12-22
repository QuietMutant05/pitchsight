"""Jersey-number reading, voted per track, with an optional roster for names.

Wide broadcast shots show players at ~60-90 px tall, where a shirt number is a
few blurry pixels, so this module is deliberately strict: it only reads players
whose box is tall enough, needs a confident digit read from a detected text
region, and only names a track when several reads agree. A wrong name is worse
than a track ID, so on a wide shot it will mostly (correctly) give up.

Roster CSV format (optional):  team,number,name   e.g.  A,8,Pedri
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict

import cv2
import numpy as np

MIN_BOX_H = 100          # px; below this the number is not legible on broadcast video
MIN_CONF = 0.85
MIN_VOTES = 3
MIN_AGREE = 0.6


def _reader():
    import easyocr  # optional dependency

    return easyocr.Reader(["en"], gpu=False, verbose=False)


def read_numbers(video_path: str, st, every: int = 5, log=print) -> tuple[dict, dict]:
    """Return ({track_id: number}, stats)."""
    reader = None
    votes = defaultdict(Counter)
    tried = 0
    cap = cv2.VideoCapture(video_path)
    for f in range(0, st.n_frames, every):
        cands = [p for p in st.tracks[f] if p["team"] in (0, 1) and (p["box"][3] - p["box"][1]) >= MIN_BOX_H]
        if not cands:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if not ok:
            break
        if reader is None:
            reader = _reader()
        for p in cands:
            x1, y1, x2, y2 = [int(v) for v in p["box"]]
            hgt = y2 - y1
            crop = frame[y1 + int(0.12 * hgt): y1 + int(0.55 * hgt), max(0, x1): x2]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            tried += 1
            for _, txt, conf in reader.readtext(crop, allowlist="0123456789", detail=1):
                if conf >= MIN_CONF and 1 <= len(txt) <= 2 and txt[0] != "0":
                    votes[p["id"]][int(txt)] += 1
    cap.release()
    numbers = {}
    for tid, c in votes.items():
        num, k = c.most_common(1)[0]
        if k >= MIN_VOTES and k / sum(c.values()) >= MIN_AGREE:
            numbers[tid] = num
    tall = sum(1 for r in st.tracks for p in r if (p["box"][3] - p["box"][1]) >= MIN_BOX_H)
    total = sum(len(r) for r in st.tracks)
    stats = {"crops_read": tried, "tracks_named": len(numbers),
             "share_of_boxes_tall_enough": round(tall / max(1, total), 3)}
    log(f"jersey numbers: {stats}")
    return numbers, stats


def load_roster(path: str | None, team_letter_to_id=None) -> dict:
    """{(team_id, number): name}. team column is A or B (A = team listed first on the board)."""
    if not path:
        return {}
    m = team_letter_to_id or {"A": 0, "B": 1}
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            out[(m[row["team"].strip().upper()], int(row["number"]))] = row["name"].strip()
    return out
