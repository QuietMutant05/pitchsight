"""Turn cached detections + video frames into a per-frame game state.

Stages: ByteTrack tracking -> pitch homography per frame -> jersey colour
features -> team clustering -> smoothed pitch positions -> ball path ->
possession, passes, pressing and the offside line.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .autocalib import auto_calibrate
from .camera import CameraMotion, propagate
from .lines import refine as refine_with_lines
from .pitch import (PITCH, estimate_homography, homography_disagreement, homography_is_sane,
                    reprojection_error, to_pitch)

TEAM_A, TEAM_B, OTHER = 0, 1, 2


# --------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------

class _Boxes:
    """Minimal NumPy stand-in for Ultralytics `Boxes`, as BYTETracker expects."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray):
        self.xyxy = xyxy.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = np.zeros(len(conf), np.float32)
        wh = self.xyxy[:, 2:4] - self.xyxy[:, 0:2]
        self.xywh = np.concatenate([self.xyxy[:, 0:2] + wh / 2, wh], axis=1) if len(conf) else np.zeros((0, 4), np.float32)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return _Boxes(self.xyxy[idx], self.conf[idx])


@dataclass
class Tracked:
    xyxy: np.ndarray
    tracker_id: np.ndarray

    def __len__(self):
        return len(self.tracker_id)


def track_people(dets: np.ndarray, n_frames: int, fps: float, grow: float = 0.0):
    """dets rows: frame, x1, y1, x2, y2, conf, is_ball. Returns per-frame tracked people and raw balls.

    grow > 0 enlarges the boxes while they are matched: on a full-pitch view a player is
    a dozen pixels wide, so one stride leaves no overlap with the last frame."""
    from types import SimpleNamespace

    from ultralytics.trackers.byte_tracker import BYTETracker

    args = SimpleNamespace(tracker_type="bytetrack", track_high_thresh=0.3, track_low_thresh=0.1,
                           new_track_thresh=0.35, track_buffer=int(fps * 2), match_thresh=0.8, fuse_score=True)
    tracker = BYTETracker(args)
    people, balls = [], []
    for f in range(n_frames):
        d = dets[dets[:, 0] == f]
        p = d[d[:, 6] == 0]
        b = d[d[:, 6] == 1]
        if grow and len(p):
            p = p.copy()
            gw, gh = grow * (p[:, 3] - p[:, 1]), 0.5 * grow * (p[:, 4] - p[:, 2])
            p[:, 1:5] += np.stack([-gw, -gh, gw, gh], 1)
        out = tracker.update(_Boxes(p[:, 1:5], p[:, 5]) if len(p) else _Boxes(np.zeros((0, 4)), np.zeros(0)))
        if grow and len(out):
            out = out.copy()
            bw, bh = (out[:, 2] - out[:, 0]) / (1 + 2 * grow), (out[:, 3] - out[:, 1]) / (1 + grow)
            out[:, :4] += np.stack([grow * bw, 0.5 * grow * bh, -grow * bw, -0.5 * grow * bh], 1)
        if len(out):
            people.append(Tracked(out[:, :4].astype(np.float32), out[:, 4].astype(int)))
        else:
            people.append(Tracked(np.zeros((0, 4), np.float32), np.zeros(0, int)))
        balls.append(b[:, 1:6] if len(b) else np.zeros((0, 5), np.float32))
    return people, balls


# --------------------------------------------------------------------------
# Jersey colour
# --------------------------------------------------------------------------

def jersey_feature(frame: np.ndarray, box) -> np.ndarray | None:
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = y2 - y1, x2 - x1
    if h < 12 or w < 5:
        return None
    crop = frame[max(0, y1 + int(0.15 * h)): y1 + int(0.5 * h), max(0, x1 + int(0.2 * w)): x2 - int(0.2 * w)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = (hsv[..., 0] > 30) & (hsv[..., 0] < 90) & (hsv[..., 1] > 60) & (hsv[..., 2] > 40) & (hsv[..., 2] < 200)
    keep = ~grass
    if keep.sum() < 6:
        keep = np.ones_like(grass)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[keep].astype(np.float32)
    bgr = crop[keep].astype(np.float32)
    return np.concatenate([np.median(lab, axis=0), np.median(bgr, axis=0)])


# --------------------------------------------------------------------------
# Game state
# --------------------------------------------------------------------------

@dataclass
class GameState:
    fps: float
    n_frames: int
    frame_shape: tuple
    H: list = field(default_factory=list)                 # per frame 3x3 or None
    tracks: list = field(default_factory=list)            # per frame: list of dict(id, box, team, xy)
    ball_img: np.ndarray | None = None                    # (n, 2) image px or nan
    ball_xy: np.ndarray | None = None                     # (n, 2) pitch m or nan
    team_colors: dict = field(default_factory=dict)       # team -> BGR tuple
    owner: np.ndarray | None = None                       # (n,) track id or -1
    owner_team: np.ndarray | None = None                  # (n,) team or -1
    passes: list = field(default_factory=list)            # (frame, team, from_id, to_id)
    pressure: list = field(default_factory=list)          # per frame list of presser ids
    offside_x: np.ndarray | None = None                   # (n,) pitch x or nan
    h_source: list = field(default_factory=list)          # per frame: where H came from
    calib_log: list = field(default_factory=list)         # automatic calibration attempts
    defends_left: dict = field(default_factory=dict)      # team -> bool
    splits: list = field(default_factory=list)            # (frame, old id, new id): an ID that changed shirts
    speed: dict = field(default_factory=dict)             # id -> (n,) km/h or nan
    distance: dict = field(default_factory=dict)          # id -> (n,) cumulative m


def _smooth_series(xy: np.ndarray, win: int = 9) -> np.ndarray:
    """Median + mean smoothing over valid samples of an (n, 2) series with nans."""
    out = xy.copy()
    valid = ~np.isnan(xy[:, 0])
    idx = np.where(valid)[0]
    if len(idx) < 3:
        return out
    v = xy[idx]
    half = win // 2
    med = np.array([np.median(v[max(0, i - half): i + half + 1], axis=0) for i in range(len(v))])
    mean = np.array([med[max(0, i - half): i + half + 1].mean(axis=0) for i in range(len(med))])
    out[idx] = mean
    return out


def split_teams(feats: dict, core: set | None = None, light: float = 0.3, gap: float = 18.0):
    """feats: track -> [(frame, Lab + BGR colour)]. Returns [(track, frame, team)] and {team: BGR}.

    Shirt readings are grouped by hue, with brightness counting for little, because sun, shade and
    distance change how bright a shirt looks but not its colour. Single readings are grouped, not
    whole tracks, since a track that swapped players would average two teams into a third. The two
    groups seen most are the teams; keepers and officials fall in neither. `core` limits which
    tracks define the groups, so a row of people along the touchline can't become a team."""
    w = np.array([light, 1.0, 1.0])
    # a running median over 7 readings (about a second) steadies the colour of a player who is a few pixels wide
    calm = {}
    for t, fs in feats.items():
        c = np.array([fe[:3] for _, fe in fs]) * w
        calm[t] = np.array([np.median(c[max(0, i - 3):i + 4], axis=0) for i in range(len(c))])
    pool = np.concatenate([c for t, c in calm.items() if core is None or t in core] or [np.zeros((0, 3))])
    if len(pool) < 6:
        raise ValueError("too few shirts were seen to tell the teams apart")
    km = KMeans(n_clusters=min(8, len(pool)), n_init=5, random_state=0).fit(pool)
    size = np.bincount(km.labels_, minlength=km.n_clusters)
    lab = np.arange(km.n_clusters)
    mid = km.cluster_centers_
    while True:                                    # join the closest pair of groups until all are `gap` apart
        ks = sorted(set(lab))
        c = {k: np.average(mid[lab == k], axis=0, weights=size[lab == k]) for k in ks}
        pairs = [(np.linalg.norm(c[i] - c[j]), i, j) for i in ks for j in ks if i < j]
        if not pairs or min(pairs)[0] >= gap:
            break
        _, i, j = min(pairs)
        lab[lab == j] = i
    groups = sorted(c, key=lambda k: -size[lab == k].sum())
    if len(groups) < 2:
        raise ValueError("only one shirt colour was found, so the teams can't be told apart")
    # the plainer shirt (white, grey, black) is always team A, so the order doesn't flip between runs
    groups[:2] = sorted(groups[:2], key=lambda k: np.hypot(*(c[k][1:] - 128)))
    centres = np.array([c[k] for k in groups])
    rows, team, bgr = [], [], []
    for t, fs in feats.items():
        for (g, fe), q in zip(fs, calm[t]):
            k = int(np.argmin(np.linalg.norm(centres - q, axis=1)))
            rows.append((t, g, min(k, OTHER)))
            team.append(min(k, OTHER))
            bgr.append(fe[3:6])
    team, bgr = np.array(team), np.array(bgr)
    colours = {tm: tuple(int(v) for v in np.median(bgr[team == tm], axis=0)) for tm in (TEAM_A, TEAM_B, OTHER) if (team == tm).any()}
    return rows, colours


def shirt_changes(seen: list, k: int = 7) -> list[int]:
    """Frames, last first, where a track switches from one team's shirt to the other's for good.

    seen: [(frame, team)] in time order, one reading every third frame. A switch counts when at
    least 75% of the `k` readings before it show one team and 75% of the `k` after it the other.
    Readings are counted, not seconds, so a swap across a gap in the track is caught as well."""
    s = [(f, t) for f, t in seen if t in (TEAM_A, TEAM_B)]
    b = np.array([t == TEAM_B for _, t in s], float)
    cuts = []
    for i in range(3, len(s) - 2):
        before, after = b[max(0, i - k):i].mean(), b[i:i + k].mean()
        if min(before, after) <= 0.25 and max(before, after) >= 0.75:
            cuts.append((abs(after - before), i))
    out = []
    for _, i in sorted(cuts, reverse=True):          # strongest first, one cut per neighbourhood
        if all(abs(i - j) >= k for j in out):
            out.append(i)
    return [s[i][0] for i in sorted(out, reverse=True)]


def _blend(Ha: np.ndarray, Hb: np.ndarray, w_b: float) -> np.ndarray:
    Ha = Ha / Ha[2, 2]
    Hb = Hb / Hb[2, 2]
    return (1 - w_b) * Ha + w_b * Hb


def build_state(video_path: str, dets: np.ndarray, pitch_model, log=print,
                kp_conf: float = 0.5, alpha_kp: float = 0.25, seed: dict | None = None,
                max_frames: int | None = None, use_lines: bool = True, auto: bool = True,
                fixed=None) -> GameState:
    """fixed: a homography or PanoramaCamera for a camera that never moves; it is used for every
    frame, so nothing is searched for or followed."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        n = min(n, max_frames)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    Hh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    st = GameState(fps=fps, n_frames=n, frame_shape=(Hh, W, 3))

    log("tracking")
    people, balls = track_people(dets, n, fps, grow=0.5 if fixed is not None else 0.0)

    log("homography + colours")
    feats = defaultdict(list)       # track id -> list of colour features
    raw_xy = defaultdict(dict)      # track id -> {frame: xy}
    boxes = defaultdict(dict)       # track id -> {frame: box}
    last_H = None
    cam = CameraMotion()
    st.h_source = []
    held_run, next_auto_try = 0, 0
    for f in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        if fixed is not None:
            H = fixed
            st.h_source.append("fixed camera")
        else:
            d_all = dets[(dets[:, 0] == f) & (dets[:, 6] == 0)][:, 1:5]
            M = cam.step(frame, d_all)
            H_prop = None
            if last_H is not None and M is not None:
                H_prop = propagate(last_H, M)
                if not homography_is_sane(H_prop, frame.shape):
                    H_prop = None
            H_auto = None
            if H_prop is None:
                held_run += 1
            else:
                held_run = 0
            # no calibration yet (start of clip) or the camera view was lost (a cut): find the pitch automatically
            if auto and seed is None and (last_H is None or held_run >= 3) and f >= next_auto_try:
                H_auto, info = auto_calibrate(frame, d_all, pitch_model)
                info.pop("H", None)
                st.calib_log.append((f, info))
                log(f"  auto-calibration at frame {f}: {'ok' if H_auto is not None else 'not yet'} {info}")
                if H_auto is None:
                    next_auto_try = f + int(fps * 0.4)
            H_kp = None
            kp = pitch_model.predict(frame, imgsz=640, conf=0.25, verbose=False)[0].keypoints if pitch_model else None
            if seed is not None and f == seed["frame"]:
                H_kp = seed["H"]
                kp = None
            if kp is not None and kp.data.shape[0] > 0:
                k = kp.data[0].cpu().numpy()
                cand, n_in = estimate_homography(k, conf_thr=kp_conf)
                if cand is not None and homography_is_sane(cand, frame.shape):
                    err = reprojection_error(cand, k, kp_conf)
                    if H_prop is not None:
                        # gate: a landmark fix may only nudge the motion model, never jump it
                        if n_in >= 5 and err < 1.0 and homography_disagreement(cand, H_prop, frame.shape) < 3.0:
                            H_kp = cand
                    elif n_in >= 6 and err < 0.8:
                        H_kp = cand
            if H_auto is not None:
                H = H_auto
                held_run = 0
                st.h_source.append("auto-calibration")
            elif H_kp is not None and H_prop is not None:
                # complementary filter: camera motion is smooth, landmarks stop drift
                H = _blend(H_prop, H_kp, alpha_kp)
                st.h_source.append("fused")
            elif H_kp is not None:
                H = H_kp
                st.h_source.append("landmarks")
            elif H_prop is not None:
                H = H_prop
                st.h_source.append("camera-motion")
            else:
                H = last_H
                st.h_source.append("held")
            if H is not None and use_lines:
                H_ref, _, _ = refine_with_lines(H, frame, d_all)
                if H_ref is not None and homography_is_sane(H_ref, frame.shape) \
                        and homography_disagreement(H_ref, H, frame.shape) < 8.0:
                    H = H_ref
                    st.h_source[-1] += "+lines"
        last_H = H
        st.H.append(H)
        det = people[f]
        if H is None or len(det) == 0:
            continue
        feet = np.stack([(det.xyxy[:, 0] + det.xyxy[:, 2]) / 2, det.xyxy[:, 3]], axis=1)
        pxy = to_pitch(H, feet)
        on = PITCH.contains(pxy, margin=1.5)
        for j, tid in enumerate(det.tracker_id):
            if not on[j]:
                continue
            tid = int(tid)
            raw_xy[tid][f] = pxy[j]
            boxes[tid][f] = det.xyxy[j]
            if f % 3 == 0:
                fe = jersey_feature(frame, det.xyxy[j])
                if fe is not None:
                    feats[tid].append((f, fe))
        if f % 100 == 0:
            log(f"  frame {f}/{n}")
    while len(st.H) < n:
        st.H.append(st.H[-1] if st.H else None)

    # ---------------- teams ----------------
    log("teams")
    tids = [t for t in raw_xy if len(raw_xy[t]) >= int(fps * 0.4) and len(feats[t]) > 0]
    det_team, st.team_colors = split_teams({t: feats[t] for t in tids}, {
        t for t in tids if 1.0 < np.median([xy[1] for xy in raw_xy[t].values()]) < PITCH.width - 1.0})
    seen = defaultdict(list)                       # track -> [(frame, team of the shirt seen there)]
    for t, g, l in det_team:
        seen[t].append((g, l))
    # when two opponents cross, the tracker can hand one's ID to the other. The shirt gives it away.
    next_id = max(raw_xy) + 1
    for t in list(tids):
        for g in shirt_changes(seen[t]):
            tail = {f for f in raw_xy[t] if f >= g}
            raw_xy[next_id] = {f: raw_xy[t].pop(f) for f in tail}
            boxes[next_id] = {f: boxes[t].pop(f) for f in tail}
            seen[next_id] = [q for q in seen[t] if q[0] >= g]
            seen[t] = [q for q in seen[t] if q[0] < g]
            st.splits.append((int(g), int(t), int(next_id)))
            tids.append(next_id)
            next_id += 1
    tids = [t for t in tids if len(raw_xy[t]) >= int(fps * 0.4) and seen[t]]
    votes = {t: Counter(l for _, l in seen[t]) for t in tids}
    team_of = {t: votes[t].most_common(1)[0][0] for t in tids}

    # ---------------- smoothed positions, speed, distance ----------------
    log("positions")
    pos = {}
    for t in tids:
        arr = np.full((n, 2), np.nan, np.float32)
        for f, xy in raw_xy[t].items():
            arr[f] = xy
        arr = _smooth_series(arr, win=int(fps * 0.5) | 1)
        pos[t] = arr
        sp = np.full(n, np.nan, np.float32)
        dist = np.zeros(n, np.float32)
        step = int(fps * 1.0)
        total = 0.0
        for f in range(n):
            if f >= step and not np.isnan(arr[f, 0]) and not np.isnan(arr[f - step, 0]):
                v = float(np.linalg.norm(arr[f] - arr[f - step])) / (step / fps) * 3.6
                sp[f] = v if v < 32 else np.nan  # faster than ~32 km/h over 1 s is a tracking error
            if f >= 1 and not np.isnan(arr[f, 0]) and not np.isnan(arr[f - 1, 0]):
                dd = float(np.linalg.norm(arr[f] - arr[f - 1]))
                if dd < 10.0 / fps:  # faster than 10 m/s is a jump, not a run
                    total += dd
            dist[f] = total
        # median over 1 s removes single-frame spikes from ID switches
        valid = ~np.isnan(sp)
        if valid.sum() > 3:
            idx = np.where(valid)[0]
            vals = sp[idx]
            half = int(fps * 0.5)
            sp[idx] = [np.median(vals[max(0, i - half): i + half + 1]) for i in range(len(vals))]
        st.speed[t] = sp
        st.distance[t] = dist

    vel = {}
    k = max(1, int(fps * 0.3))
    for t in tids:
        v = np.zeros((n, 2), np.float32)
        a = pos[t]
        for f in range(n):
            f0, f1 = max(0, f - k), min(n - 1, f + k)
            if f1 > f0 and not np.isnan(a[f0, 0]) and not np.isnan(a[f1, 0]):
                v[f] = (a[f1] - a[f0]) / ((f1 - f0) / fps)
        sp = np.linalg.norm(v, axis=1, keepdims=True)
        v = np.where(sp > 9.0, v / np.maximum(sp, 1e-6) * 9.0, v)   # cap at ~32 km/h
        vel[t] = v
    for f in range(n):
        row = []
        for t in tids:
            if f in boxes[t] and not np.isnan(pos[t][f, 0]):
                row.append({"id": t, "box": boxes[t][f], "team": team_of[t], "xy": pos[t][f], "v": vel[t][f]})
        st.tracks.append(row)

    # ---------------- ball ----------------
    log("ball")
    ball_img = np.full((n, 2), np.nan, np.float32)
    prev, prev_f = None, -999
    for f in range(n):
        b = balls[f]
        if len(b) == 0 or st.H[f] is None:
            continue
        cx = (b[:, 0] + b[:, 2]) / 2
        cy = (b[:, 1] + b[:, 3]) / 2
        size = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
        on = PITCH.contains(to_pitch(st.H[f], np.stack([cx, cy], 1)), margin=2.0)
        ok = (size < 40) & on
        if not ok.any():
            continue
        if prev is not None and f - prev_f <= int(fps * 0.5):
            # stay with the ball we were following: allow ~25 px of travel per frame
            dist = np.hypot(cx - prev[0], cy - prev[1])
            near = ok & (dist < 25 * (25.0 / fps) * (f - prev_f) + 30)
            if near.any():
                j = int(np.argmin(np.where(near, dist, 1e9)))
            else:
                continue
        else:
            j = int(np.argmax(np.where(ok, b[:, 4], -1)))
        ball_img[f] = (cx[j], cy[j])
        prev, prev_f = ball_img[f], f
    # interpolate short gaps
    valid = np.where(~np.isnan(ball_img[:, 0]))[0]
    for a, bb in zip(valid[:-1], valid[1:]):
        if 1 < bb - a <= int(fps * 0.6):
            for f in range(a + 1, bb):
                w = (f - a) / (bb - a)
                ball_img[f] = (1 - w) * ball_img[a] + w * ball_img[bb]
    st.ball_img = ball_img
    st.ball_xy = np.full((n, 2), np.nan, np.float32)
    for f in range(n):
        if st.H[f] is not None and not np.isnan(ball_img[f, 0]):
            st.ball_xy[f] = to_pitch(st.H[f], ball_img[f][None])[0]

    # ---------------- possession ----------------
    log("possession, passes, pressing, offside")
    raw_owner = np.full(n, -1, int)
    for f in range(n):
        if np.isnan(ball_img[f, 0]):
            continue
        best, bd = -1, 1e9
        for p in st.tracks[f]:
            if p["team"] == OTHER:
                continue
            x1, y1, x2, y2 = p["box"]
            foot = np.array([(x1 + x2) / 2, y2])
            d = np.linalg.norm(foot - ball_img[f]) / max(1.0, (y2 - y1))
            if d < bd:
                best, bd = p["id"], d
        if bd < 1.0:
            raw_owner[f] = best
    # debounce: an owner must hold for 0.12 s (3 frames at 25 fps)
    hold = max(2, round(0.12 * fps))
    owner = np.full(n, -1, int)
    cur, run, none_run, stable = -2, 0, 0, -1
    for f in range(n):
        r = raw_owner[f]
        none_run = none_run + 1 if r == -1 else 0
        if r == cur:
            run += 1
        else:
            cur, run = r, 1
        if r != -1 and run >= hold:
            stable = r
        if none_run >= int(fps):
            stable = -1  # loose ball for a second or more
        owner[f] = stable
    st.owner = owner
    st.owner_team = np.array([team_of.get(o, -1) if o != -1 else -1 for o in owner])

    # passes: owner changes between team-mates
    last_owner = -1
    for f in range(n):
        o = owner[f]
        if o == -1 or o == last_owner:
            continue
        if last_owner != -1:
            ta, tb = team_of.get(last_owner, -1), team_of.get(o, -1)
            if ta == tb and ta in (TEAM_A, TEAM_B):
                st.passes.append((f, ta, last_owner, o))
        last_owner = o

    # pressing: opponents within 5 m of the ball carrier
    for f in range(n):
        o = owner[f]
        pr = []
        if o != -1:
            carrier = next((p for p in st.tracks[f] if p["id"] == o), None)
            if carrier is not None:
                for p in st.tracks[f]:
                    if p["team"] in (TEAM_A, TEAM_B) and p["team"] != carrier["team"]:
                        if np.linalg.norm(p["xy"] - carrier["xy"]) < 5.0:
                            pr.append(p["id"])
        st.pressure.append(pr)

    set_offside_line(st)
    cap.release()
    return st


def set_offside_line(st: GameState) -> None:
    """Which goal each team defends, and the line of the last defender of the team without the ball."""
    n = st.n_frames
    med_x = {}
    for tm in (TEAM_A, TEAM_B):
        xs = [p["xy"][0] for row in st.tracks for p in row if p["team"] == tm]
        med_x[tm] = float(np.median(xs)) if xs else PITCH.length / 2
    left_team = TEAM_A if med_x[TEAM_A] < med_x[TEAM_B] else TEAM_B
    st.defends_left = {left_team: True, 1 - left_team: False}
    line = np.full(n, np.nan, np.float32)
    holder = np.full(n, -1, int)
    held = -1
    for f in range(n):
        if st.owner_team[f] in (TEAM_A, TEAM_B):
            held = st.owner_team[f]
        holder[f] = held
        if held == -1:
            continue
        dfd = 1 - held
        xs = sorted(p["xy"][0] for p in st.tracks[f] if p["team"] == dfd)
        if len(xs) < 2:
            continue
        # the deepest visible defender stands in for the second-last one when the goalkeeper is off
        # camera (or wears a third colour); there is no offside in a player's own half
        line[f] = min(xs[0], PITCH.length / 2) if st.defends_left[dfd] else max(xs[-1], PITCH.length / 2)
    # smooth each spell of possession on its own: across a turnover the line jumps to the other team
    st.offside_x = np.full(n, np.nan, np.float32)
    cuts = [0, *(np.flatnonzero(np.diff(holder)) + 1), n]
    for a, b in zip(cuts, cuts[1:]):
        seg = line[a:b]
        st.offside_x[a:b] = _smooth_series(np.stack([seg, seg], 1), win=int(st.fps * 0.6) | 1)[:, 0]
