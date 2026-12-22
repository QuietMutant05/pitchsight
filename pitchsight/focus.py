"""Player focus: follow one player and break down every run.

    from pitchsight.focus import player_report, pick_player
    rep = player_report(st, track_id, team_names)

A run is a spell at 15 km/h or more that lasts at least a second and covers at
least 8 m. For each one we measure

- the run itself: start, end, path, distance, top and average speed, how much of
  it went towards the opponent's goal, and how many times it changed direction;
- why it mattered: the gap to the nearest defender at the start and the end, a
  defender who was taken along, whether it went beyond the last defender, and
  how much of the space around the finish the team would reach first, before and after.

Broadcast tracking gives position and speed, not body movement or stride. The
tracker can also swap two players who cross, so every run carries `check`: the
reasons, if any, not to trust it. Nothing is joined up silently.
"""
from __future__ import annotations

import numpy as np

from . import pitch_control as pc
from .analysis import TEAM_A, TEAM_B
from .ask import _runs
from .pitch import PITCH, to_pitch

RUN_KMH = 15.0
RUN_MIN_S = 1.0
RUN_MIN_M = 8.0
GAP_S = 0.4
MAX_KMH = 34.0          # quicker than this over a second is a tracking error
BALL_MIN = 0.6          # share of the clip the ball must be followed for before possession is used
SPACE_R = 10.0          # metres around the finish of the run


def collect(st) -> dict:
    """{track id: {team, xy (n, 2), box (n, 4), v (n, 2), kmh (n,)}} with nan where the track is missing."""
    n, out = st.n_frames, {}
    for f, row in enumerate(st.tracks):
        for p in row:
            d = out.get(p["id"])
            if d is None:
                d = out[p["id"]] = {"team": p["team"], "xy": np.full((n, 2), np.nan), "box": np.full((n, 4), np.nan),
                                    "v": np.zeros((n, 2))}
            d["xy"][f], d["box"][f], d["v"][f] = p["xy"], p["box"], p["v"]
    for d in out.values():
        d["kmh"] = speed(d["xy"], st.fps)
    return out


def speed(xy: np.ndarray, fps: float) -> np.ndarray:
    """km/h over a one-second window centred on each frame (shorter, but at least 0.5 s, near the ends)."""
    n, k = len(xy), max(1, round(fps / 2))
    seen = np.flatnonzero(~np.isnan(xy[:, 0]))
    out = np.full(n, np.nan)
    for f in seen:
        w = seen[(seen >= f - k) & (seen <= f + k)]
        dt = (w[-1] - w[0]) / fps
        if dt >= 0.5:
            v = np.linalg.norm(xy[w[-1]] - xy[w[0]]) / dt * 3.6
            out[f] = v if v <= MAX_KMH else np.nan
    return out


def beside_pitch(d: dict) -> bool:
    """Someone who spends the clip within a metre of a touchline: a linesman, a coach or a substitute, not a player."""
    y = np.nanmedian(d["xy"][:, 1])
    return bool(y < 1.0 or y > PITCH.width - 1.0)


def ball_share(st) -> float:
    """Share of the clip in which the ball was followed. """
    return float((~np.isnan(st.ball_xy[:, 0])).mean())


def ball_usable(st) -> bool:
    """Whether passes, pressing and possession can be trusted: the ball was followed for most of the
    clip, and somebody was on it for at least a third (a 'ball' nobody ever touches is something else)."""
    return ball_share(st) >= BALL_MIN and float((st.owner_team >= 0).mean()) >= 1 / 3


def last_defender(tracks, f, team, fwd) -> float | None:
    """x of the last outfield opponent in front of `team`, who attack towards fwd (+1 or -1)."""
    x = sorted((d["xy"][f, 0] * fwd for d in tracks.values() if d["team"] == 1 - team and not np.isnan(d["xy"][f, 0])), reverse=True)
    if len(x) < 3:
        return None
    goal = PITCH.length if fwd > 0 else 0.0
    keeper = goal - x[0] < 16.5 and x[0] - x[1] > 8       # a keeper in the team's colours
    return float(x[1 if keeper else 0]) * fwd


def _path_length(p: np.ndarray, fps: float) -> float:
    """Length of a path, sampled five times a second so jitter doesn't add metres."""
    q = p[::max(1, round(fps / 5))]
    if not np.array_equal(q[-1], p[-1]):
        q = np.vstack([q, p[-1]])
    return float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())


def _turns(p: np.ndarray, tol: float = 1.0, angle: float = 30.0) -> list[int]:
    """Indices where the path bends by more than `angle` degrees, after dropping wobbles under `tol` metres."""
    keep, stack = {0, len(p) - 1}, [(0, len(p) - 1)]
    while stack:                                   # Ramer-Douglas-Peucker
        a, b = stack.pop()
        if b - a < 2:
            continue
        d, q = p[b] - p[a], p[a + 1:b] - p[a]
        L = np.hypot(*d)
        dist = np.abs(d[0] * q[:, 1] - d[1] * q[:, 0]) / L if L > 1e-6 else np.hypot(*q.T)
        i = int(np.argmax(dist))
        if dist[i] > tol:
            keep.add(a + 1 + i)
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    k = sorted(keep)
    out = []
    for a, b, c in zip(k, k[1:], k[2:]):
        u, w = p[b] - p[a], p[c] - p[b]
        cos = u @ w / max(1e-6, np.linalg.norm(u) * np.linalg.norm(w))
        if np.degrees(np.arccos(np.clip(cos, -1, 1))) > angle:
            out.append(b)
    return out


def _space(st, tracks, f, team, centre) -> int | None:
    """Share (%) of the pitch within SPACE_R of `centre` that `team` would reach first at frame f."""
    side = {t: [d for d in tracks.values() if d["team"] == t and not np.isnan(d["xy"][f, 0])] for t in (TEAM_A, TEAM_B)}
    if min(len(v) for v in side.values()) < 3 or st.H[f] is None:
        return None
    P = pc.control([d["xy"][f] for d in side[TEAM_A]], [d["v"][f] for d in side[TEAM_A]],
                   [d["xy"][f] for d in side[TEAM_B]], [d["v"][f] for d in side[TEAM_B]])
    near = (np.hypot(pc.GX - centre[0], pc.GY - centre[1]) < SPACE_R)
    if (near & pc.visible_mask(st.H[f], st.frame_shape)).sum() < 0.6 * near.sum():
        return None                                # most of that area is off camera
    s = float(P[near].mean())
    return round(100 * (s if team == TEAM_A else 1 - s))


def _nearest(tracks, f, team, xy):
    best = (None, None)
    for t, d in tracks.items():
        if d["team"] == 1 - team and not np.isnan(d["xy"][f, 0]):
            g = float(np.linalg.norm(d["xy"][f] - xy))
            if best[0] is None or g < best[0]:
                best = (g, t)
    return best


def _overlaps(tracks, tid, f) -> bool:
    b = tracks[tid]["box"][f]
    if np.isnan(b[0]):
        return False
    for t, d in tracks.items():
        o = d["box"][f]
        if t == tid or np.isnan(o[0]):
            continue
        iw, ih = min(b[2], o[2]) - max(b[0], o[0]), min(b[3], o[3]) - max(b[1], o[1])
        if iw > 0 and ih > 0 and iw * ih > 0.3 * min((b[2] - b[0]) * (b[3] - b[1]), (o[2] - o[0]) * (o[3] - o[1])):
            return True
    return False


def runs_of(st, tracks, tid) -> list[dict]:
    d, fps, n = tracks[tid], st.fps, st.n_frames
    team, xy, kmh = d["team"], d["xy"], d["kmh"]
    ball = ball_usable(st)
    if team not in (TEAM_A, TEAM_B):
        return []
    seen = np.flatnonzero(~np.isnan(xy[:, 0]))
    fwd = 1 if st.defends_left.get(team) else -1
    out = []
    for a, b in _runs(np.nan_to_num(kmh) >= RUN_KMH, round(GAP_S * fps), round(RUN_MIN_S * fps)):
        b -= 1
        fr = seen[(seen >= a) & (seen <= b)]
        p = xy[fr]
        dist = _path_length(p, fps)
        if dist < RUN_MIN_M:
            continue
        s, e = p[0], p[-1]
        move = e - s
        ahead = float(move[0] * fwd)
        across = abs(float(move[1]))
        kind = "forward" if ahead >= across else ("back" if -ahead > across else "across")
        own = st.owner_team[a:b + 1]
        phase = None if not ball else "attack" if (own == team).sum() > (own == 1 - team).sum() else "defence"
        on_ball = ball and float((st.owner[a:b + 1] == tid).mean()) > 0.5
        g0, near0 = _nearest(tracks, fr[0], team, s)
        g1, _ = _nearest(tracks, fr[-1], team, e)
        r = {"t": round(fr[0] / fps, 1), "end_t": round(fr[-1] / fps, 1), "seconds": round((fr[-1] - fr[0]) / fps, 1),
             "metres": round(dist, 1), "top_km_h": round(float(np.nanmax(kmh[a:b + 1])), 1),
             "avg_km_h": round(dist / max(0.1, (fr[-1] - fr[0]) / fps) * 3.6, 1),
             "kind": kind, "forward_m": round(ahead, 1), "phase": phase, "on_ball": on_ball,
             "turns": [round(fr[i] / fps, 1) for i in _turns(p)],
             "gap_start_m": None if g0 is None else round(g0, 1), "gap_end_m": None if g1 is None else round(g1, 1)}
        if kind == "forward":
            # a defender within 6 m at the start who covered most of the same ground
            if near0 is not None and g0 < 6:
                o0, o1 = tracks[near0]["xy"][fr[0]], tracks[near0]["xy"][fr[-1]]
                if not np.isnan(o1[0]):
                    along = float((o1 - o0) @ move) / max(1e-6, float(np.linalg.norm(move)))
                    r["took_defender"] = bool(along > 0.6 * np.linalg.norm(move))
            line = np.array([last_defender(tracks, f, team, fwd) or np.nan for f in fr])
            past = ((p[:, 0] - line) * fwd > 0.5) & ((p[:, 0] - PITCH.length / 2) * fwd > 0)
            # passing the line counts, starting beyond it doesn't
            r["beyond_line_t"] = (round(float(fr[np.argmax(past)]) / fps, 1)
                                  if past.sum() >= round(0.2 * fps) and not past[0] else None)
            r["space_before_%"] = _space(st, tracks, fr[0], team, e)
            r["space_after_%"] = _space(st, tracks, fr[-1], team, e)
        check = []
        if (b - a + 1 - len(fr)) / fps >= 0.15:
            check.append(f"the tracker lost the player for {(b - a + 1 - len(fr)) / fps:.1f} s")
        raw = np.array([to_pitch(st.H[f], [[(d['box'][f][0] + d['box'][f][2]) / 2, d['box'][f][3]]])[0] for f in fr])
        step = np.linalg.norm(np.diff(raw, axis=0), axis=1) / np.maximum(1, np.diff(fr)) * fps
        if (step > 25).any():                      # a foot point that leaps over a metre in a frame
            check.append("the tracked position jumps")
        crossed = [f for f in fr if _overlaps(tracks, tid, f)]
        if crossed:
            check.append(f"the player crosses another one at {crossed[0] / fps:.1f} s, so the tracker may have swapped them")
        lo, hi = seen[0], seen[-1]
        if fr[0] - lo < 0.3 * fps and lo > 0:
            check.append("the track starts mid-run")
        if hi - fr[-1] < 0.3 * fps and hi < n - 1:
            check.append("the track ends mid-run")
        r["check"] = check
        out.append(r)
    return out


def player_report(st, tid: int, team_names: dict, tracks: dict | None = None) -> dict:
    tracks = tracks or collect(st)
    d = tracks[tid]
    seen = np.flatnonzero(~np.isnan(d["xy"][:, 0]))
    kmh = d["kmh"]
    top = int(np.nanargmax(kmh)) if np.isfinite(kmh).any() else None
    return {"id": int(tid), "team": team_names.get(d["team"], "other"),
            "from_t": round(seen[0] / st.fps, 1), "to_t": round(seen[-1] / st.fps, 1),
            "seen_s": round(len(seen) / st.fps, 1),
            "metres": round(_path_length(d["xy"][seen], st.fps)),
            "top_km_h": None if top is None else round(float(kmh[top]), 1),
            "top_t": None if top is None else round(top / st.fps, 1),
            "runs": runs_of(st, tracks, tid)}


def all_reports(st, team_names: dict, min_s: float = 3.0) -> list[dict]:
    """Every player of the two teams who was followed for at least `min_s` seconds."""
    tracks = collect(st)
    out = [player_report(st, t, team_names, tracks) for t, d in tracks.items()
           if d["team"] in (TEAM_A, TEAM_B) and not beside_pitch(d) and (~np.isnan(d["xy"][:, 0])).sum() >= min_s * st.fps]
    return sorted(out, key=lambda r: (r["team"], r["id"]))


def pick_player(reports: list[dict]) -> dict | None:
    """A good first player to look at: the longest forward run that nothing speaks against."""
    best = max(((r["metres"] * (1.5 if r["kind"] == "forward" else 1) * (0.3 if r["check"] else 1), i)
                for i, p in enumerate(reports) for r in p["runs"]), default=None)
    return reports[best[1]] if best else (reports[0] if reports else None)


def describe(run: dict) -> str:
    """One run in plain words."""
    s = (f"{run['t']:.1f} s: {run['metres']:.0f} m in {run['seconds']:.1f} s, top speed {run['top_km_h']:.0f} km/h, "
         + {"forward": "towards goal", "back": "back towards their own goal", "across": "across the pitch"}[run["kind"]] + ".")
    if run["turns"]:
        s += f" {len(run['turns'])} change{'s' if len(run['turns']) > 1 else ''} of direction."
    if run["gap_start_m"] is not None and run["gap_end_m"] is not None:
        s += f" Nearest opponent: {run['gap_start_m']:.1f} m at the start, {run['gap_end_m']:.1f} m at the end."
    if run.get("took_defender"):
        s += " The nearest defender went along."
    if run.get("beyond_line_t") is not None:
        s += f" The run went beyond the last defender at {run['beyond_line_t']:.1f} s."
    a, b = run.get("space_before_%"), run.get("space_after_%")
    if a is not None and b is not None:
        s += f" The team's share of the space around the finish: {a}% before, {b}% after."
    if run["check"]:
        s += " Check by eye: " + "; ".join(run["check"]) + "."
    return s
