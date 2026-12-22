"""Team playbook: how each side played in this clip, with the examples behind every line.

    from pitchsight.playbook import build_playbook
    pb = build_playbook(st, team_names)

No formation (4-4-2 and so on) is named. Tested against published positions, splitting a team into
lines gave a different answer from one second to the next, so the average spots are shown instead.

Chapters for each team: shape with and without the ball, building and passing,
pressing, what happens after losing the ball, and runs. Every entry says how many
examples it rests on and when they happened, so it can be checked by eye:

- 3 or more examples: "repeated in this clip"
- 1 or 2: "seen once" / "seen twice", which is an event, not a habit

A short clip can only show what happened in it. Nothing here is a claim about how
a team usually plays.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .analysis import TEAM_A, TEAM_B
from .ask import _runs, build_index
from .focus import all_reports, ball_usable, beside_pitch, collect
from .pitch import PITCH

MIN_SHAPE_PLAYERS = 7      # fewer team-mates on camera than this and the shape isn't measured
CHANNEL = ("left", "centre", "right")


def evidence(n: int) -> str:
    return {0: "not seen", 1: "seen once", 2: "seen twice"}.get(n, "repeated in this clip")


def _up(st, team, xy):
    """Pitch metres with the team always attacking towards +x, its left wing at small y."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    if st.defends_left.get(team):
        return xy
    return np.stack([PITCH.length - xy[:, 0], PITCH.width - xy[:, 1]], 1)


def _channel(y: float) -> str:
    return CHANNEL[min(2, max(0, int(y / (PITCH.width / 3))))]


def _third(x: float) -> str:
    return ("own third", "middle third", "final third")[min(2, max(0, int(x / (PITCH.length / 3))))]


def _shape(st, tracks, team, frames) -> dict | None:
    """Average block over the given frames, sampled five times a second. The goalkeeper is left out
    when far behind everyone else (keepers often wear a third colour and aren't in the team at all)."""
    rows, places = [], {}
    ids = [t for t, d in tracks.items() if d["team"] == team and not beside_pitch(d)]
    step = max(1, round(st.fps / 5))
    for f in frames[::step]:
        here = [t for t in ids if not np.isnan(tracks[t]["xy"][f, 0])]
        if len(here) < MIN_SHAPE_PLAYERS:
            continue
        p = _up(st, team, [tracks[t]["xy"][f] for t in here])
        order = np.argsort(p[:, 0])
        if len(here) > 10 or p[order[1], 0] - p[order[0], 0] > 18:   # a keeper in team colours
            here = [here[i] for i in order[1:]]
            p = p[order[1:]]
        x, y = np.sort(p[:, 0]), np.sort(p[:, 1])
        rows.append((x[0], x[-1] - x[0], y[-1] - y[0], len(here), float(p[:, 0].mean()), float(p[:, 1].mean())))
        for t, q in zip(here, p):
            places.setdefault(t, []).append(q)
    if len(rows) < 5:
        return None
    r = np.array(rows)
    out = {"seconds": round(len(rows) * step / st.fps, 1), "players_on_camera": round(float(r[:, 3].mean()), 1),
           "back_line_m": round(float(r[:, 0].mean())), "length_m": round(float(r[:, 1].mean())),
           "width_m": round(float(r[:, 2].mean())),
           "centre": [round(float(r[:, 4].mean()), 1), round(float(r[:, 5].mean()), 1)],
           # average spots, attacking to the right; only players seen for a third of the time
           "spots": [{"id": int(t), "x": round(float(np.mean(q, 0)[0]), 1), "y": round(float(np.mean(q, 0)[1]), 1)}
                     for t, q in places.items() if len(q) >= len(rows) / 3]}
    return out


def _entry(title: str, text: str, moments: list[dict], n: int | None = None) -> dict:
    n = len(moments) if n is None else n
    return {"title": title, "text": text, "n": n, "evidence": evidence(n), "moments": moments[:8]}


def _with_ball(st, tracks, index, team, me, opp, have, book):
    """The chapters that need the ball: building, passing, pressing, reacting to a loss."""
    fps, n, ot, ev = st.fps, st.n_frames, st.owner_team, index["events"]
    T = lambda f: round(float(f) / fps, 1)  # noqa: E731

    # ---- building: where the ball was while they had it, and passes
    bf = [f for f in have if not np.isnan(st.ball_xy[f, 0])]
    if len(bf) >= fps:
        p = _up(st, team, st.ball_xy[bf])
        ch = Counter(_channel(y) for y in p[:, 1])
        top, k = ch.most_common(1)[0]
        touches = _runs(np.isin(np.arange(n), [f for f, q in zip(bf, p) if _channel(q[1]) == top]), int(fps), int(0.6 * fps))
        book.append({"chapter": "Building", **_entry(
            f"Ball mostly {'in the centre' if top == 'centre' else 'on the ' + top}",
            f"{round(100 * k / len(bf))}% of {me}'s time on the ball was in the {top} channel "
            f"(left {round(100 * ch['left'] / len(bf))}%, centre {round(100 * ch['centre'] / len(bf))}%, "
            f"right {round(100 * ch['right'] / len(bf))}%).",
            [{"t": T(x), "label": f"{me} in the {top} channel"} for x, _ in touches])})
    ps = [e for e in ev if e["type"] == "pass" and e["team"] == me and "length_m" in e]
    kinds = {"forward": [e for e in ps if e["forward_m"] > 3], "back": [e for e in ps if e["forward_m"] < -3]}
    kinds["sideways"] = [e for e in ps if e not in kinds["forward"] and e not in kinds["back"]]
    for k, es in kinds.items():
        if es:
            book.append({"chapter": "Passing", **_entry(
                {"forward": "Passes forward", "back": "Passes back", "sideways": "Passes across"}[k],
                (f"The one measured pass, {es[0]['length_m']:.0f} m." if len(ps) == 1 else
                 f"{len(es)} of {len(ps)} measured passes, {np.mean([e['length_m'] for e in es]):.0f} m on average."),
                [{"t": e["t"], "label": f"{e['length_m']:.0f} m pass"} for e in es])})
    long_ = [e for e in ps if e["length_m"] >= 25]
    if long_:
        book.append({"chapter": "Passing", **_entry("Long passes", f"{len(long_)} of {len(ps)} measured passes went 25 m or more.",
                                                    [{"t": e["t"], "label": f"{e['length_m']:.0f} m pass"} for e in long_])})

    # ---- pressing
    pr = [e for e in ev if e["type"] == "press" and e["pressing_team"] == me]
    if pr:
        won = [e for e in pr if "won the ball" in e["outcome"]]
        z = Counter()
        for e in pr:
            f = min(n - 1, round(e["t"] * fps))
            o = int(st.owner[f])
            if o in tracks and not np.isnan(tracks[o]["xy"][f, 0]):
                z[_third(_up(st, team, tracks[o]["xy"][f])[0, 0])] += 1
        where = f" Most started in the {z.most_common(1)[0][0]}." if z and z.most_common(1)[0][1] >= 2 else ""
        book.append({"chapter": "Pressing", **_entry(
            "Closing down the ball",
            f"{len(pr)} press{'es' if len(pr) > 1 else ''}, {np.mean([e['seconds'] for e in pr]):.1f} s long{' on average' if len(pr) > 1 else ''}, "
            f"with up to {(k := max(e['max_players'] for e in pr))} player{'s' if k > 1 else ''}. "
            f"{len(won) or 'None'} won the ball back.{where}",
            [{"t": e["t"], "label": e["outcome"].split(": ", 1)[-1]} for e in pr])})
    else:
        book.append({"chapter": "Pressing", **_entry("Closing down the ball",
                     f"{me} never kept an opponent on the ball under pressure for 0.6 s or more.", [])})

    # ---- after losing it: how fast does someone get within 5 m of the new carrier?
    lost = [e for e in ev if e["type"] == "possession_won" and e["team"] == opp and e["kept_s"] >= 1.0]
    times = []
    for e in lost:
        f0 = round(e["t"] * fps)
        hit = next((f for f in range(f0, min(n, f0 + int(5 * fps))) if ot[f] == 1 - team and st.pressure[f]), None)
        times.append(None if hit is None else (hit - f0) / fps)
    if lost:
        quick = [t for t in times if t is not None and t <= 2.0]
        book.append({"chapter": "After losing the ball", **_entry(
            "First player back to the ball",
            f"Lost it clearly {len(lost)} time{'s' if len(lost) > 1 else ''}. Someone within 5 m of the new carrier "
            f"inside 2 seconds: {('none of them' if len(lost) > 1 else 'no') if not quick else 'every time' if len(quick) == len(lost) > 1 else f'{len(quick)} of {len(lost)} times' if len(lost) > 1 else 'yes'}.",
            [{"t": e["t"], "label": "lost it, " + ("nobody close within 5 s" if t is None else f"pressed after {t:.1f} s")}
             for e, t in zip(lost, times)])})


def build_playbook(st, team_names: dict, index: dict | None = None, reports: list | None = None) -> dict:
    tracks = collect(st)
    index = index or build_index(st, team_names)
    reports = reports or all_reports(st, team_names)
    fps, n = st.fps, st.n_frames
    ot = st.owner_team
    T = lambda f: round(float(f) / fps, 1)  # noqa: E731
    ball = ball_usable(st)
    out = {}
    for team in (TEAM_A, TEAM_B):
        me, opp = team_names[team], team_names[1 - team]
        have, without = np.flatnonzero(ot == team), np.flatnonzero(ot == 1 - team)
        shape = ({"with_ball": _shape(st, tracks, team, have), "without_ball": _shape(st, tracks, team, without)} if ball
                 else {"whole_clip": _shape(st, tracks, team, np.arange(n))})
        book = []

        # ---- shape
        a, b, whole = (shape.get(k) for k in ("with_ball", "without_ball", "whole_clip"))
        spells = {k: _runs(ot == t, 0, max(1, int(fps))) for k, t in (("with", team), ("without", 1 - team))}
        for key, s, label in (("with", a, "With the ball"), ("without", b, "Without the ball")):
            if not s:
                continue
            txt = (f"{s['width_m']} m wide and {s['length_m']} m from back to front, last line "
                   f"{s['back_line_m']} m from their own goal.")
            if s["players_on_camera"] < 9:
                txt += f" About {s['players_on_camera']:.0f} outfield players were on camera."
            book.append({"chapter": "Shape", **_entry(label, txt, [{"t": T(q[0]), "label": f"{label.lower()}, {(q[1] - q[0]) / fps:.0f} s"}
                                                                   for q in spells[key]])})

        if whole:
            book.append({"chapter": "Shape", **_entry(
                "Through the whole clip", f"{whole['width_m']} m wide and {whole['length_m']} m from back to front, last line "
                f"{whole['back_line_m']} m from their own goal.", [], int(whole["seconds"]))})
            book[-1]["evidence"] = f"measured for {whole['seconds']:.0f} s"
        if ball:
            _with_ball(st, tracks, index, team, me, opp, have, book)

        # ---- runs
        rs = [(p["id"], r) for p in reports if p["team"] == me for r in p["runs"]]
        for key, title, keep in (
                ("beyond", "Runs beyond the last defender", lambda r: r.get("beyond_line_t") is not None),
                ("forward", "Runs towards goal", lambda r: r["phase"] is None and r["kind"] == "forward"),
                ("support", "Runs towards goal with the ball at a team-mate", lambda r: r["phase"] == "attack" and r["kind"] == "forward" and not r["on_ball"]),
                ("chase", "Runs forward while the other team had the ball", lambda r: r["phase"] == "defence" and r["kind"] == "forward"),
                ("back", "Runs back towards their own goal", lambda r: r["kind"] == "back" and not r["on_ball"])):
            es = [(i, r) for i, r in rs if keep(r)]
            if es:
                shaky = sum(bool(r["check"]) for _, r in es)
                txt = (f"{len(es)} run{'s' if len(es) > 1 else ''}, {np.mean([r['metres'] for _, r in es]):.0f} m{' on average' if len(es) > 1 else ''}, "
                       f"top speed {max(r['top_km_h'] for _, r in es):.0f} km/h.")
                if shaky:
                    txt += (" Check it by eye" if len(es) == 1 else f" Check {'both' if shaky == len(es) == 2 else shaky} by eye") + ", because the tracking was unsure."
                book.append({"chapter": "Runs", **_entry(title, txt, [
                    {"t": r["t"], "label": f"player {i}, {r['metres']:.0f} m", "player": i} for i, r in sorted(es, key=lambda q: q[1]["t"])])})
        out[me] = {"shape": shape, "entries": book, "seconds_on_ball": round(len(have) / fps, 1) if ball else None}
    return {"clip_seconds": round(n / fps, 1),
            "note": (f"Measured from {n / fps:.0f} seconds of one match. It shows what each team did in this clip, "
                     "not how they usually play."
                     + ("" if ball else " The ball couldn't be followed reliably in this clip, so passing, pressing and "
                                         "possession are left out.")),
            "teams": out}


def as_text(pb: dict) -> str:
    lines = [pb["note"]]
    for team, d in pb["teams"].items():
        lines += ["", team.upper() + (f"  ({d['seconds_on_ball']} s on the ball)" if d["seconds_on_ball"] is not None else "")]
        last = None
        for e in d["entries"]:
            if e["chapter"] != last:
                lines.append(f"  {e['chapter']}")
                last = e["chapter"]
            at = ", ".join(f"{m['t']:.1f} s" for m in e["moments"])
            lines.append(f"    - {e['title']} [{e['evidence']}]: {e['text']}" + (f" ({at})" if at else ""))
    return "\n".join(lines)
