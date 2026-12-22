"""Ask the match: plain-English questions answered from the tracking data.

    "When did Green's press break?"  ->  "At 11.6 s: White passed out of a
    2-player Green press that had lasted 1.8 s."  + the clip of that moment.

How it works
1. `build_index` turns the game state into a small, JSON-ready match index:
   a summary (possession, passes, pressing, top speeds, distance, defensive
   line height, space controlled), a one-row-per-second timeline and a list of
   timestamped events (possession won, passes, pressing spells with their
   outcome, sprints, the highest and deepest defensive line).
2. `ask` answers a question from that index only.
   - With Claude credentials, Claude reads the index and answers in one or two
     sentences, citing the moments (timestamps) it used. It is told to use
     only the measured facts and to say so when the data can't answer.
   - Without credentials, a rule-based answerer handles the common question
     types (pressing, press broken, passes, possession, turnovers, sprints,
     distance, defensive/offside line, space controlled, summary).
3. `cut_moment` / `still_at` cut a short clip or a still of the cited moment
   from the rendered tactical board, so every answer can be checked by eye.

Every answer carries `moments` ([{"t": seconds, "label": ...}]) and `source`
("claude" or "rules").
"""
from __future__ import annotations

import json
import re
import subprocess

import numpy as np

from .analysis import TEAM_A, TEAM_B
from .pitch import PITCH
from . import pitch_control as pc

MODEL = "claude-opus-5-6"
SPRINT_KMH = 25.0
PRESS_GAP_S = 0.5      # gaps up to this long don't end a pressing spell
PRESS_MIN_S = 0.6      # shorter spells are noise
OUTCOME_WINDOW_S = 2.0


# --------------------------------------------------------------------------- index

def _zone(x, y, attacking_right: bool | None = None) -> str:
    third = "left third" if x < PITCH.length / 3 else ("middle third" if x < 2 * PITCH.length / 3 else "right third")
    side = "near side" if y > PITCH.width * 2 / 3 else ("far side" if y < PITCH.width / 3 else "centre")
    return f"{third}, {side}"


def _runs(mask: np.ndarray, gap: int, min_len: int):
    """[start, end) runs of True, bridging gaps up to `gap` frames."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    runs, s, last = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - last > gap + 1:
            runs.append((s, last + 1))
            s = i
        last = i
    runs.append((s, last + 1))
    return [(a, b) for a, b in runs if b - a >= min_len]


def build_index(st, team_names: dict) -> dict:
    n, fps = st.n_frames, st.fps
    T = lambda f: round(float(f) / fps, 1)  # noqa: E731
    name = lambda t: team_names.get(t, f"team {t}")  # noqa: E731
    team_of = {}
    for row in st.tracks:
        for p in row:
            if p["team"] in (TEAM_A, TEAM_B):
                team_of.setdefault(p["id"], p["team"])

    def where(f, tid):
        for p in st.tracks[f]:
            if p["id"] == tid:
                return p["xy"]
        return None

    events = []

    # possession won (debounced team possession changes), with how long the team then kept it
    ot = st.owner_team
    changes, last = [], -1
    for f in range(n):
        t = int(ot[f])
        if t in (TEAM_A, TEAM_B) and t != last:
            changes.append((f, t, last))
            last = t
    for i, (f, t, prev) in enumerate(changes):
        nxt = changes[i + 1][0] if i + 1 < len(changes) else n
        xy = st.ball_xy[f] if not np.isnan(st.ball_xy[f, 0]) else where(f, int(st.owner[f]))
        ev = {"t": T(f), "type": "possession_won" if prev != -1 else "first_possession", "team": name(t),
              "kept_s": round((nxt - f) / fps, 1)}
        if xy is not None:
            ev["zone"] = _zone(*xy)
        events.append(ev)

    # passes
    for f, tm, a, b in st.passes:
        xa = xb = None
        for g in range(max(0, f - int(fps)), f):
            if st.owner[g] == a:
                xa = where(g, int(a))
        xb = where(f, int(b))
        ev = {"t": T(f), "type": "pass", "team": name(tm), "from_track": int(a), "to_track": int(b)}
        if xa is not None and xb is not None:
            ev["length_m"] = round(float(np.linalg.norm(xb - xa)), 1)
            ev["forward_m"] = round(float((xb[0] - xa[0]) * (1 if st.defends_left.get(tm) else -1)), 1)
            ev["zone"] = _zone(*xb)
        events.append(ev)

    # pressing spells (per pressing team), with what happened next
    for presser_team in (TEAM_A, TEAM_B):
        carrier_team = 1 - presser_team
        mask = np.array([len(st.pressure[f]) > 0 and ot[f] == carrier_team for f in range(n)])
        for a, b in _runs(mask, int(PRESS_GAP_S * fps), int(PRESS_MIN_S * fps)):
            k = max(len(p) for p in st.pressure[a:b])
            w = min(n, b + int(OUTCOME_WINDOW_S * fps))
            won = next((g for g in range(a, w) if ot[g] == presser_team), None)
            passed_out = next((p for p in st.passes if a <= p[0] < w and p[1] == carrier_team), None)
            if won is not None and (passed_out is None or won < passed_out[0]):
                outcome, ot_f = f"{name(presser_team)} won the ball", won
            elif passed_out is not None:
                outcome, ot_f = f"press broken: {name(carrier_team)} passed out of it", passed_out[0]
            elif b >= n - 1:
                outcome, ot_f = "the clip ended during the press", b
            else:
                outcome, ot_f = f"press broken: {name(carrier_team)} kept the ball", b
            xy = where(a, int(st.owner[a])) if st.owner[a] != -1 else None
            ev = {"t": T(a), "end_t": T(b), "type": "press", "pressing_team": name(presser_team),
                  "pressed_team": name(carrier_team), "max_players": int(k), "seconds": round(float(b - a) / fps, 1),
                  "outcome": outcome, "outcome_t": T(ot_f)}
            if xy is not None:
                ev["zone"] = _zone(*xy)
            events.append(ev)

    # sprints
    for tid, sp in st.speed.items():
        tm = team_of.get(tid)
        if tm is None:
            continue
        s = np.nan_to_num(sp, nan=0.0)
        for a, b in _runs(s >= SPRINT_KMH, int(0.3 * fps), int(0.5 * fps)):
            f = a + int(np.argmax(s[a:b]))
            events.append({"t": T(f), "type": "sprint", "team": name(tm), "track": int(tid),
                           "top_km_h": round(float(s[f]), 1), "seconds": round((b - a) / fps, 1)})

    # defensive line extremes, per defending team (distance from its own goal)
    line_ev = {}
    for f in range(n):
        x = st.offside_x[f]
        if np.isnan(x) or ot[f] not in (TEAM_A, TEAM_B):
            continue
        dfd = 1 - int(ot[f])
        h = float(x if st.defends_left.get(dfd) else PITCH.length - x)
        cur = line_ev.setdefault(dfd, {"hi": (h, f), "lo": (h, f), "all": []})
        cur["all"].append(h)
        if h > cur["hi"][0]:
            cur["hi"] = (h, f)
        if h < cur["lo"][0]:
            cur["lo"] = (h, f)
    for dfd, d in line_ev.items():
        events.append({"t": T(d["hi"][1]), "type": "highest_defensive_line", "team": name(dfd),
                       "m_from_own_goal": round(d["hi"][0], 1)})
        events.append({"t": T(d["lo"][1]), "type": "deepest_defensive_line", "team": name(dfd),
                       "m_from_own_goal": round(d["lo"][0], 1)})
    events.sort(key=lambda e: e["t"])

    # one row per second
    timeline = []
    for f in range(0, n, int(fps)):
        g = slice(f, min(n, f + int(fps)))
        o = ot[g][ot[g] >= 0]
        row = {"t": T(f), "in_possession": name(int(np.bincount(o).argmax())) if len(o) else "loose ball"}
        bx = st.ball_xy[g]
        bx = bx[~np.isnan(bx[:, 0])]
        if len(bx):
            row["ball_zone"] = _zone(*np.median(bx, 0))
        row["max_pressers"] = max(len(p) for p in st.pressure[g])
        A = [p for p in st.tracks[f] if p["team"] == TEAM_A]
        B = [p for p in st.tracks[f] if p["team"] == TEAM_B]
        if st.H[f] is not None and len(A) >= 3 and len(B) >= 3:
            P = pc.control([p["xy"] for p in A], [p["v"] for p in A], [p["xy"] for p in B], [p["v"] for p in B])
            vis = pc.visible_mask(st.H[f], st.frame_shape)
            if vis.sum():
                row[f"space_{name(TEAM_A)}_%"] = int(round(100 * float(P[vis].mean())))
        timeline.append(row)

    # summary
    owned = ot[ot >= 0]
    top = []
    for tid, sp in st.speed.items():
        if tid in team_of and np.isfinite(sp).any():
            f = int(np.nanargmax(sp))
            top.append((float(sp[f]), tid, f))
    top.sort(reverse=True)
    dist = sorted(((float(np.nanmax(d)), tid) for tid, d in st.distance.items()
                   if tid in team_of and len(d) and np.isfinite(d).any()), reverse=True)
    space_key = f"space_{name(TEAM_A)}_%"
    sp_vals = [r[space_key] for r in timeline if space_key in r]
    summary = {
        "clip_seconds": T(n),
        "teams": [name(TEAM_A), name(TEAM_B)],
        "possession_%": {name(k): (round(100 * float((owned == k).mean())) if len(owned) else None) for k in (0, 1)},
        "passes": {name(k): sum(1 for p in st.passes if p[1] == k) for k in (0, 1)},
        "pressing_seconds": {name(k): round(sum(e["seconds"] for e in events
                                                 if e["type"] == "press" and e["pressing_team"] == name(k)), 1)
                             for k in (0, 1)},
        "fastest_players": [{"track": int(tid), "team": name(team_of[tid]), "km_h": round(v, 1), "t": T(f)}
                            for v, tid, f in top[:3]],
        "most_distance": [{"track": int(tid), "team": name(team_of[tid]), "m": round(v)} for v, tid in dist[:3]],
        "average_defensive_line_m_from_own_goal": {name(k): round(float(np.mean(d["all"])), 1)
                                                   for k, d in line_ev.items()},
        f"average_space_controlled_{name(TEAM_A)}_%": round(float(np.mean(sp_vals))) if sp_vals else None,
    }
    return {
        "notes": ("Measured by computer vision from one broadcast camera. Teams are named by kit colour unless "
                  "renamed. Track numbers are tracker IDs, not shirt numbers. Pitch is 105 x 68 m; x runs from "
                  "the left goal on screen. Pressing = opponents within 5 m of the ball carrier. Only the part "
                  "of the pitch the camera sees is measured."),
        "summary": summary,
        "events": events,
        "timeline": timeline,
    }


# --------------------------------------------------------------------------- answering

def _team_in(q: str, index: dict) -> str | None:
    ql = q.lower()
    hits = [t for t in index["summary"]["teams"] if t.lower() in ql]
    return hits[0] if len(hits) == 1 else None


def _fmt_t(t: float) -> str:
    return f"{t:.1f} s"


def _outcome(e: dict) -> str:
    return e["outcome"].split(": ", 1)[-1]


def rule_answer(question: str, index: dict) -> dict:
    q = question.lower()
    ev, sm = index["events"], index["summary"]
    teams = sm["teams"]
    team = _team_in(question, index)

    def res(answer, moments):
        seen, ms = set(), []
        for m in moments:
            if m["t"] not in seen:
                seen.add(m["t"])
                ms.append(m)
        return {"answer": answer, "moments": ms, "source": "rules"}

    if re.search(r"\b(score|scored|goals?|shots?|fouls?|cards?|penalt|corner|free kick|referee|assist)", q):
        return res("Goals, shots, fouls and set pieces aren't in the tracking data, so I can't answer that. "
                   "I can answer about pressing, passes, possession, turnovers, speed, distance, the defensive "
                   "line and space controlled.", [])

    presses = [e for e in ev if e["type"] == "press"]
    if re.search(r"\bpress", q):
        if team:  # "Green's press" = presses BY that team unless the question says "against"/"under"
            against = re.search(r"against|under|beat|escape", q)
            presses = [e for e in presses if (e["pressed_team"] if against else e["pressing_team"]) == team]
        if not presses:
            return res("I didn't measure any pressing spell" + (f" involving {team}" if team else "") +
                       " (opponents within 5 m of the ball carrier for at least 0.6 s).", [])
        if re.search(r"break|broke|broken|beat|escape|play(ed)? through|bypass", q):
            broken = [e for e in presses if e["outcome"].startswith("press broken")]
            if not broken:
                won = [e for e in presses if "won the ball" in e["outcome"]]
                return res("No press was broken" + (f": every {team} press ended with them winning the ball."
                                                    if team and won else "."),
                           [{"t": e["outcome_t"], "label": _outcome(e)} for e in won[:3]])
            e = max(broken, key=lambda e: (e["max_players"], e["seconds"]))
            how = e["outcome"].split(": ", 1)[1]
            m = len(broken) - 1
            extra = (f" {m} other press{'es were' if m > 1 else ' was'} broken too." if m else "")
            return res(f"At {_fmt_t(e['outcome_t'])}: {how} after a {e['seconds']} s {e['pressing_team']} press "
                       f"with up to {e['max_players']} player{'s' if e['max_players'] > 1 else ''}"
                       f"{' in the ' + e['zone'] if 'zone' in e else ''}.{extra}",
                       [{"t": e["t"], "label": f"{e['pressing_team']} press starts"},
                        {"t": e["outcome_t"], "label": _outcome(e)}])
        if re.search(r"won|win|regain|turnover|work", q):
            won = [e for e in presses if "won the ball" in e["outcome"]]
            if not won:
                return res("None of the measured presses won the ball back.", [])
            return res(f"{len(won)} of {len(presses)} presses won the ball back, first at {_fmt_t(won[0]['outcome_t'])}.",
                       [{"t": e["outcome_t"], "label": _outcome(e)} for e in won[:4]])
        e = max(presses, key=lambda e: (e["max_players"], e["seconds"]))
        tot = {t: sm["pressing_seconds"][t] for t in teams}
        return res(f"The biggest press was {e['pressing_team']} at {_fmt_t(e['t'])}: up to {e['max_players']} players "
                   f"for {e['seconds']} s{' in the ' + e['zone'] if 'zone' in e else ''}, and {_outcome(e)}. "
                   f"Pressing time overall: {teams[0]} {tot[teams[0]]} s, {teams[1]} {tot[teams[1]]} s.",
                   [{"t": e["t"], "label": f"{e['pressing_team']} press, {e['max_players']} players"},
                    {"t": e["outcome_t"], "label": _outcome(e)}])

    if re.search(r"\b(fast|fastest|sprint\w*|quick\w*|speed|pace|km)\b", q):
        fp = [p for p in sm["fastest_players"] if not team or p["team"] == team]
        if not fp:
            return res("I have no speed readings for that team.", [])
        p = fp[0]
        return res(f"The fastest reading was {p['km_h']} km/h by a {p['team']} player (track {p['track']}) "
                   f"at {_fmt_t(p['t'])}.", [{"t": p["t"], "label": f"{p['km_h']} km/h"}])

    if re.search(r"distance|ran (the )?most|work ?rate|covered", q):
        d = [p for p in sm["most_distance"] if not team or p["team"] == team]
        if not d:
            return res("I have no distance readings for that team.", [])
        return res(f"A {d[0]['team']} player (track {d[0]['track']}) covered the most ground: {d[0]['m']} m "
                   f"in {sm['clip_seconds']} s.", [])

    if re.search(r"offside|defensive line|back line|high line|line (was|is)|deep", q):
        cands = [e for e in ev if e["type"] in ("highest_defensive_line", "deepest_defensive_line")
                 and (not team or e["team"] == team)]
        want = "deepest_defensive_line" if re.search(r"deep|low|drop", q) else "highest_defensive_line"
        c = [e for e in cands if e["type"] == want]
        if not c:
            return res("The offside line wasn't measured for that team.", [])
        c.sort(key=lambda e: -e["m_from_own_goal"] if want.startswith("highest") else e["m_from_own_goal"])
        e = c[0]
        avg = sm["average_defensive_line_m_from_own_goal"].get(e["team"])
        word = "highest" if want.startswith("highest") else "deepest"
        return res(f"{e['team']}'s line was {word} at {_fmt_t(e['t'])}, {e['m_from_own_goal']} m from their own goal"
                   f"{f' (average {avg} m)' if avg is not None else ''}.",
                   [{"t": e["t"], "label": f"{word} {e['team']} line"}])

    if re.search(r"space|control|dominat|territory", q):
        key = next((k for k in index["timeline"][0] if k.startswith("space_")), None) if index["timeline"] else None
        rows = [r for r in index["timeline"] if key and key in r]
        if not rows:
            return res("Pitch control wasn't measured on this clip.", [])
        a = teams[0]
        best = max(rows, key=lambda r: r[key] if team != teams[1] else -r[key])
        lead = team or (a if sm[f"average_space_controlled_{a}_%"] >= 50 else teams[1])
        avg_a = sm[f"average_space_controlled_{a}_%"]
        avg = avg_a if lead == a else 100 - avg_a
        peak = best[key] if lead == a else 100 - best[key]
        return res(f"{lead} controlled {avg}% of the visible space on average, peaking at {peak}% around "
                   f"{_fmt_t(best['t'])}.", [{"t": best["t"], "label": f"{lead} {peak}% of the space"}])

    if re.search(r"pass", q):
        ps = [e for e in ev if e["type"] == "pass" and (not team or e["team"] == team)]
        if not ps:
            return res("I didn't detect a completed pass" + (f" by {team}." if team else "."), [])
        fwd = [e for e in ps if "forward_m" in e]
        best = max(fwd, key=lambda e: e["forward_m"]) if fwd else ps[0]
        counts = ", ".join(f"{t} {sm['passes'][t]}" for t in teams)
        txt = f"Completed passes: {counts}."
        if fwd and best["forward_m"] > 0:
            txt += f" The most progressive was {best['team']} at {_fmt_t(best['t'])}, {best['forward_m']} m forward."
        elif fwd:
            longest = max(fwd, key=lambda e: e["length_m"])
            best = longest
            txt += (f" None of the measured passes went forward; the longest was {longest['team']} at "
                    f"{_fmt_t(longest['t'])}, {longest['length_m']} m.")
        return res(txt, [{"t": e["t"], "label": f"{e['team']} pass" + (f", {e['length_m']} m" if "length_m" in e else "")} for e in ([best] + [e for e in ps if e is not best])[:4]])

    if re.search(r"lose|lost|turn ?over|give away|gave away|won the ball|win the ball|regain|counter", q):
        w = [e for e in ev if e["type"] == "possession_won" and e["kept_s"] >= 1.0]  # skip 50/50 flicker
        if team:
            w = [e for e in w if (e["team"] != team if re.search(r"lose|lost|give|gave", q) else e["team"] == team)]
        if not w:
            return res("I didn't see the ball change hands" + (" that way." if team else "."), [])
        return res(("The ball clearly changed hands" if not team else "The clean turnovers were") + " at " + ", ".join(
            f"{_fmt_t(e['t'])} ({e['team']} won it{' in the ' + e['zone'] if 'zone' in e else ''})" for e in w[:4]) + ".",
            [{"t": e["t"], "label": f"{e['team']} win the ball"} for e in w[:4]])

    if re.search(r"possession|ball more|had the ball|who (had|has)", q):
        p = sm["possession_%"]
        if p[teams[0]] == p[teams[1]]:
            return res(f"Possession was level: {teams[0]} {p[teams[0]]}%, {teams[1]} {p[teams[1]]}% of the time "
                       "someone had the ball.", [])
        lead = max(teams, key=lambda t: p[t] or 0)
        return res(f"{lead} had more of the ball: {teams[0]} {p[teams[0]]}%, {teams[1]} {p[teams[1]]}% "
                   "of the time someone had it.", [])

    # fallback: summary
    p, ps = sm["possession_%"], sm["passes"]
    big = max(presses, key=lambda e: (e["max_players"], e["seconds"])) if presses else None
    txt = (f"In {sm['clip_seconds']} s: possession {teams[0]} {p[teams[0]]}% / {teams[1]} {p[teams[1]]}%, "
           f"passes {ps[teams[0]]} / {ps[teams[1]]}.")
    if big:
        txt += f" The biggest press was {big['pressing_team']} at {_fmt_t(big['t'])}: {_outcome(big)}."
    txt += " I can answer about pressing, passes, possession, turnovers, speed, distance, the defensive line and space."
    return res(txt, [{"t": big["t"], "label": "biggest press"}] if big else [])


def llm_answer(question: str, index: dict, log=print) -> dict | None:
    try:
        import anthropic
    except ImportError:
        return None
    system = (
        "You answer questions about one football clip from computer-vision tracking data. "
        "You get a match index (summary, timestamped events, one row per second). "
        "Answer in at most two plain sentences, like a sharp tactics analyst. Use only the facts in the index; "
        "never invent names, shirt numbers, scores or events. Track numbers are tracker IDs, not shirt numbers. "
        "If the data can't answer, say so and say what it can answer. "
        "Cite the moments you used as timestamps in seconds from the index. "
        'Return JSON only: {"answer": str, "moments": [{"t": number, "label": str}]} with at most 4 moments.'
    )
    try:
        client = anthropic.Anthropic()
        resp = client.beta.messages.create(
            model=MODEL,
            max_tokens=2000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low"},
            system=system,
            messages=[{"role": "user", "content": f"Match index:\n{json.dumps(index)}\n\nQuestion: {question}"}],
        )
    except Exception as e:  # no credentials, no network, API error
        log(f"ask: Claude unavailable ({type(e).__name__}); answering with rules")
        return None
    if resp.stop_reason != "end_turn":
        return None
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        out = json.loads(text)
        dur = index["summary"]["clip_seconds"]
        moments = [{"t": round(float(m["t"]), 1), "label": str(m.get("label", ""))}
                   for m in out.get("moments", []) if 0 <= float(m["t"]) <= dur][:4]
        return {"answer": str(out["answer"]).strip(), "moments": moments, "source": "claude"}
    except (ValueError, KeyError, TypeError):
        log("ask: could not parse Claude's reply; answering with rules")
        return None


def ask(question: str, index: dict, use_llm: bool = True, log=print) -> dict:
    question = (question or "").strip()
    if not question:
        return {"answer": "Ask me something about the clip, like \"When did the press break?\"",
                "moments": [], "source": "rules"}
    out = llm_answer(question, index, log) if use_llm else None
    return out or rule_answer(question, index)


# --------------------------------------------------------------------------- moments

def cut_moment(video: str, t: float, out: str, before: float = 2.0, after: float = 3.0) -> str:
    """Short H.264 clip around `t` seconds of `video` (e.g. the rendered tactical board)."""
    s = max(0.0, t - before)
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-ss", f"{s:.2f}", "-i", video, "-t", f"{before + after:.2f}",
                           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", "-an", out])
    return out


def still_at(video: str, t: float, out: str) -> str:
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", video, "-frames:v", "1",
                           "-q:v", "2", out])
    return out
