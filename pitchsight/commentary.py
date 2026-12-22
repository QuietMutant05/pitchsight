"""Plain-English commentary for each phase of play.

1. `extract_phases` cuts the clip into phases (spells of possession, loose
   balls) and measures what happened in each one from the game state: who had
   the ball, passes, how hard the other team pressed, how much of the visible
   pitch each team controlled, how high the defensive line stood, sprints.
2. `llm_commentary` hands those facts (and only those facts) to Claude, which
   writes one short line per phase in the voice of a tactics analyst.
3. `template_commentary` writes the same lines from rules, so the demo still
   works offline or with no API credentials.

Credentials for the LLM path: `ant auth login`, or set ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import json

import numpy as np

from .analysis import OTHER, TEAM_A, TEAM_B
from .pitch import PITCH
from . import pitch_control as pc

MODEL = "claude-opus-5-6"


def extract_phases(st, team_names: dict, min_len_s: float = 2.5) -> list[dict]:
    n, fps = st.n_frames, st.fps
    owner_team = st.owner_team
    # possession label per frame, with loose-ball gaps absorbed by the previous holder for up to 1 s
    lab = np.full(n, -1)
    last, gap = -1, 0
    for f in range(n):
        if owner_team[f] in (TEAM_A, TEAM_B):
            last, gap = owner_team[f], 0
        else:
            gap += 1
            if gap > fps:
                last = -1
        lab[f] = last
    segs, s = [], 0
    for f in range(1, n + 1):
        if f == n or lab[f] != lab[s]:
            segs.append([s, f, int(lab[s])])
            s = f
    # merge very short segments into their neighbour
    merged = []
    for seg in segs:
        if merged and (seg[1] - seg[0]) < min_len_s * fps:
            merged[-1][1] = seg[1]
        else:
            merged.append(seg)
    if len(merged) > 1 and (merged[0][1] - merged[0][0]) < min_len_s * fps:
        merged[1][0] = merged[0][0]
        merged = merged[1:]

    # split long spells into chunks of at most ~6 s so captions keep moving
    chunks = []
    for a, b, team in merged:
        k = max(1, int(round((b - a) / (6 * fps))))
        edges = np.linspace(a, b, k + 1).astype(int)
        chunks += [(int(x), int(y), team) for x, y in zip(edges[:-1], edges[1:])]
    phases = []
    for a, b, team in chunks:
        rows = st.tracks[a:b]
        poss = team if team in (TEAM_A, TEAM_B) else None
        passes = [p for p in st.passes if a <= p[0] < b]
        press_frames = sum(1 for pr in st.pressure[a:b] if pr)
        max_pressers = max((len(pr) for pr in st.pressure[a:b]), default=0)
        # pitch control share for the team in possession, sampled every 0.5 s
        shares = []
        for f in range(a, b, max(1, int(fps / 2))):
            A = [p for p in st.tracks[f] if p["team"] == TEAM_A]
            B = [p for p in st.tracks[f] if p["team"] == TEAM_B]
            if st.H[f] is None or len(A) < 3 or len(B) < 3:
                continue
            P = pc.control([p["xy"] for p in A], [p["v"] for p in A], [p["xy"] for p in B], [p["v"] for p in B])
            vis = pc.visible_mask(st.H[f], st.frame_shape)
            if vis.sum():
                shares.append(float(P[vis].mean()))
        ctrl_a = float(np.mean(shares)) if shares else None
        ball = st.ball_xy[a:b]
        ball = ball[~np.isnan(ball[:, 0])]
        line = st.offside_x[a:b]
        line = line[~np.isnan(line)]
        fastest = None
        for k, sp in st.speed.items():
            v = sp[a:b]
            v = v[~np.isnan(v)]
            if len(v) and (fastest is None or v.max() > fastest[1]):
                tm = next((p["team"] for r in rows for p in r if p["id"] == k), OTHER)
                if tm != OTHER:
                    fastest = (k, float(v.max()), tm)
        def name(t):
            return team_names.get(t, f"team {t}")
        ph = {
            "start_s": round(a / fps, 1),
            "end_s": round(b / fps, 1),
            "in_possession": name(poss) if poss is not None else "nobody (loose ball)",
            "passes_completed": len(passes),
            "seconds_under_pressure": round(press_frames / fps, 1),
            "most_opponents_pressing_at_once": int(max_pressers),
            "space_controlled_by_" + name(TEAM_A).replace(" ", "_"): None if ctrl_a is None else round(ctrl_a * 100),
            "ball_zone": None,
            "defensive_line_m_from_left_goal": None if len(line) == 0 else round(float(np.median(line)), 1),
            "fastest_player": None if fastest is None else {"track": fastest[0], "team": name(fastest[2]),
                                                             "km_h": round(fastest[1], 1)},
        }
        if len(ball):
            x = float(np.median(ball[:, 0]))
            third = "left third" if x < PITCH.length / 3 else ("middle third" if x < 2 * PITCH.length / 3 else "right third")
            ph["ball_zone"] = third
        ph["_frames"] = (a, b)
        phases.append(ph)
    return phases


def template_commentary(phases: list[dict], team_names: dict) -> list[tuple[float, str]]:
    out = []
    a_name, b_name = team_names.get(TEAM_A, "Team A"), team_names.get(TEAM_B, "Team B")
    a_key = "space_controlled_by_" + a_name.replace(" ", "_")
    prev = None
    for ph in phases:
        who = ph["in_possession"]
        loose = who.startswith("nobody")
        other = None if loose else (b_name if who == a_name else a_name)
        zone = ph["ball_zone"]
        if loose:
            first = "The ball is loose" + (f" in the {zone}" if zone else "")
        elif who == prev:
            first = f"{who} keep the ball" + (f" in the {zone}" if zone else "")
        else:
            first = f"{who} win the ball" + (f" in the {zone}" if zone else "") if prev else \
                    f"{who} on the ball" + (f" in the {zone}" if zone else "")
        prev = who if not loose else prev
        parts = [first]
        if ph["passes_completed"]:
            n = ph["passes_completed"]
            parts.append("one pass connects" if n == 1 else f"{n} passes connect")
        if ph["seconds_under_pressure"] >= 1.0 and other:
            k = ph["most_opponents_pressing_at_once"]
            parts.append(f"{other} press" + (" with one player" if k == 1 else f" with up to {k} players"))
        ctrl = ph.get(a_key)
        if ctrl is not None and abs(ctrl - 50) >= 8:
            lead = a_name if ctrl > 50 else b_name
            parts.append(f"{lead} control {max(ctrl, 100 - ctrl)}% of the space on screen")
        line = parts[0]
        if len(parts) > 1:
            line += ", " + ", ".join(parts[1:-1]) + (" and " if len(parts) > 2 else "") + parts[-1]
        out.append((ph["start_s"], line[0].upper() + line[1:] + "."))
    return out


def llm_commentary(phases: list[dict], team_names: dict, log=print) -> list[tuple[float, str]] | None:
    """One line per phase from Claude, using only the measured facts. None if unavailable."""
    try:
        import anthropic
    except ImportError:
        return None
    facts = [{k: v for k, v in ph.items() if not k.startswith("_")} for ph in phases]
    system = (
        "You are a football tactics analyst writing captions for a short tracking-data video. "
        "For each phase you get measured facts from computer vision. Write one caption per phase, "
        "at most 16 words, in plain English, present tense, like a sharp analyst on TV. "
        "Use only the facts given; never invent names, scores, shirt numbers or events. "
        "Track numbers are not shirt numbers, so don't mention them. "
        "Return JSON only: a list of objects with keys start_s and caption."
    )
    try:
        client = anthropic.Anthropic()
        resp = client.beta.messages.create(
            model=MODEL,
            max_tokens=4000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low"},
            system=system,
            messages=[{"role": "user", "content": json.dumps(facts)}],
        )
    except anthropic.AuthenticationError:
        log("commentary: no Claude credentials (run `ant auth login` or set ANTHROPIC_API_KEY); using templates")
        return None
    except anthropic.APIConnectionError:
        log("commentary: could not reach the Claude API; using templates")
        return None
    except anthropic.APIStatusError as e:
        log(f"commentary: Claude API error {e.status_code}; using templates")
        return None
    except Exception as e:  # e.g. no credentials configured: the client can't build a request
        log(f"commentary: Claude unavailable ({e}); using templates")
        return None
    if resp.stop_reason != "end_turn":
        log(f"commentary: stopped with {resp.stop_reason}; using templates")
        return None
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        items = json.loads(text)
        return [(float(i["start_s"]), str(i["caption"]).strip()) for i in items]
    except (ValueError, KeyError, TypeError):
        log("commentary: could not parse Claude's reply; using templates")
        return None


def commentary(st, team_names: dict, use_llm: bool = True, log=print):
    phases = extract_phases(st, team_names)
    lines = llm_commentary(phases, team_names, log) if use_llm else None
    source = "claude" if lines else "template"
    if not lines:
        lines = template_commentary(phases, team_names)
    return lines, phases, source
