"""Render the side-by-side broadcast + tactics video."""
from __future__ import annotations

from collections import defaultdict, deque

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analysis import OTHER, TEAM_A, TEAM_B, GameState
from .pitch import PITCH, to_image
from . import pitch_control as pc

# Blaugrana-inspired UI palette (BGR)
NAVY = (75, 31, 11)
PANEL = (96, 44, 20)
PANEL_EDGE = (140, 70, 35)
GARNET = (68, 0, 165)
GOLD = (0, 187, 237)
WHITE = (245, 245, 245)
MUTED = (200, 170, 150)
OTHER_COL = (40, 40, 40)

FONT_DIR = "/usr/share/fonts/opentype/inter/"


def _font(name, size):
    try:
        return ImageFont.truetype(FONT_DIR + name, size)
    except OSError:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)


F_TITLE = _font("Inter-Bold.otf", 34)
F_SUB = _font("Inter-Regular.otf", 17)
F_H = _font("Inter-SemiBold.otf", 17)
F_B = _font("Inter-Regular.otf", 15)
F_BIG = _font("Inter-Bold.otf", 26)
F_S = _font("Inter-Medium.otf", 11)
F_COMM = _font("Inter-SemiBold.otf", 19)


def color_name(bgr) -> str:
    b, g, r = bgr
    hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if v < 60:
        return "Black"
    if s < 45:
        return "White" if v > 150 else "Grey"
    if h < 8 or h >= 170:
        return "Red"
    if h < 22:
        return "Orange"
    if h < 34:
        return "Yellow"
    if h < 85:
        return "Green"
    if h < 100:
        return "Cyan"
    if h < 130:
        return "Blue"
    return "Purple"


def team_display_names(st, team_names: dict | None = None) -> dict:
    """{team id: display name}; kit colour names unless overridden, e.g. {"Red": "FC Barcelona"}."""
    tname = {TEAM_A: color_name(st.team_colors.get(TEAM_A, (255, 255, 255))),
             TEAM_B: color_name(st.team_colors.get(TEAM_B, (0, 255, 0)))}
    # white shirts on a dim day come out grey: call the clearly lighter team white
    light = {t: sum(st.team_colors.get(t, (0, 0, 0))) / 3 for t in tname}
    for t in tname:
        if tname[t] == "Grey" and light[t] > light[1 - t] + 40:
            tname[t] = "White"
    if tname[TEAM_A] == tname[TEAM_B]:
        tname = {TEAM_A: "Team A", TEAM_B: "Team B"}
    if team_names:
        tname = {k: team_names.get(v, v) for k, v in tname.items()}
    return tname


class PitchCanvas:
    """Top-down pitch drawing with metres -> pixel mapping."""

    def __init__(self, w: int, h: int, pad: int = 10):
        self.w, self.h, self.pad = w, h, pad
        self.s = min((w - 2 * pad) / PITCH.length, (h - 2 * pad) / PITCH.width)
        self.ox = (w - PITCH.length * self.s) / 2
        self.oy = (h - PITCH.width * self.s) / 2
        self.base = self._draw_base()

    def px(self, xy):
        xy = np.atleast_2d(xy)
        return np.stack([self.ox + xy[:, 0] * self.s, self.oy + xy[:, 1] * self.s], 1).astype(int)

    def _draw_base(self):
        img = np.zeros((self.h, self.w, 3), np.uint8)
        img[:] = (40, 92, 38)
        n = 12
        for i in range(n):
            if i % 2 == 0:
                x0 = int(self.ox + i * PITCH.length / n * self.s)
                x1 = int(self.ox + (i + 1) * PITCH.length / n * self.s)
                img[int(self.oy): int(self.oy + PITCH.width * self.s), x0:x1] = (46, 104, 44)
        L, W, c = PITCH.length, PITCH.width, (220, 230, 220)
        P = self.px

        def line(a, b):
            cv2.line(img, tuple(P(a)[0]), tuple(P(b)[0]), c, 1, cv2.LINE_AA)

        def rect(x0, y0, x1, y1):
            cv2.rectangle(img, tuple(P((x0, y0))[0]), tuple(P((x1, y1))[0]), c, 1, cv2.LINE_AA)

        rect(0, 0, L, W)
        line((L / 2, 0), (L / 2, W))
        cv2.circle(img, tuple(P((L / 2, W / 2))[0]), int(PITCH.centre_circle_radius * self.s), c, 1, cv2.LINE_AA)
        cv2.circle(img, tuple(P((L / 2, W / 2))[0]), 2, c, -1)
        for x0, sgn in ((0, 1), (L, -1)):
            pb, gb = PITCH.penalty_box_length, PITCH.goal_box_length
            rect(x0, (W - PITCH.penalty_box_width) / 2, x0 + sgn * pb, (W + PITCH.penalty_box_width) / 2)
            rect(x0, (W - PITCH.goal_box_width) / 2, x0 + sgn * gb, (W + PITCH.goal_box_width) / 2)
            cv2.circle(img, tuple(P((x0 + sgn * PITCH.penalty_spot_distance, W / 2))[0]), 2, c, -1)
            rect(x0, W / 2 - 3.66, x0 - sgn * 1.5, W / 2 + 3.66)
        return img


def _panel(canvas, x, y, w, h, title, texts):
    cv2.rectangle(canvas, (x, y), (x + w, y + h), PANEL, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), PANEL_EDGE, 1)
    cv2.rectangle(canvas, (x, y), (x + 4, y + h), GARNET, -1)
    texts.append((x + 14, y + 6, title, F_H, WHITE))


def _blit(canvas, img, x, y):
    h, w = img.shape[:2]
    canvas[y:y + h, x:x + w] = img


def _heat_alpha(grid, canvas_obj: PitchCanvas, alpha):
    full = np.zeros((canvas_obj.h, canvas_obj.w), np.float32)
    if grid.max() <= 0:
        return full
    g = cv2.GaussianBlur(grid, (0, 0), 2.5)
    g = g / (g.max() + 1e-6)
    g = cv2.resize(g, (int(PITCH.length * canvas_obj.s), int(PITCH.width * canvas_obj.s)))
    y0, x0 = int(canvas_obj.oy), int(canvas_obj.ox)
    hh, ww = min(g.shape[0], canvas_obj.h - y0), min(g.shape[1], canvas_obj.w - x0)
    full[y0:y0 + hh, x0:x0 + ww] = np.clip(g[:hh, :ww], 0, 1) ** 0.8 * alpha
    return full


def _two_team_heat(base, grids, colors, canvas_obj, alpha):
    a = [_heat_alpha(g, canvas_obj, alpha) for g in grids]
    tot = a[0] + a[1]
    scale = np.where(tot > alpha, alpha / np.maximum(tot, 1e-6), 1.0)
    a = [x * scale for x in a]
    out = base.astype(np.float32) * (1 - a[0] - a[1])[..., None]
    for x, c in zip(a, colors):
        out += x[..., None] * np.array(c, np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _heat_overlay(base, grid, color, canvas_obj: PitchCanvas, alpha=0.75):
    if grid.max() <= 0:
        return base
    g = cv2.GaussianBlur(grid, (0, 0), 2.5)
    g = g / (g.max() + 1e-6)
    g = cv2.resize(g, (int(PITCH.length * canvas_obj.s), int(PITCH.width * canvas_obj.s)))
    out = base.astype(np.float32)
    y0, x0 = int(canvas_obj.oy), int(canvas_obj.ox)
    region = out[y0:y0 + g.shape[0], x0:x0 + g.shape[1]]
    g = g[: region.shape[0], : region.shape[1]]
    a = (np.clip(g, 0, 1) ** 0.8 * alpha)[..., None]
    region[:] = region * (1 - a) + np.array(color, np.float32) * a
    return out.astype(np.uint8)


def _pitch_segments():
    L, W = PITCH.length, PITCH.width
    segs = [((0, 0), (L, 0)), ((0, W), (L, W)), ((0, 0), (0, W)), ((L, 0), (L, W)), ((L / 2, 0), (L / 2, W))]
    for x0, sg in ((0, 1), (L, -1)):
        pb, gb = PITCH.penalty_box_length, PITCH.goal_box_length
        y1, y2 = (W - PITCH.penalty_box_width) / 2, (W + PITCH.penalty_box_width) / 2
        g1, g2 = (W - PITCH.goal_box_width) / 2, (W + PITCH.goal_box_width) / 2
        segs += [((x0, y1), (x0 + sg * pb, y1)), ((x0, y2), (x0 + sg * pb, y2)), ((x0 + sg * pb, y1), (x0 + sg * pb, y2)),
                 ((x0, g1), (x0 + sg * gb, g1)), ((x0, g2), (x0 + sg * gb, g2)), ((x0 + sg * gb, g1), (x0 + sg * gb, g2))]
    th = np.linspace(0, 2 * np.pi, 72)
    circle = np.stack([L / 2 + PITCH.centre_circle_radius * np.cos(th), W / 2 + PITCH.centre_circle_radius * np.sin(th)], 1)
    return segs, circle


_SEGS, _CIRCLE = _pitch_segments()


def _draw_pitch_lines(img, H, color):
    h, w = img.shape[:2]
    for a, b in _SEGS:
        pts = np.linspace(a, b, 40)
        ip = to_image(H, pts.astype(np.float32))
        ok = (ip[:, 0] > -w) & (ip[:, 0] < 2 * w) & (ip[:, 1] > -h) & (ip[:, 1] < 2 * h)
        if ok.sum() > 1:
            cv2.polylines(img, [ip[ok].astype(int).reshape(-1, 1, 2)], False, color, 2, cv2.LINE_AA)
    ip = to_image(H, _CIRCLE.astype(np.float32))
    cv2.polylines(img, [ip.astype(int).reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)


def _control_overlay(board, mini, P, vis, ca, cb):
    """Tint the board by pitch control: team A colour where A wins the race, B where B wins."""
    if P is None:
        return board
    a = np.nan_to_num(P, nan=0.5)
    col = (a[..., None] * np.array(ca, np.float32) + (1 - a[..., None]) * np.array(cb, np.float32))
    strength = (np.abs(a - 0.5) * 2) ** 0.7 * 0.55 * vis
    W, Hh = int(PITCH.length * mini.s), int(PITCH.width * mini.s)
    col = cv2.resize(col, (W, Hh), interpolation=cv2.INTER_LINEAR)
    stg = cv2.resize(strength.astype(np.float32), (W, Hh), interpolation=cv2.INTER_LINEAR)[..., None]
    out = board.astype(np.float32)
    y0, x0 = int(mini.oy), int(mini.ox)
    reg = out[y0:y0 + Hh, x0:x0 + W]
    reg[:] = reg * (1 - stg) + col[: reg.shape[0], : reg.shape[1]] * stg
    visr = cv2.resize(vis.astype(np.float32), (W, Hh), interpolation=cv2.INTER_NEAREST)[..., None]
    reg[:] = reg * (0.55 + 0.45 * visr)   # dim the part of the pitch the camera can't see
    return out.astype(np.uint8)


def render(video_path: str, st: GameState, out_path: str, title_note: str = "", credit: str = "",
           start: int = 0, end: int | None = None, log=print, show_pitch_lines: bool = True, team_names: tuple | None = None,
           jersey: dict | None = None, roster: dict | None = None, commentary: list | None = None):
    CW, CH = 1920, 1080
    BX, BY, BW, BH = 24, 78, 1240, 698
    RX, RW = 1288, 608
    mini = PitchCanvas(RW, 404)
    small_w, small_h = 404, 234
    small = PitchCanvas(small_w - 8, small_h - 30, pad=6)
    end = st.n_frames if end is None else min(end, st.n_frames)

    tcol = {TEAM_A: st.team_colors.get(TEAM_A, (240, 240, 240)),
            TEAM_B: st.team_colors.get(TEAM_B, (60, 220, 120)),
            OTHER: OTHER_COL}
    # make sure kit colours read on the dark UI
    for k in (TEAM_A, TEAM_B):
        b, g, r = tcol[k]
        if max(b, g, r) < 90:
            tcol[k] = tuple(min(255, int(v * 2 + 40)) for v in tcol[k])
    hcol = {}
    for k in (TEAM_A, TEAM_B):
        b, g, r = tcol[k]
        hsv = cv2.cvtColor(np.uint8([[tcol[k]]]), cv2.COLOR_BGR2HSV)[0, 0]
        hcol[k] = (255, 190, 90) if hsv[1] < 50 else tcol[k]   # white kit -> sky blue heat
    tname = team_display_names(st, team_names)

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), st.fps, (CW, CH))
    sx, sy = BW / st.frame_shape[1], BH / st.frame_shape[0]

    trails = defaultdict(lambda: deque(maxlen=int(st.fps * 1.6)))
    ball_trail = deque(maxlen=int(st.fps * 1.0))
    heat = {TEAM_A: np.zeros((68, 105), np.float32), TEAM_B: np.zeros((68, 105), np.float32)}
    press_heat = {TEAM_A: np.zeros((68, 105), np.float32), TEAM_B: np.zeros((68, 105), np.float32)}
    press_events = {TEAM_A: 0, TEAM_B: 0}
    poss = {TEAM_A: 0, TEAM_B: 0}
    pos_sum, pos_cnt = defaultdict(lambda: np.zeros(2)), defaultdict(int)
    edges = defaultdict(int)
    pass_count = {TEAM_A: 0, TEAM_B: 0}
    passes_by_frame = defaultdict(list)
    for p in st.passes:
        passes_by_frame[p[0]].append(p)
    team_of = {}
    top_speed = defaultdict(float)
    was_pressed = False
    P_ctrl, vis_ctrl, ctrl_hist = None, None, []

    for f in range(start, end):
        ok, frame = cap.read()
        if not ok:
            break
        texts = []
        canvas = np.zeros((CH, CW, 3), np.uint8)
        canvas[:] = NAVY
        rows = st.tracks[f]
        H = st.H[f]
        owner = st.owner[f]
        pressers = set(st.pressure[f])

        # ---------------- update accumulators ----------------
        for p in rows:
            team_of[p["id"]] = p["team"]
            trails[p["id"]].append(p["xy"].copy())
            if p["team"] in heat:
                x, y = int(np.clip(p["xy"][0], 0, 104)), int(np.clip(p["xy"][1], 0, 67))
                heat[p["team"]][y, x] += 1
                pos_sum[p["id"]] += p["xy"]
                pos_cnt[p["id"]] += 1
            sp = st.speed.get(p["id"], np.full(st.n_frames, np.nan))[f]
            if not np.isnan(sp):
                top_speed[p["id"]] = max(top_speed[p["id"]], float(sp))
        if not np.isnan(st.ball_xy[f, 0]):
            ball_trail.append(st.ball_xy[f].copy())
        if st.owner_team[f] in poss:
            poss[st.owner_team[f]] += 1
        carrier = next((p for p in rows if p["id"] == owner), None)
        if carrier is not None and pressers:
            pteam = 1 - carrier["team"]
            x, y = int(np.clip(carrier["xy"][0], 0, 104)), int(np.clip(carrier["xy"][1], 0, 67))
            press_heat[pteam][y, x] += len(pressers)
            if not was_pressed:
                press_events[pteam] += 1
            was_pressed = True
        else:
            was_pressed = False
        for (_, tm, a, b) in passes_by_frame.get(f, []):
            edges[(min(a, b), max(a, b), tm)] += 1
            pass_count[tm] += 1

        # ---------------- broadcast view ----------------
        view = frame.copy()
        overlay = view.copy()
        ox = st.offside_x[f]
        if H is not None and not np.isnan(ox):
            try:
                pts = to_image(H, np.array([[ox, -1.0], [ox, PITCH.width + 1.0]], np.float32))
                p1, p2 = tuple(pts[0].astype(int)), tuple(pts[1].astype(int))
                cv2.line(overlay, p1, p2, GOLD, 6, cv2.LINE_AA)
            except Exception:
                pass
        if carrier is not None:
            cx = int((carrier["box"][0] + carrier["box"][2]) / 2)
            cy = int(carrier["box"][3])
            for p in rows:
                if p["id"] in pressers:
                    q = (int((p["box"][0] + p["box"][2]) / 2), int(p["box"][3]))
                    cv2.line(overlay, q, (cx, cy), GARNET, 4, cv2.LINE_AA)
        if H is not None and show_pitch_lines:
            _draw_pitch_lines(overlay, H, (255, 230, 120))
        view = cv2.addWeighted(overlay, 0.55, view, 0.45, 0)
        for p in rows:
            x1, y1, x2, y2 = [int(v) for v in p["box"]]
            col = tcol[p["team"]]
            cx = (x1 + x2) // 2
            ew = max(10, int((x2 - x1) * 0.9))
            cv2.ellipse(view, (cx, y2), (ew, int(ew * 0.35)), 0, -45, 235, col, 3, cv2.LINE_AA)
            if p["team"] != OTHER:
                num = (jersey or {}).get(p["id"])
                label = (roster or {}).get((p["team"], num), f"#{num}") if num else f"{p['id']}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(view, (cx - tw // 2 - 4, y2 + 8), (cx + tw // 2 + 4, y2 + 8 + th + 6), col, -1)
                txt_col = (20, 20, 20) if sum(col) > 380 else (250, 250, 250)
                cv2.putText(view, label, (cx - tw // 2, y2 + 8 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, txt_col, 1, cv2.LINE_AA)
            if p["id"] == owner:
                tri = np.array([[cx, y1 - 8], [cx - 9, y1 - 24], [cx + 9, y1 - 24]], np.int32)
                cv2.fillPoly(view, [tri], GOLD)
                cv2.polylines(view, [tri], True, (0, 0, 0), 1, cv2.LINE_AA)
        if not np.isnan(st.ball_img[f, 0]):
            bx, by = st.ball_img[f].astype(int)
            tri = np.array([[bx, by - 10], [bx - 8, by - 24], [bx + 8, by - 24]], np.int32)
            cv2.fillPoly(view, [tri], WHITE)
            cv2.polylines(view, [tri], True, (0, 0, 0), 1, cv2.LINE_AA)
        view = cv2.resize(view, (BW, BH), interpolation=cv2.INTER_AREA)
        _blit(canvas, view, BX, BY)
        if commentary:
            t_now = f / st.fps
            cur = [c for c in commentary if c[0] <= t_now + 0.05]
            if cur:
                line_txt = cur[-1][1]
                bar_y = BY + BH - 62
                ov = canvas[bar_y:bar_y + 48, BX + 12:BX + BW - 12].astype(np.float32)
                ov[:] = ov * 0.25 + np.array(NAVY, np.float32) * 0.75
                canvas[bar_y:bar_y + 48, BX + 12:BX + BW - 12] = ov.astype(np.uint8)
                cv2.rectangle(canvas, (BX + 12, bar_y), (BX + 18, bar_y + 48), GOLD, -1)
                texts.append((BX + 30, bar_y + 4, "AI ANALYST", F_S, GOLD))
                texts.append((BX + 30, bar_y + 18, line_txt[:120], F_COMM, WHITE))
        cv2.rectangle(canvas, (BX - 1, BY - 1), (BX + BW, BY + BH), PANEL_EDGE, 1)
        cv2.rectangle(canvas, (BX + 12, BY + 12), (BX + 220, BY + 42), NAVY, -1)
        texts.append((BX + 22, BY + 17, "BROADCAST  ·  tracked", F_H, WHITE))

        # ---------------- live tactical board ----------------
        board = mini.base.copy()
        if f % 2 == 0 or P_ctrl is None:
            A = [p for p in rows if p["team"] == TEAM_A]
            B = [p for p in rows if p["team"] == TEAM_B]
            if H is not None and len(A) >= 3 and len(B) >= 3:
                P_ctrl = pc.control([p["xy"] for p in A], [p.get("v", np.zeros(2)) for p in A],
                                    [p["xy"] for p in B], [p.get("v", np.zeros(2)) for p in B])
                vis_ctrl = pc.visible_mask(H, st.frame_shape).astype(np.float32)
                if vis_ctrl.sum() > 0:
                    share = float((P_ctrl * vis_ctrl).sum() / vis_ctrl.sum())
                    ctrl_hist.append(share)
        board = _control_overlay(board, mini, P_ctrl, vis_ctrl, hcol[TEAM_A], hcol[TEAM_B])
        if not np.isnan(ox):
            for yy in np.arange(0, PITCH.width, 2.0):
                a = mini.px((ox, yy))[0]
                b = mini.px((ox, min(yy + 1.1, PITCH.width)))[0]
                cv2.line(board, tuple(a), tuple(b), GOLD, 2, cv2.LINE_AA)
        if carrier is not None:
            c = mini.px(carrier["xy"])[0]
            if pressers:
                cv2.circle(board, tuple(c), int(5 * mini.s), GARNET, 1, cv2.LINE_AA)
            for p in rows:
                if p["id"] in pressers:
                    cv2.line(board, tuple(mini.px(p["xy"])[0]), tuple(c), GARNET, 2, cv2.LINE_AA)
        for tid, tr in trails.items():
            if len(tr) < 2 or tid not in {p["id"] for p in rows}:
                continue
            pts = mini.px(np.array(tr))
            col = tcol[team_of.get(tid, OTHER)]
            for i in range(1, len(pts)):
                a = i / len(pts)
                cc = tuple(int(c * a + 40 * (1 - a)) for c in col)
                cv2.line(board, tuple(pts[i - 1]), tuple(pts[i]), cc, 1, cv2.LINE_AA)
        if len(ball_trail) > 1:
            pts = mini.px(np.array(ball_trail))
            cv2.polylines(board, [pts.reshape(-1, 1, 2)], False, (230, 230, 230), 1, cv2.LINE_AA)
        for p in rows:
            c = tuple(mini.px(p["xy"])[0])
            col = tcol[p["team"]]
            r = 7 if p["team"] != OTHER else 5
            cv2.circle(board, c, r + 1, (15, 15, 15), -1, cv2.LINE_AA)
            cv2.circle(board, c, r, col, -1, cv2.LINE_AA)
            if p["id"] == owner:
                cv2.circle(board, c, r + 5, GOLD, 2, cv2.LINE_AA)
        if not np.isnan(st.ball_xy[f, 0]):
            c = tuple(mini.px(st.ball_xy[f])[0])
            cv2.circle(board, c, 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(board, c, 4, WHITE, -1, cv2.LINE_AA)
        _panel(canvas, RX, BY, RW, 404 + 34, "LIVE TACTICAL BOARD  ·  pitch control, metres", texts)
        _blit(canvas, board, RX, BY + 34)
        if not np.isnan(ox):
            a = mini.px((ox, 0))[0]
            texts.append((RX + int(a[0]) + 4, BY + 36, "offside line", F_S, GOLD))

        # ---------------- stats card ----------------
        sy0 = BY + 404 + 46
        _panel(canvas, RX, sy0, RW, BY + BH + 14 + small_h - sy0, "MATCH STATS  ·  this clip", texts)
        ctrl_now = float(np.mean(ctrl_hist[-12:])) if ctrl_hist else 0.5
        team_km = {TEAM_A: 0.0, TEAM_B: 0.0}
        for k, tm in team_of.items():
            if tm in team_km and k in st.distance:
                team_km[tm] += float(st.distance[k][f]) / 1000.0
        tot = max(1, poss[TEAM_A] + poss[TEAM_B])
        pa = poss[TEAM_A] / tot
        bar_y = sy0 + 62
        texts.append((RX + 16, sy0 + 34, f"{tname[TEAM_A]}", F_B, WHITE))
        texts.append((RX + RW - 16 - 8 * len(tname[TEAM_B]) - 30, sy0 + 34, f"{tname[TEAM_B]}", F_B, WHITE))
        bw = RW - 32
        cv2.rectangle(canvas, (RX + 16, bar_y), (RX + 16 + int(bw * pa), bar_y + 16), tcol[TEAM_A], -1)
        cv2.rectangle(canvas, (RX + 16 + int(bw * pa), bar_y), (RX + 16 + bw, bar_y + 16), tcol[TEAM_B], -1)
        rows_txt = [
            ("Possession", f"{round(100 * pa)}%", f"{100 - round(100 * pa)}%"),
            ("Passes", str(pass_count[TEAM_A]), str(pass_count[TEAM_B])),
            ("Pressing actions", str(press_events[TEAM_A]), str(press_events[TEAM_B])),
            ("Distance (km)", f"{team_km[TEAM_A]:.2f}", f"{team_km[TEAM_B]:.2f}"),
            ("Space controlled", f"{round(100 * ctrl_now)}%", f"{100 - round(100 * ctrl_now)}%"),
        ]
        yy = bar_y + 26
        for name, va, vb in rows_txt:
            texts.append((RX + 16, yy, va, F_BIG, WHITE))
            texts.append((RX + RW // 2 - 60, yy + 6, name, F_B, MUTED))
            texts.append((RX + RW - 96, yy, vb, F_BIG, WHITE))
            yy += 38
        texts.append((RX + 16, yy + 4, "Top speed (km/h)", F_H, GOLD))
        leaders = sorted(((v, k) for k, v in top_speed.items() if team_of.get(k, OTHER) != OTHER), reverse=True)[:3]
        yy += 30
        for v, k in leaders:
            cv2.circle(canvas, (RX + 24, yy + 10), 6, tcol[team_of[k]], -1, cv2.LINE_AA)
            dist = st.distance[k][f]
            texts.append((RX + 38, yy, f"#{k}", F_B, WHITE))
            texts.append((RX + 110, yy, f"{v:4.1f} km/h", F_B, WHITE))
            texts.append((RX + 250, yy, f"{dist:5.0f} m covered", F_B, MUTED))
            yy += 24
        yy = BY + BH + 14 + small_h - 96
        cv2.line(canvas, (RX + 16, yy - 8), (RX + RW - 16, yy - 8), PANEL_EDGE, 1)
        legend = [(hcol[TEAM_A], "board tint: team that reaches each zone first"),
                  (GOLD, "gold ring / marker: ball carrier"),
                  (GARNET, "red links: opponents pressing within 5 m"),
                  (GOLD, "dashed gold line: offside line (second-last defender)")]
        for col, txt in legend:
            cv2.circle(canvas, (RX + 24, yy + 9), 5, col, -1, cv2.LINE_AA)
            texts.append((RX + 38, yy, txt, F_B, MUTED))
            yy += 22

        # ---------------- bottom panels ----------------
        py0 = BY + BH + 14
        titles = ["HEATMAP", "PRESSING MAP", "PASS NETWORK  ·  avg positions + passes"]
        for i, t in enumerate(titles):
            px0 = BX + i * (small_w + 14)
            _panel(canvas, px0, py0, small_w, small_h, t, texts)
        for i in range(2):
            px0 = BX + i * (small_w + 14)
            for j, k in enumerate((TEAM_A, TEAM_B)):
                cx = px0 + small_w - 120 + j * 60
                cv2.circle(canvas, (cx, py0 + 16), 5, hcol[k], -1, cv2.LINE_AA)
                texts.append((cx + 9, py0 + 8, tname[k][:7], F_S, MUTED))
        # heatmap
        hm = small.base.copy()
        hm = (hm * 0.6).astype(np.uint8)
        hm = _two_team_heat(hm, [heat[TEAM_A], heat[TEAM_B]], [hcol[TEAM_A], hcol[TEAM_B]], small, 0.85)
        _blit(canvas, hm, BX + 4, py0 + 28)
        # pressing map
        pm = (small.base.copy() * 0.6).astype(np.uint8)
        pm = _two_team_heat(pm, [press_heat[TEAM_A], press_heat[TEAM_B]], [hcol[TEAM_A], hcol[TEAM_B]], small, 0.9)
        _blit(canvas, pm, BX + small_w + 14 + 4, py0 + 28)
        # pass network
        pn = (small.base.copy() * 0.6).astype(np.uint8)
        for (a, b, tm), cnt in edges.items():
            if pos_cnt[a] == 0 or pos_cnt[b] == 0:
                continue
            pa_ = small.px(pos_sum[a] / pos_cnt[a])[0]
            pb_ = small.px(pos_sum[b] / pos_cnt[b])[0]
            cv2.line(pn, tuple(pa_), tuple(pb_), tcol[tm], 1 + 2 * cnt, cv2.LINE_AA)
        involved = {a for (a, b, t) in edges} | {b for (a, b, t) in edges}
        for k in involved:
            if pos_cnt[k] == 0:
                continue
            c = tuple(small.px(pos_sum[k] / pos_cnt[k])[0])
            cv2.circle(pn, c, 7, (15, 15, 15), -1, cv2.LINE_AA)
            cv2.circle(pn, c, 6, tcol[team_of.get(k, OTHER)], -1, cv2.LINE_AA)
        _blit(canvas, pn, BX + 2 * (small_w + 14) + 4, py0 + 28)

        # ---------------- header / footer ----------------
        texts.append((BX, 16, "PITCHSIGHT", F_TITLE, WHITE))
        texts.append((BX + 236, 22, "one broadcast camera  →  a full tactical board", F_SUB, MUTED))
        texts.append((BX + 236, 44, "YOLO26 detection · ByteTrack · camera tracking + line-snapped homography · pressing · passes · offside", F_S, MUTED))
        t = f / st.fps
        texts.append((RX + RW - 120, 22, f"{int(t // 60):02d}:{t % 60:04.1f}", F_BIG, GOLD))
        if title_note:
            texts.append((RX, 26, title_note, F_B, WHITE))
        if credit:
            texts.append((BX, CH - 22, credit, F_S, MUTED))
        cv2.rectangle(canvas, (0, 0), (CW, 4), GARNET, -1)
        cv2.rectangle(canvas, (0, 4), (CW, 8), GOLD, -1)

        im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(im)
        for (x, y, s, font, col) in texts:
            d.text((x, y), s, font=font, fill=(col[2], col[1], col[0]))
        out = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
        vw.write(out)
        if (f - start) % 100 == 0:
            log(f"  render {f}/{end}")
    vw.release()
    cap.release()
