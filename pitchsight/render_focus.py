"""Player-focus video: a close-up that follows one player beside the board, with everyone else faded."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .analysis import OTHER, TEAM_A, TEAM_B
from .focus import RUN_KMH, ball_usable, collect, describe
from .pitch import PITCH
from .render import (F_B, F_BIG, F_H, F_S, F_SUB, F_TITLE, GARNET, GOLD, MUTED, NAVY, PANEL, PANEL_EDGE, WHITE,
                     PitchCanvas, team_display_names)


def _wrap(d, text, font, width):
    lines, cur = [], ""
    for w in text.split():
        if d.textlength(f"{cur} {w}".strip(), font=font) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + [cur]


def render_focus(video: str, st, report: dict, out: str, start_s: float | None = None, end_s: float | None = None,
                 team_names: dict | None = None, credit: str = "", log=print) -> None:
    """Writes an mp4v file (re-encode with ffmpeg to share it). report comes from focus.player_report."""
    CW, CH, fps, n = 1920, 1080, st.fps, st.n_frames
    tracks = collect(st)
    me = tracks[report["id"]]
    a = round((start_s if start_s is not None else report["from_t"]) * fps)
    b = min(n, round((end_s if end_s is not None else report["to_t"]) * fps) + 1)
    names = team_names or team_display_names(st)
    colour = {t: st.team_colors.get(t, (200, 200, 200)) for t in (TEAM_A, TEAM_B)}
    colour = {t: tuple(min(255, int(v * 1.6 + 40)) for v in c) if max(c) < 130 else c for t, c in colour.items()}
    colour[OTHER] = (90, 90, 90)

    # camera path: follow the player smoothly, about 11 player heights of view
    box = me["box"]
    seen = np.flatnonzero(~np.isnan(box[:, 0]))
    fr = np.arange(n)
    cx = np.interp(fr, seen, (box[seen, 0] + box[seen, 2]) / 2)
    cy = np.interp(fr, seen, (box[seen, 1] + box[seen, 3]) / 2)
    bh = np.interp(fr, seen, box[seen, 3] - box[seen, 1])
    k = max(3, int(fps * 0.8) | 1)
    ker = np.hanning(k + 2)[1:-1] / np.hanning(k + 2)[1:-1].sum()
    cx, cy = (np.convolve(np.pad(v, k // 2, mode="edge"), ker, "valid") for v in (cx, cy))
    k2 = max(3, int(fps * 2) | 1)
    bh = np.convolve(np.pad(bh, k2 // 2, mode="edge"), np.ones(k2) / k2, "valid")

    VX, VY, VW, VH = 24, 96, 1100, 780
    BX, BW = 1148, 748
    board = PitchCanvas(BW, 494)
    H0, W0 = st.frame_shape[:2]
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (CW, CH))
    kmh, xy = me["kmh"], me["xy"]
    show_ball, lut = ball_usable(st), None
    runs = report["runs"]
    for f in range(a, b):
        ok, frame = cap.read()
        if not ok:
            break
        t = f / fps
        run = next((r for r in runs if r["t"] - 0.05 <= t <= r["end_t"] + 0.05), None)
        shown = run or next((r for r in reversed(runs) if r["end_t"] < t <= r["end_t"] + 3), None)
        im = np.full((CH, CW, 3), NAVY, np.uint8)
        # ---- close-up
        h = float(np.clip(bh[f] * 9, 200, H0))
        w = min(W0, h * VW / VH)
        h = w * VH / VW
        x0, y0 = np.clip(cx[f] - w / 2, 0, W0 - w), np.clip(cy[f] - h / 2, 0, H0 - h)
        z = VW / w
        M = np.float32([[z, 0, -x0 * z], [0, z, -y0 * z]])
        view = cv2.warpAffine(frame, M, (VW, VH), flags=cv2.INTER_CUBIC if z > 1 else cv2.INTER_AREA)
        if lut is None:                                # lift footage from a dull day so the player can be seen
            mid = float(np.median(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)))
            g = float(np.clip(np.log(95 / 255) / np.log(max(mid, 1) / 255), 0.5, 1.0))
            lut = (np.linspace(0, 1, 256) ** g * 255).astype(np.uint8)
        view = cv2.LUT(view, lut)
        p = me["box"][f]
        if not np.isnan(p[0]):
            fx, fy = ((p[0] + p[2]) / 2 - x0) * z, (p[3] - y0) * z
            r = max(18, (p[2] - p[0]) * z * 0.8)
            dim = view.astype(np.float32) * 0.62
            mask = np.zeros((VH, VW), np.float32)
            cv2.ellipse(mask, (int(fx), int(((p[1] + p[3]) / 2 - y0) * z)), (int(r * 2.6), int((p[3] - p[1]) * z * 1.05)), 0, 0, 360, 1, -1)
            mask = cv2.GaussianBlur(mask, (0, 0), 24)[..., None]
            view = (dim * (1 - mask) + view * mask).astype(np.uint8)
            cv2.ellipse(view, (int(fx), int(fy)), (int(r), int(r * 0.36)), 0, 0, 360, GOLD, 3, cv2.LINE_AA)
        im[VY:VY + VH, VX:VX + VW] = view
        # ---- board
        bd = (board.base * 0.8).astype(np.uint8)
        for r in runs:
            q = xy[round(r["t"] * fps): min(f, round(r["end_t"] * fps)) + 1]
            q = q[~np.isnan(q[:, 0])]
            if len(q) > 1:
                cv2.polylines(bd, [board.px(q).reshape(-1, 1, 2)], False, GOLD, 5, cv2.LINE_AA)
        q = xy[max(0, f - int(4 * fps)): f + 1]
        q = q[~np.isnan(q[:, 0])]
        if len(q) > 1:
            cv2.polylines(bd, [board.px(q).reshape(-1, 1, 2)], False, WHITE, 2, cv2.LINE_AA)
        faded = bd.copy()
        for d in tracks.values():
            if d is not me and not np.isnan(d["xy"][f, 0]):
                cv2.circle(faded, tuple(int(v) for v in board.px(d["xy"][f])[0]), 7, colour[d["team"]], -1, cv2.LINE_AA)
        bd = cv2.addWeighted(faded, 0.5, bd, 0.5, 0)
        if show_ball and not np.isnan(st.ball_xy[f, 0]):
            cv2.circle(bd, tuple(int(v) for v in board.px(st.ball_xy[f])[0]), 4, WHITE, -1, cv2.LINE_AA)
        if not np.isnan(xy[f, 0]):
            c = tuple(int(v) for v in board.px(xy[f])[0])
            cv2.circle(bd, c, 11, GOLD, -1, cv2.LINE_AA)
            cv2.circle(bd, c, 8, colour[me["team"]], -1, cv2.LINE_AA)
        im[VY:VY + 494, BX:BX + BW] = bd
        # ---- speed trace
        SX, SY, SW, SH = BX, VY + 494 + 14, BW, 272
        cv2.rectangle(im, (SX, SY), (SX + SW, SY + SH), PANEL, -1)
        gx = lambda ff: SX + 50 + (SW - 66) * (ff - a) / max(1, b - 1 - a)  # noqa: E731
        gy = lambda v: SY + SH - 30 - (SH - 84) * v / 32  # noqa: E731
        for r in runs:
            u, v = round(r["t"] * fps), round(r["end_t"] * fps)
            if v >= a and u < b:
                cv2.rectangle(im, (int(gx(max(a, u))), int(gy(32))), (int(gx(min(b - 1, v))), int(gy(0))), PANEL_EDGE, -1)
        for v in (0, 10, 20, 30):
            cv2.line(im, (SX + 50, int(gy(v))), (SX + SW - 16, int(gy(v))), PANEL_EDGE, 1)
        cv2.line(im, (SX + 50, int(gy(RUN_KMH))), (SX + SW - 16, int(gy(RUN_KMH))), GARNET, 1, cv2.LINE_AA)
        pts = [(int(gx(i)), int(gy(kmh[i]))) for i in range(a, f + 1) if not np.isnan(kmh[i])]
        for u, v in zip(pts, pts[1:]):
            if v[0] - u[0] < 40:
                cv2.line(im, u, v, GOLD, 3, cv2.LINE_AA)
        # ---- words
        pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        rgb = lambda c: (c[2], c[1], c[0])  # noqa: E731
        d.text((24, 22), "PitchSight  player focus", font=F_TITLE, fill=rgb(WHITE))
        d.text((24, 66), f"{names[me['team']]} player, track {report['id']}  ·  {t:4.1f} s", font=F_SUB, fill=rgb(MUTED))
        now = kmh[f]
        d.text((SX + 14, SY + 10), "SPEED, km/h", font=F_H, fill=rgb(WHITE))
        d.text((SX + SW - 150, SY + 4), "-" if np.isnan(now) else f"{now:.0f} km/h", font=F_BIG, fill=rgb(GOLD))
        for v in (0, 10, 20, 30):
            d.text((SX + 18, int(gy(v)) - 9), str(v), font=F_B, fill=rgb(MUTED))
        d.text((SX + 56, int(gy(RUN_KMH)) - 16), "run", font=F_S, fill=rgb(MUTED))
        y = VY + VH + 16
        if shown:
            for ln in _wrap(d, ("Run at " if run else "Last run at ") + describe(shown), F_SUB, CW - 60)[:4]:
                d.text((24, y), ln, font=F_SUB, fill=rgb(WHITE))
                y += 27
        else:
            d.text((24, y), f"No run right now. A run is {RUN_KMH:.0f} km/h or more for at least a second.", font=F_SUB, fill=rgb(MUTED))
        if credit:
            d.text((24, CH - 26), credit, font=F_S, fill=rgb(MUTED))
        vw.write(cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR))
    cap.release()
    vw.release()
    log(f"player focus: {b - a} frames")


def focus_clip(video: str, st, report: dict, out: str, team_names: dict | None = None, credit: str = "") -> str:
    """The player's longest run with a second either side (or six seconds of them if they made none), as H.264."""
    import os
    import subprocess

    if report["runs"]:
        r = max(report["runs"], key=lambda q: q["metres"])
        a, b = max(0.0, r["t"] - 1), r["end_t"] + 1
    else:
        a, b = report["from_t"], min(report["to_t"], report["from_t"] + 6)
    raw = out + ".raw.mp4"
    render_focus(video, st, report, raw, a, b, team_names, credit, log=lambda *_: None)
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", raw, "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", out])
    os.remove(raw)
    return out


def label(report: dict) -> str:
    """How a player is listed in the app and the notebook."""
    k = len(report["runs"])
    return f"{report['team']} {report['id']}: {k} run{'s' if k != 1 else ''}, {report['metres']} m"
