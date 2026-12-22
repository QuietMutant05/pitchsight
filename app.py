"""PitchSight demo: upload a broadcast football clip, get the tactical board back.

Runs as a Gradio app locally (`python app.py`) or as a Hugging Face Space on
ZeroGPU. Only the detector runs on the GPU; tracking, calibration, tactics and
rendering run on the CPU.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time

import gradio as gr
import numpy as np
import spaces
import torch
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from cache_detections import detect_video  # noqa: E402
from pitchsight.analysis import build_state  # noqa: E402
from pitchsight.ask import ask, build_index, cut_moment, still_at  # noqa: E402
from pitchsight.commentary import commentary  # noqa: E402
from pitchsight.render import render, team_display_names  # noqa: E402

MAX_SECONDS = 12
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DETECTOR = YOLO("yolo26m.pt").to(DEVICE)  # module scope, as ZeroGPU expects
PITCH_MODEL_PATH = os.path.join(ROOT, "weights", "pitch-keypoints-yolo26n.pt")


def _prepare(src: str, workdir: str) -> str:
    """Trim to MAX_SECONDS and normalise to 1080p / 25 fps, the scale the pipeline is tuned for."""
    out = os.path.join(workdir, "input.mp4")
    subprocess.check_call([
        "ffmpeg", "-v", "error", "-y", "-i", src, "-t", str(MAX_SECONDS),
        "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=25",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", out,
    ])
    return out


def _gpu_seconds(video, *args):
    return 75  # 12 s at 25 fps on half an RTX Pro 6000 is well under a minute


@spaces.GPU(duration=_gpu_seconds)
def _detect(path: str) -> np.ndarray:
    return detect_video(DETECTOR, path)


def analyse(video, team_names_text, progress=gr.Progress()):
    if video is None:
        raise gr.Error("Upload a clip first.")
    workdir = tempfile.mkdtemp(prefix="pitchsight_")
    t0 = time.time()
    progress(0.05, desc="Preparing the clip")
    clip = _prepare(video, workdir)
    progress(0.15, desc="Detecting players and the ball")
    dets = _detect(clip)
    progress(0.45, desc="Calibrating the pitch and tracking")
    pitch_model = YOLO(PITCH_MODEL_PATH) if os.path.exists(PITCH_MODEL_PATH) else None
    st = build_state(clip, dets, pitch_model, log=lambda *_: None)
    if all(h is None for h in st.H):
        raise gr.Error("Couldn't find the pitch lines. Try a wide main-camera shot of the pitch.")
    names = dict(kv.split("=", 1) for kv in (team_names_text or "").split(",") if "=" in kv) or None
    tnames = team_display_names(st, names)
    progress(0.6, desc="Writing the commentary")
    lines, phases, source = commentary(st, tnames, log=lambda *_: None)
    progress(0.7, desc="Rendering the tactical board")
    raw = os.path.join(workdir, "board_raw.mp4")
    out = os.path.join(workdir, "pitchsight.mp4")
    render(clip, st, raw, team_names=names, commentary=lines, log=lambda *_: None,
           credit="Rendered with PitchSight")
    subprocess.check_call(["ffmpeg", "-v", "error", "-y", "-i", raw, "-c:v", "libx264", "-crf", "23",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out])
    owned = st.owner_team[st.owner_team >= 0]
    summary = {
        "seconds": round(st.n_frames / st.fps, 1),
        "possession_%": {tnames[k]: round(100 * float((owned == k).mean())) if len(owned) else None for k in (0, 1)},
        "passes": {tnames[k]: sum(1 for p in st.passes if p[1] == k) for k in (0, 1)},
        "frames_with_pressing": sum(1 for p in st.pressure if p),
        "calibration": st.calib_log[:1],
        "commentary_source": source,
        "processing_seconds": round(time.time() - t0),
    }
    caption = "\n".join(f"{t:4.1f}s  {line}" for t, line in lines)
    index = build_index(st, tnames)
    return out, caption, json.dumps(summary, indent=2, default=str), index, out


EXAMPLES = [
    "When did the press break?",
    "Did any press win the ball back?",
    "Who was the fastest player?",
    "How high was the defensive line?",
    "Who controlled the space?",
    "When did the ball change hands?",
]


def ask_match(question, index, board):
    if not index:
        raise gr.Error("Analyse a clip first, then ask about it.")
    r = ask(question, index, log=lambda *_: None)
    lines = [r["answer"]]
    if r["moments"]:
        lines.append("")
        lines += [f"- **{m['t']:.1f} s**: {m['label']}" for m in r["moments"]]
    lines.append(f"\n<sub>Answered by {'Claude from the tracking data' if r['source'] == 'claude' else 'the built-in rules (no Claude key set)'}.</sub>")
    clip = still = None
    if r["moments"] and board:
        t = r["moments"][0]["t"]
        d = os.path.dirname(board)
        clip = cut_moment(board, t, os.path.join(d, f"moment_{t:.1f}.mp4"))
        still = still_at(board, t, os.path.join(d, f"moment_{t:.1f}.jpg"))
    return "\n".join(lines), clip, still


with gr.Blocks(title="PitchSight") as demo:
    gr.Markdown(
        "# PitchSight\n"
        "**One broadcast football camera to a full tactical board.** Upload a wide main-camera clip "
        f"(the first {MAX_SECONDS} s are used). PitchSight finds the pitch on its own, tracks every player, "
        "splits the teams by kit colour and draws pitch control, pressing, passes and the offside line, "
        "with an AI analyst's caption for each phase of play."
    )
    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.Video(label="Broadcast clip", sources=["upload"])
            names_in = gr.Textbox(label="Team names (optional)", placeholder="Red=FC Barcelona,White=Opponent")
            run = gr.Button("Analyse", variant="primary")
            gr.Markdown("Works best on the wide main-camera angle. Close-ups and replays are not supported yet.")
        with gr.Column(scale=2):
            video_out = gr.Video(label="Tactical board")
            captions = gr.Textbox(label="AI analyst", lines=6)
            stats = gr.Code(label="Summary", language="json")
    index_state, board_state = gr.State(None), gr.State(None)
    gr.Markdown("## Ask the match\nAsk a question in plain English. The answer comes from the tracking data, "
                "with the moment it refers to cut from the board.")
    with gr.Row():
        with gr.Column(scale=1):
            question = gr.Textbox(label="Your question", placeholder="When did the press break?")
            ask_btn = gr.Button("Ask", variant="primary")
            gr.Examples(EXAMPLES, inputs=question)
            answer = gr.Markdown()
        with gr.Column(scale=1):
            moment_clip = gr.Video(label="The moment")
            moment_still = gr.Image(label="Still", type="filepath")
    run.click(analyse, [video_in, names_in], [video_out, captions, stats, index_state, board_state])
    ask_btn.click(ask_match, [question, index_state, board_state], [answer, moment_clip, moment_still])
    question.submit(ask_match, [question, index_state, board_state], [answer, moment_clip, moment_still])

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
