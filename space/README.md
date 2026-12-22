---
title: PitchSight
emoji: ⚽
colorFrom: blue
colorTo: red
sdk: gradio
python_version: "3.12"
app_file: app.py
pinned: false
license: agpl-3.0
short_description: One broadcast football camera to a full tactical board
---

# PitchSight demo Space

Upload a wide main-camera football clip and get back a tactical board with
pitch control, pressing, passes, the offside line and AI analyst captions.

To deploy: create a Gradio Space on ZeroGPU hardware, then copy into it
`app.py`, the `pitchsight/` and `scripts/` folders, `weights/`, this README
(as the Space's README.md), `space/requirements.txt` (as requirements.txt) and
`space/packages.txt` (as packages.txt). For Claude-written captions add an
`ANTHROPIC_API_KEY` secret in the Space settings; without it the captions
come from the built-in templates.
