# PitchSight

**One broadcast football camera → a full tactical board.**

PitchSight takes an ordinary TV-style football (soccer) clip and reconstructs the game state on a top-down pitch. Every player is detected, tracked and assigned to a team, the camera view is mapped to real pitch metres **with no manual calibration**, and the system draws live tactics on top: **pitch control**, a **pressing map**, a **pass network** and the **offside line**, plus speed, distance, heatmaps and an **AI analyst caption** for each phase of play. A Gradio app (`app.py`) lets anyone upload a clip and get the board back.

![PitchSight demo](assets/demo.gif)

> Full-quality demo: [`assets/demo.mp4`](assets/demo.mp4)

## What it does

| Layer | How | Output |
| --- | --- | --- |
| Detection | YOLO26 (Ultralytics) at 1280 px, person + ball | boxes every frame |
| Tracking | ByteTrack, 2 s lost-track buffer | stable player IDs |
| Teams | K-means on shirt colour (grass pixels masked), voted per track | team A / team B / referees & keepers |
| Pitch mapping | ORB camera-motion tracking + snapping the pitch template onto painted lines (robust least squares), with an optional YOLO26-pose landmark model as a gated extra input | image px → pitch metres (105 × 68 m) |
| Physical stats | smoothed pitch tracks | speed (km/h), distance covered (m), heatmaps |
| Possession & passes | nearest player to the ball, debounced; possession changes between team-mates | possession %, pass network |
| Pressing | opponents within 5 m of the ball carrier | pressing actions, pressing heatmap |
| Offside line | second-last defender of the team without the ball | live line on the broadcast and the board |
| Pitch control | time-to-intercept race to every 1.5 m cell (reaction time + run at top speed, current velocity), scored only on the part of the pitch the camera sees | which team owns each zone, space controlled % |
| AI analyst | phases of play cut from possession; measured facts per phase sent to Claude (`claude-opus-5-6`), which writes one caption each; template captions when no API key is set | a caption bar on the broadcast, `*_commentary.json` |
| Jersey numbers | EasyOCR on the shirt region of tall-enough boxes, voted per track; optional roster CSV for names | `#8` or a name instead of a track ID |

The broadcast view also gets the pitch lines re-projected onto it (thin cyan lines), which is the quickest way to see that the camera-to-pitch mapping is right.

## How the pitch mapping works (no clicks)

Broadcast cameras pan and zoom all the time, and that is the hard part: a player box is only useful once you know where on the pitch it stands. PitchSight keeps a camera-to-pitch homography for every frame:

1. **Find the pitch automatically** (`autocalib.py`). The main broadcast camera sits high in the stand on the near side and only pans, tilts and zooms. PitchSight searches ~4,900 camera positions and aim points × 16 zoom levels, projects the pitch template for each and scores how well it lands on the white lines (chamfer distance). The best 20 are refined and the winner is checked both ways: template-to-lines and lines-to-template, so a hypothesis can't win by squeezing the pitch into a corner. If camera tracking is lost for a few frames (as after a cut), it calibrates again.
2. **Follow the camera.** ORB features on the grass and stands (players and TV overlays masked) give the frame-to-frame camera motion, which carries the homography forward.
3. **Snap to the lines.** Every frame, white line pixels are extracted (bright, unsaturated, thin, next to grass, players masked) and a small correction homography is solved by robust least squares so the projected template sits on the painted lines. This removes drift.

Measured against hand-calibrated first and last frames on the sample clip: **0.48 m** error at the start and **0.50 m** after 30 s, with no human input (see [`RESULTS.md`](RESULTS.md)). Following the camera without step 3 drifts to 4.9 m. A hand calibration (`--calib configs/*.json`) is still supported.

A fine-tuned YOLO26n-pose model for the 32 pitch landmarks (`weights/`) adds extra proposals, including a left/right-mirrored one. It was trained on a CPU and is not yet reliable, so its fixes are gated: used only when they agree with the tracked view to within 3 m.

## Quick start

```bash
pip install -r requirements.txt

# run on any wide main-camera clip: pitch calibration is automatic
python scripts/run.py my_clip.mp4 out.mp4 --team-names "Red=FC Barcelona,White=Opponent"

# optional extras
#   --roster roster.csv        team,number,name  -> names instead of shirt numbers
#   --pitch-model weights/pitch-keypoints-yolo26n.pt
#   --no-llm                   template captions instead of Claude
```

For Claude-written captions: `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`. Without credentials the captions come from templates. The captions model, Claude Opus 5.6, needs 30-day data retention on the API account.

Detections and the game state are cached in `cache/`, so re-rendering after a style change takes seconds.

### Try-it-yourself demo

```bash
python app.py        # Gradio app on http://127.0.0.1:7860
```

`space/` holds the Hugging Face Space files (ZeroGPU: only the detector runs on the GPU). See `space/README.md` to deploy.

## Repo layout

```
pitchsight/
  pitch.py      # 32-landmark pitch model, homography, reprojection error
  camera.py     # ORB camera-motion estimation
  lines.py      # snap the pitch template onto painted lines (drift correction)
  autocalib.py  # automatic pitch calibration by camera-model search
  pitch_control.py  # time-to-intercept pitch control
  commentary.py # phases of play + AI analyst captions (Claude, template fallback)
  jersey.py     # shirt-number OCR voted per track, roster names
  analysis.py   # tracking, teams, positions, speed, possession, passes, pressing, offside
  render.py     # broadcast + tactical board video
app.py          # Gradio demo
space/          # Hugging Face Space config
scripts/
  cache_detections.py
  train_pitch.py
  run.py
  eval_drift.py   # homography error vs a hand-calibrated check frame
  make_assets.sh  # GIF, stills and LinkedIn cut from a render
configs/        # optional hand calibration for a clip
weights/        # fine-tuned pitch landmark model
assets/         # demo video, GIF and stills
```

## Results on the sample clip

See [`RESULTS.md`](RESULTS.md) for the pitch-landmark training numbers and what works and what doesn't yet.

## Honest limitations (v0.2)

- **Camera cuts and replays:** the sample clip has no cuts, so re-calibration after a cut is untested; tracks are not re-linked across cuts, and close-ups or replays are not handled.
- **Jersey numbers:** on a wide main-camera shot players are 60 to 90 px tall and shirt numbers are a few blurry pixels. The reader is strict on purpose, so on the sample clip it named **no** players rather than guess. It needs tighter shots or 4K video.
- **Pass network** is inferred from possession changes, so a one-touch pass the ball detector misses is lost.
- **Pitch control** only counts players on screen, and uses a fixed reaction time and top speed for everyone.
- **Offside line** uses the deepest *visible* defender when the keeper is off screen; it is a visual guide, not a VAR decision.
- **AI captions** only see the measured facts, so they are as good as the tracking under them.
- The detector is pretrained (COCO), not yet fine-tuned on football.

## Roadmap

- Fine-tune the detector (player / goalkeeper / referee / ball) and score tracking with HOTA / IDF1.
- Evaluate end-to-end on SoccerNet Game State Reconstruction (GS-HOTA).
- BoT-SORT re-ID so IDs survive occlusions, and re-linking tracks across camera cuts.
- Retrain the landmark model on a GPU at 1280 px so calibration also works on close-ups.

## Credits and licences

- Pitch landmark and player datasets: Roboflow Universe *football-field-detection* (v14) and *football-players-detection* (v1), **CC BY 4.0**.
- 32-point pitch layout follows [roboflow/sports](https://github.com/roboflow/sports) (MIT).
- Shirt-number reading uses [EasyOCR](https://github.com/JaidedAI/EasyOCR) (Apache-2.0); captions use the Anthropic API.
- Ultralytics YOLO is **AGPL-3.0**; this repo is therefore released under AGPL-3.0 as well.
- The demo clip is a short excerpt of a Bundesliga broadcast (watermarked ScoutingFeed) used for non-commercial research demonstration only. Match footage belongs to its rights holders; do not reuse it. Run the pipeline on your own clips.
