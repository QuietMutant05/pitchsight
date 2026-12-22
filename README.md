# PitchSight

**One broadcast football camera → a full tactical board.**

PitchSight takes an ordinary TV-style football (soccer) clip and reconstructs the game state on a top-down pitch: every player is detected, tracked and assigned to a team, the camera view is mapped to real pitch metres, and the system draws live tactics on top — a **pressing map**, a **pass network** and the **offside line** — plus speed, distance and heatmaps.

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

The broadcast view also gets the pitch lines re-projected onto it (thin cyan lines), which is the quickest way to see that the camera-to-pitch mapping is right.

## How the pitch mapping stays stable

Broadcast cameras pan and zoom all the time, and that is the hard part: a player box is only useful once you know where on the pitch it stands. PitchSight keeps a camera-to-pitch homography for every frame in three steps:

1. **Start:** the first frame is calibrated from 9 known pitch points (`configs/sample_clip_calib.json`), or by the landmark model when it is confident.
2. **Follow the camera:** ORB features on the grass and stands (players and TV overlays masked out) give the frame-to-frame camera motion, which carries the homography forward.
3. **Snap to the lines:** the white pitch lines are extracted (bright, unsaturated, thin, next to grass, players masked), turned into a distance map, and a small correction homography is solved so the projected pitch template (touchlines, halfway line, boxes, centre circle, penalty arcs) sits on the painted lines. This removes the drift that step 2 accumulates.

On the sample clip this cuts the error after 30 seconds from **4.9 m to 0.5 m** (measured against a hand-calibrated last frame the pipeline never sees; see [`RESULTS.md`](RESULTS.md)).

A fine-tuned YOLO26n-pose model for the 32 pitch landmarks is included (`weights/`). In v0.1 it was trained for only ~30 minutes on a CPU, so every landmark fix is **gated**: it is used only if it agrees with the tracked homography to within 3 m. Retraining it on a GPU at 1280 px is on the roadmap.

## Quick start

```bash
pip install -r requirements.txt

# 1. (optional) fine-tune the pitch landmark model, ~10 min on a free Kaggle/Colab T4
python scripts/train_pitch.py --data path/to/football-field-detection/data.yaml

# 2. run on any clip
python scripts/run.py my_clip.mp4 out.mp4 \
    --calib configs/my_clip_calib.json \
    --pitch-model weights/pitch-keypoints-yolo26n.pt \
    --team-names "Red=FC Barcelona,White=Opponent"
```

Detections and the game state are cached in `cache/`, so re-rendering after a style change takes seconds.

## Repo layout

```
pitchsight/
  pitch.py      # 32-landmark pitch model, homography, reprojection error
  camera.py     # ORB camera-motion estimation
  lines.py      # snap the pitch template onto painted lines (drift correction)
  analysis.py   # tracking, teams, positions, speed, possession, passes, pressing, offside
  render.py     # broadcast + tactical board video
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

## Honest limitations (v0.1)

- **Camera cuts and replays** reset nothing yet; tracks and the homography assume one continuous wide shot, and a new clip needs its first frame calibrated with 9 points in a JSON file until the landmark model is retrained.
- **Pass network** is inferred from possession changes, so a one-touch pass the ball detector misses is lost, and a tackle that keeps the ball within a team is not separated from a pass.
- **Offside line** uses the deepest *visible* defender when the keeper is off screen; it is a visual guide, not a VAR-grade decision.
- **Teams by colour** can mix up a goalkeeper or referee whose kit is close to a team colour.
- The detector is pretrained (COCO), not yet fine-tuned on football; fine-tuning it on the Roboflow football dataset is the next step.

## Roadmap

- Fine-tune the detector (player / goalkeeper / referee / ball) and score tracking with HOTA / IDF1.
- Evaluate end-to-end on SoccerNet Game State Reconstruction (GS-HOTA).
- BoT-SORT re-ID so IDs survive occlusions; jersey-number OCR.
- Gradio demo on Hugging Face Spaces.

## Credits and licences

- Pitch landmark and player datasets: Roboflow Universe *football-field-detection* (v14) and *football-players-detection* (v1), **CC BY 4.0**.
- 32-point pitch layout follows [roboflow/sports](https://github.com/roboflow/sports) (MIT).
- Ultralytics YOLO is **AGPL-3.0**; this repo is therefore released under AGPL-3.0 as well.
- The demo clip is a short excerpt of a Bundesliga broadcast (watermarked ScoutingFeed) used for non-commercial research demonstration only. Match footage belongs to its rights holders; do not reuse it. Run the pipeline on your own clips.
