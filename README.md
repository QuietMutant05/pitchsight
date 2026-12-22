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
| Pitch mapping | YOLO26-pose fine-tuned to 32 pitch landmarks → RANSAC homography, fused with ORB camera-motion tracking | image px → pitch metres (105 × 68 m) |
| Physical stats | smoothed pitch tracks | speed (km/h), distance covered (m), heatmaps |
| Possession & passes | nearest player to the ball, debounced; possession changes between team-mates | possession %, pass network |
| Pressing | opponents within 5 m of the ball carrier | pressing actions, pressing heatmap |
| Offside line | second-last defender of the team without the ball | live line on the broadcast and the board |

The broadcast view also gets the pitch lines re-projected onto it (thin cyan lines), which is the quickest way to see that the camera-to-pitch mapping is right.

## How the pitch mapping stays stable

Broadcast cameras pan and zoom all the time, and landmark detectors flicker. PitchSight uses a small complementary filter:

1. **Landmarks:** the pose model finds up to 32 known pitch points (corners, box corners, centre circle). With 5+ confident points and a reprojection error under 1.5 m, it gives a fresh homography.
2. **Camera motion:** ORB features on the grass and stands (players and overlays masked) give the frame-to-frame camera motion, which carries the last homography forward.
3. **Fusion:** when both exist, the result is 75% motion + 25% landmarks, so it is smooth and still drift-free. A clip can also be seeded with a hand-picked calibration (`configs/*.json`).

## Quick start

```bash
pip install -r requirements.txt

# 1. (optional) fine-tune the pitch landmark model, ~10 min on a free Kaggle/Colab T4
python scripts/train_pitch.py --data path/to/football-field-detection/data.yaml

# 2. run on any clip
python scripts/run.py my_clip.mp4 out.mp4 \
    --pitch-model weights/pitch-keypoints-yolo26n.pt \
    --team-names "Red=FC Barcelona,White=Opponent"
```

Detections and the game state are cached in `cache/`, so re-rendering after a style change takes seconds.

## Repo layout

```
pitchsight/
  pitch.py      # 32-landmark pitch model, homography, reprojection error
  camera.py     # ORB camera-motion estimation
  analysis.py   # tracking, teams, positions, speed, possession, passes, pressing, offside
  render.py     # broadcast + tactical board video
scripts/
  cache_detections.py
  train_pitch.py
  run.py
configs/        # optional hand calibration for a clip
weights/        # fine-tuned pitch landmark model
assets/         # demo video, GIF and stills
```

## Results on the sample clip

See [`RESULTS.md`](RESULTS.md) for the pitch-landmark training numbers and what works and what doesn't yet.

## Honest limitations (v0.1)

- **Camera cuts and replays** reset nothing yet; tracks and the homography assume one continuous wide shot.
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
