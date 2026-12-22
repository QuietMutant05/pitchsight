# Results: PitchSight v0.1 on the sample clip

Sample: 30 s (750 frames, 1080p, 25 fps) single-camera broadcast excerpt. Everything below ran on a 4-core CPU with no GPU.

## Camera-to-pitch accuracy

Measured with `scripts/eval_drift.py` against a hand-calibrated **last** frame (`configs/sample_clip_check_frame749.json`, 10 landmarks, hand fit 0.24 m). The pipeline never sees that file.

| Homography method | Mean landmark error after 30 s | Grid disagreement |
| --- | --- | --- |
| Camera motion only (ORB, chained) | 4.87 m (max 9.8 m) | 6.86 m |
| Camera motion + line snapping | **0.50 m** (max 1.6 m) | **0.40 m** |

Line snapping accepted a correction on 178 of 750 frames; the rest were already within tolerance.

## Pitch landmark model (YOLO26n-pose, 32 points)

Fine-tuned for 26 epochs at 640 px on 255 images (Roboflow *football-field-detection* v14, CC BY 4.0), about 35 minutes on CPU.

| Validation (34 images) | Box mAP50 | Pose mAP50 | Pose mAP50-95 |
| --- | --- | --- | --- |
| Epoch 1 | 0.35 | 0.00 | 0.00 |
| Epoch 26 (shipped) | 0.997 | 0.997 | 0.507 |

On the sample clip it still mislabels landmarks across halves (for example placing the centre circle on the wrong side), so its fixes fail the 3 m agreement gate and were not used. Validation images come from the same broadcasts as the training images, which flatters the scores. Next step: train YOLO26s/m-pose at 1280 px on a GPU with more varied stadiums.

## Game state on the clip

| Measure | Value |
| --- | --- |
| People tracked per frame (on pitch) | 23 on average |
| Ball followed | 687 of 750 frames (92%) |
| Possession (white / green) | 50% / 50% of owned frames |
| Passes detected | 4 |
| Frames with pressing (opponent within 5 m of carrier) | 275 |
| Top sprint (1 s window, median-filtered) | 25.6 km/h |
| Distance per outfield player | median 146 m per minute (23 players seen 10 s or longer), above typical full-match averages of roughly 110 to 120 m, partly from leftover position jitter |

## Known gaps

- Passes are undercounted: a pass only registers when both passer and receiver are clearly closest to the ball for 3+ frames.
- IDs churn when players overlap (track numbers above 100 on a 30 s clip); BoT-SORT with re-ID is the fix.
- The detector is COCO-pretrained; a football-specific detector would separate referees and goalkeepers directly.
