# Results: PitchSight v0.2 on the sample clip

Sample: 30 s (750 frames, 1080p, 25 fps) single-camera broadcast excerpt. Everything below ran on a 4-core CPU with no GPU.

## Camera-to-pitch accuracy

Measured with `scripts/eval_drift.py` against hand-calibrated frames (`configs/sample_clip_calib.json` for frame 0, `configs/sample_clip_check_frame749.json` for frame 749; 9 and 10 landmarks, hand fit 0.24 m). The automatic pipeline never sees either file.

| Homography method | Error at frame 0 | Error after 30 s | Human input |
| --- | --- | --- | --- |
| Hand calibration + camera motion only | 0.24 m | 4.87 m (max 9.8 m) | 9 points |
| Hand calibration + camera motion + line snapping | 0.24 m | 0.50 m (max 1.6 m) | 9 points |
| **Automatic calibration + camera motion + line snapping** | **0.48 m** | **0.50 m** | none |

Automatic calibration on single frames, compared with the hand calibration or the tracked view:

| Frame | Result | Error |
| --- | --- | --- |
| 0 | found | 0.48 m |
| 150 | found | 0.21 m |
| 300 | found | 0.29 m |
| 450 | found | 0.73 m |
| 600 | rejected (too few lines matched), tracking carries on | n/a |
| 749 | found | 0.55 m |

Each automatic calibration takes about 15 to 20 s on a 4-core CPU; it runs once at the start and again only if camera tracking is lost.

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
| Top sprint (1 s window, median-filtered) | 26.6 km/h |
| Distance per outfield player | median 146 m per minute (23 players seen 10 s or longer), above typical full-match averages of roughly 110 to 120 m, partly from leftover position jitter |

## Jersey numbers

Only 1.3% of player boxes in the clip are 100 px or taller, the minimum the reader accepts. It read 28 crops and named **0** tracks: no number reached 3 agreeing confident reads. Test reads on smaller boxes returned confident but wrong digits, which is why the size gate exists.

## AI analyst captions

The clip splits into 5 phases of play. Captions in the demo come from the template writer, because no Claude API credentials were set where it was rendered; with credentials, `commentary.py` sends the same measured facts to `claude-opus-5-6`. The Claude path has not been run yet.

## Ask the match

The match index for the 30 s clip is 7.9 KB of JSON and takes about 1 s to build. It holds 7 pressing spells (2 won the ball back, 4 broken, 1 still running when the clip ends), 4 passes, 1 sprint over 25 km/h and the highest and deepest line for each team. The rule-based answerer returned a timestamped answer that matches the index for all 14 test questions (one of them, "Who scored?", correctly says the data can't answer). Answers are only as right as the tracking under them. The Claude path is tested with a mocked reply only. Answers and moments for the sample clip: `assets/demo_index.json`.

## Known gaps

- Passes are undercounted: a pass only registers when both passer and receiver are clearly closest to the ball for 3+ frames.
- IDs churn when players overlap (track numbers above 100 on a 30 s clip); BoT-SORT with re-ID is the fix.
- The detector is COCO-pretrained; a football-specific detector would separate referees and goalkeepers directly.
