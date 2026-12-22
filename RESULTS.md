# Results: PitchSight v0.3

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
| Possession (white / green) | 46% / 54% of owned frames |
| Passes detected | 5 |
| Frames with pressing (opponent within 5 m of carrier) | 321 |
| Top sprint (1 s window, median-filtered) | 26.6 km/h |
| Distance per outfield player | median 137 m per minute (22 players seen 10 s or longer), above typical full-match averages of roughly 110 to 120 m, partly from leftover position jitter |

## Jersey numbers

Only 1.3% of player boxes in the clip are 100 px or taller, the minimum the reader accepts. It read 28 crops and named **0** tracks: no number reached 3 agreeing confident reads. Test reads on smaller boxes returned confident but wrong digits, which is why the size gate exists.

## AI analyst captions

The clip splits into 5 phases of play. Captions in the demo come from the template writer, because no Claude API credentials were set where it was rendered; with credentials, `commentary.py` sends the same measured facts to `claude-opus-5-6`. The Claude path has not been run yet.

## Ask the match

The match index for the 30 s clip is about 8 KB of JSON and takes about 1 s to build. It holds 8 pressing spells (2 won the ball back, 5 broken, 1 still running when the clip ends), 5 passes, 1 sprint over 25 km/h and the highest and deepest line for each team. The rule-based answerer returned a timestamped answer that matches the index for all 14 test questions (one of them, "Who scored?", correctly says the data can't answer). Answers are only as right as the tracking under them. The Claude path is tested with a mocked reply only. Answers and moments for the sample clip: `assets/demo_index.json`.

## Swapped players (found in v0.3)

Following one player up close showed a White player labelled Green for ten seconds: two opponents had crossed and the tracker swapped their IDs. Each shirt reading now goes to a team on its own, and a track that changes shirts for good is split. On the TV clip that found **8** swaps. Corrections to earlier numbers:

- White's highest line was given as 70.5 m from their own goal. The line was smoothed across a change of possession, which mixed the two teams' lines. It is now smoothed within each spell of possession: 52.5 m.
- A 24.8 km/h run listed for Green belonged to White. Pressing spells went from 7 to 8 and passes from 4 to 5.

## Other cameras, other matches

30 s each at 12.5 fps, players found with YOLO26s on overlapping tiles. `scripts/eval_wide.py` compares every frame with the published positions.

| | Fixed camera, whole pitch | Stitched panorama |
| --- | --- | --- |
| Clip | SoccerTrack v6, 6500 x 1000 px | SoccerTrack v2 demo, 4096 x 1080 px |
| Pitch points marked | 65, published with the clip | 13, by hand |
| Players found | **95.7%** (within 2 m) | **92.1%** (within 3 m) |
| Position error, median / 90th percentile | 0.35 m / 0.92 m | 1.06 m / 2.22 m |
| Right team, of players put in a team | 99.6% | 88.1% |
| IDs per player over 30 s | 1.55 | not measurable, the published map has no IDs |
| Ball | tracked in 37% of frames, often wrongly | not followed |
| Automatic calibration | failed | failed |

How to read these:

- **Fixed camera:** truth and tracks use the same pitch points, so the error covers finding and following players, not the mapping.
- **Panorama:** the truth is read off the small map drawn into the demo video. That map runs 12 frames (about 1 s) ahead of the picture, found by trying offsets, and the comparison corrects for it. Part of the 1 m is a scale difference of up to 6% between that map's pitch mapping and this one.
- The shirt-colour settings were chosen while looking at these three clips, so expect somewhat lower team accuracy on a new match. Both wide clips were filmed at the same ground.

## Known gaps

- Passes are undercounted: a pass only registers when both passer and receiver are clearly closest to the ball for 3+ frames.
- IDs churn when players overlap (track numbers above 100 on a 30 s clip); BoT-SORT with re-ID is the fix.
- The detector is COCO-pretrained; a football-specific detector would separate referees and goalkeepers directly.
