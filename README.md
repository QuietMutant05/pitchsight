# PitchSight

**One broadcast football camera → a full tactical board.**

PitchSight takes an ordinary TV-style football (soccer) clip and reconstructs the game state on a top-down pitch. Every player is detected, tracked and assigned to a team, the camera view is mapped to real pitch metres **with no manual calibration**, and the system draws live tactics on top: **pitch control**, a **pressing map**, a **pass network** and the **offside line**, plus speed, distance, heatmaps and an **AI analyst caption** for each phase of play. Then you can **ask the match** questions in plain English ("When did Green's press break?") and get an answer from the tracking data with the moment cut from the video. **Follow one player** to see every run they make up close, or read a **playbook** for each team. It runs on a panning TV camera, on a fixed camera that sees the whole pitch and on a stitched panorama. A Gradio app (`app.py`) lets anyone upload a clip, get the board back and ask about it.

**[Live demo](https://quietmutant05.github.io/demos/pitchsight/)** · **[Try it on your own clip in Google Colab](https://colab.research.google.com/github/QuietMutant05/pitchsight/blob/main/notebooks/try_your_clip.ipynb)**

![PitchSight demo](assets/demo.gif)

> Full-quality demo: [`assets/demo.mp4`](assets/demo.mp4)

## What it does

| Layer | How | Output |
| --- | --- | --- |
| Detection | YOLO26 (Ultralytics) at 1280 px, person + ball | boxes every frame |
| Tracking | ByteTrack, 2 s lost-track buffer | stable player IDs |
| Teams | shirt colours grouped by hue (grass masked, brightness counting little), voted per track; a track that changes shirts is split | team A / team B / referees & keepers |
| Pitch mapping | ORB camera-motion tracking + snapping the pitch template onto painted lines (robust least squares), with an optional YOLO26-pose landmark model as a gated extra input | image px → pitch metres (105 × 68 m) |
| Physical stats | smoothed pitch tracks | speed (km/h), distance covered (m), heatmaps |
| Possession & passes | nearest player to the ball, debounced; possession changes between team-mates | possession %, pass network |
| Pressing | opponents within 5 m of the ball carrier | pressing actions, pressing heatmap |
| Offside line | last visible defender of the team without the ball | live line on the broadcast and the board |
| Pitch control | time-to-intercept race to every 1.5 m cell (reaction time + run at top speed, current velocity), scored only on the part of the pitch the camera sees | which team owns each zone, space controlled % |
| AI analyst | phases of play cut from possession; measured facts per phase sent to Claude (`claude-opus-5-6`), which writes one caption each; template captions when no API key is set | a caption bar on the broadcast, `*_commentary.json` |
| Ask the match | a match index (summary, timestamped events: possession won, passes, pressing spells and how each ended, sprints, highest/deepest line; one row per second) built from the game state; Claude answers questions from it and cites timestamps; rule-based answers when no API key is set | an answer, the moments it used, a clip and still of the moment |
| Player focus | runs of 15 km/h or more for a second and 8 m; path, top speed, direction changes, gap to the nearest opponent, last defender, pitch control within 10 m of the finish | a close-up video, `*_runs.json`, every doubtful run flagged with the reason |
| Team playbook | shape with and without the ball, channels, passes, pressing, reaction to losing it, runs | `*_playbook.txt`, each line with its number of examples and timestamps |
| Jersey numbers | EasyOCR on the shirt region of tall-enough boxes, voted per track; optional roster CSV for names | `#8` or a name instead of a track ID |

The broadcast view also gets the pitch lines re-projected onto it (thin cyan lines), which is the quickest way to see that the camera-to-pitch mapping is right.

## Ask the match

![Ask the match](assets/ask_the_match.jpg)

After a clip is analysed, PitchSight builds a small **match index** from the game state (`pitchsight/ask.py`): a summary, a timestamped event list and one row per second. Questions are answered from that index only, and every answer cites the moments it used, so you can jump to them and check by eye. The app cuts a 5-second clip and a still of the first moment from the tactical board.

Real answers on the sample clip (rule-based answerer, no API key):

| Question | Answer |
| --- | --- |
| When did Green's press break? | At 14.6 s: White passed out of it after a 1.1 s Green press with up to 2 players in the middle third, centre. 2 other presses were broken too. |
| Did any press win the ball back? | 2 of 8 presses won the ball back, first at 26.0 s. |
| Who was the fastest player? | The fastest reading was 26.6 km/h by a Green player (track 165) at 18.8 s. |
| How high was White's defensive line? | White's line was highest at 24.1 s, 52.5 m from their own goal (average 48.4 m). |
| Who controlled the space? | White controlled 55% of the visible space on average, peaking at 68% around 5.0 s. |
| When did White lose the ball? | The clean turnovers were at 16.8 s and 29.0 s (Green won it both times). |
| Who scored? | Goals, shots, fouls and set pieces aren't in the tracking data, so I can't answer that. |

```bash
python scripts/run.py my_clip.mp4 out/board.mp4          # also writes out/board_index.json
python scripts/ask.py out/board_index.json "When did the press break?" --video out/board.mp4
python scripts/ask.py assets/demo_index.json "Who controlled the space?"   # try it on the sample clip
```

**What needs a key.** With Claude credentials (`ant auth login` or `ANTHROPIC_API_KEY`), the whole index goes to Claude (`claude-opus-5-6`), which answers any phrasing in one or two sentences, uses only the measured facts, says when the data can't answer and returns the timestamps it used (checked against the clip length). Without a key, a rule-based answerer covers the common question types: pressing (biggest press, when a press broke, presses that won the ball), passes, possession, turnovers, speed, distance, the defensive/offside line and space controlled. Everything else, including the clips and stills, works without a key. The Claude path is unit-tested with a mocked API reply but has not been run against the live API yet.

## Follow one player

![Player focus](assets/player_focus.gif)

```bash
python scripts/run.py my_clip.mp4 out/board.mp4 --focus 163   # leave --focus out for the best run in the clip
```

> Run at 1.1 s: 42 m in 6.9 s, top speed 26 km/h, towards goal. Nearest opponent: 12.1 m at the start, 0.6 m at the end.

Tracking gives position and speed, not body movement or stride. Every run says whether to trust it: a lost track, a jump in position, or a crossing with another player where the IDs may have swapped are named, never smoothed over.

## Team playbook

`pitchsight/playbook.py` sorts what each team did into chapters: shape, building, passing, pressing, after losing the ball, runs. Every line carries its evidence, for example `[repeated in this clip]` for three or more examples or `[seen once]`, and the seconds to look at. It describes the clip, not a team's habits over a season. It names no formation, because splitting a team into lines gave a different answer from one second to the next when checked against published positions. If the ball couldn't be followed, the chapters that need it are left out.

## Three camera types

| Camera | Pitch mapping | Runs, shape | Passing, pressing, possession |
| --- | --- | --- | --- |
| TV main camera that pans and zooms | automatic | yes | yes |
| Fixed, whole pitch in view | a few landmarks marked once | yes | not on the test clip: the ball is about 6 px wide |
| Stitched panorama (curved lines) | 8 or more landmarks marked once, cylindrical lens model (`panorama.py`) | yes | not on the test clip |

```bash
python scripts/run_wide.py match.mp4 configs/soccertrack22.json out/
```

The automatic calibration was tried on both wide views and found neither. Accuracy against published positions is in [`RESULTS.md`](RESULTS.md#other-cameras-other-matches).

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
  ask.py        # "ask the match": match index, Q&A (Claude, rule fallback), moment clips
  focus.py      # one player's runs: path, speed, defenders, space, and what to doubt
  render_focus.py  # the close-up video of a run
  playbook.py   # what each team did, with the examples behind every line
  wide.py       # tiled detection for full-pitch cameras
  panorama.py   # pixel-to-pitch mapping for a stitched panorama
  jersey.py     # shirt-number OCR voted per track, roster names
  analysis.py   # tracking, teams, positions, speed, possession, passes, pressing, offside
  render.py     # broadcast + tactical board video
app.py          # Gradio demo
space/          # Hugging Face Space config
scripts/
  cache_detections.py
  train_pitch.py
  run.py
  ask.py          # ask the match from the command line
  run_wide.py     # fixed camera or panorama, from a config with a few pitch points
  eval_wide.py    # compare a full-pitch clip with its published positions
  export_web.py   # data for the web demo
  eval_drift.py   # homography error vs a hand-calibrated check frame
  make_assets.sh  # GIF, stills and LinkedIn cut from a render
notebooks/      # Colab notebook: run PitchSight on your own clip
configs/        # optional hand calibration for a clip
weights/        # fine-tuned pitch landmark model
assets/         # demo video, GIF and stills
```

## Results on the sample clip

See [`RESULTS.md`](RESULTS.md) for the pitch-landmark training numbers and what works and what doesn't yet.

## Honest limitations (v0.3)

- **Camera cuts and replays:** the sample clip has no cuts, so re-calibration after a cut is untested; tracks are not re-linked across cuts, and close-ups or replays are not handled.
- **Swapped players:** when two opponents cross, the shirt colour shows the swap and the track is split. Two team-mates who cross can't be told apart, so those runs are flagged.
- **Small ball:** on full-pitch views the ball is a few pixels wide. It was lost for most of both test clips, so nothing that needs it is reported there.
- **Jersey numbers:** on a wide main-camera shot players are 60 to 90 px tall and shirt numbers are a few blurry pixels. The reader is strict on purpose, so on the sample clip it named **no** players rather than guess. It needs tighter shots or 4K video.
- **Pass network** is inferred from possession changes, so a one-touch pass the ball detector misses is lost.
- **Pitch control** only counts players on screen, and uses a fixed reaction time and top speed for everyone.
- **Offside line** uses the deepest *visible* defender when the keeper is off screen; it is a visual guide, not a VAR decision.
- **AI captions** only see the measured facts, so they are as good as the tracking under them.
- **Ask the match** answers from the same facts, so it can't see goals, shots, fouls or shirt numbers, and "track 165" is a tracker ID, not a player. The rule-based answerer only knows the question types listed above; anything else gets the clip summary.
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
- Fixed-camera test clip: **SoccerTrack** (dataset v6), Scott et al., CVPR Workshops 2022, GNU LGPL 3.0. Panorama test clip: **SoccerTrack v2**, Scott et al., arXiv:2508.01802, CC BY 4.0. Neither clip is stored here; the player-focus GIF is made from the first.
- The TV demo clip is a short excerpt of a Bundesliga broadcast (watermarked ScoutingFeed) used for non-commercial research demonstration only. Match footage belongs to its rights holders; do not reuse it. Run the pipeline on your own clips.
