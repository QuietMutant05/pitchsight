#!/usr/bin/env bash
# Build README/LinkedIn assets from a rendered PitchSight video.
# Usage: scripts/make_assets.sh out.mp4 assets/
set -euo pipefail
IN="$1"
OUT="${2:-assets}"
mkdir -p "$OUT"

# README GIF: 8 s, 960 px wide, 12 fps, palette-optimised
ffmpeg -v error -y -ss 4 -t 8 -i "$IN" \
  -vf "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" \
  "$OUT/demo.gif"

# Full demo video (H.264, web-friendly)
ffmpeg -v error -y -i "$IN" -c:v libx264 -crf 24 -preset slow -pix_fmt yuv420p -movflags +faststart -an "$OUT/demo.mp4"

# LinkedIn cut: 15 s, 1080p
ffmpeg -v error -y -ss 6 -t 15 -i "$IN" -c:v libx264 -crf 20 -preset slow -pix_fmt yuv420p -movflags +faststart -an "$OUT/linkedin_15s.mp4"

# Stills
for t in 5 15 27; do
  ffmpeg -v error -y -ss "$t" -i "$IN" -frames:v 1 -q:v 2 "$OUT/still_${t}s.jpg"
done
ls -la "$OUT"
