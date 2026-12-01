#!/usr/bin/env bash
# Join out/seg1..9.mp4 (re-encoded to constant 30 fps so per-segment container rounding cannot drift)
# and mux the narration.  Usage (from s4/ep01):  bash assemble.sh
set -euo pipefail
cd "$(dirname "$0")"
inputs=()
chain=""
for n in 1 2 3 4 5 6 7 8 9; do
  inputs+=(-i "out/seg$n.mp4")
  chain+="[$((n - 1)):v]"
done
# Total length = sum of segment frames / 30.  An open-ended apad with -shortest never terminates
# (the padder keeps producing silence after the video ends), so pad to a fixed length and cut with -t.
frames=0
for n in 1 2 3 4 5 6 7 8 9; do
  f=$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "out/seg$n.mp4" | tr -d '\r')
  frames=$((frames + f))
done
dur=$(python -c "print(f'{$frames/30:.4f}')")
echo "frames=$frames dur=$dur"
ffmpeg -y -hide_banner -loglevel error "${inputs[@]}" -i audio/narration.wav \
  -filter_complex "${chain}concat=n=9:v=1:a=0,fps=30,format=yuv420p[v];[9:a]apad=whole_dur=${dur}[a]" \
  -map "[v]" -map "[a]" -t "$dur" \
  -c:v libx264 -preset medium -crf 18 -c:a aac -b:a 192k -ar 48000 -movflags +faststart \
  out/ep01.mp4
ffprobe -v error -show_entries format=duration:stream=codec_name,width,height,r_frame_rate,nb_frames -of default=nw=1 out/ep01.mp4
