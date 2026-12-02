#!/usr/bin/env bash
# Join out/seg1..10.mp4 (re-encoded to constant 30 fps so per-segment container rounding cannot drift)
# and mux the narration.  Usage (from s4/ep02):  bash assemble.sh
set -euo pipefail
cd "$(dirname "$0")"
SEGS="1 2 3 4 5 6 7 8 9 10"
NSEG=10
inputs=()
pre=""
chain=""
for n in $SEGS; do
  inputs+=(-i "out/seg$n.mp4")
  # Re-stamp every frame as frame_index/30 so concat keeps all frames: an fps filter after concat
  # dropped one frame where a segment's container timestamps were rounded (ep02 v2, inside seg10).
  pre+="[$((n - 1)):v]setpts=N/(30*TB)[s$n];"
  chain+="[s$n]"
done
# Total length = sum of segment frames / 30.  An open-ended apad with -shortest never terminates
# (the padder keeps producing silence after the video ends), so pad to a fixed length and cut with -t.
frames=0
for n in $SEGS; do
  f=$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "out/seg$n.mp4" | tr -d '\r')
  frames=$((frames + f))
done
dur=$(python -c "print(f'{$frames/30:.4f}')")
echo "frames=$frames dur=$dur"
ffmpeg -y -hide_banner -loglevel error "${inputs[@]}" -i audio/narration.wav \
  -filter_complex "${pre}${chain}concat=n=${NSEG}:v=1:a=0,format=yuv420p[v];[${NSEG}:a]apad=whole_dur=${dur}[a]" \
  -map "[v]" -map "[a]" -t "$dur" \
  -r 30 -c:v libx264 -preset medium -crf 18 -c:a aac -b:a 192k -ar 48000 -movflags +faststart \
  out/ep02.mp4
ffprobe -v error -show_entries format=duration:stream=codec_name,width,height,r_frame_rate,nb_frames -of default=nw=1 out/ep02.mp4
