#!/bin/bash
# Rough cut: the 20s song as soundtrack, the 5s take laid at 0.
set -e
cd /home/adnathan/llamaswap/data/nightshift/pilot
ffmpeg -y -v error -i take-1.mp4 -i song-20s.wav -filter_complex \
  "[0:v]scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1[v]" \
  -map "[v]" -map 1:a -t 20 -c:v libx264 -preset fast -crf 20 -pix_fmt yuv420p -c:a aac -b:a 192k \
  pilot-cut.mp4
ffprobe -v error -show_entries format=duration,size -of default=nw=1 pilot-cut.mp4
