#!/usr/bin/env bash
# Record the backup video: warm-up (not recorded) -> asciinema (100x36 terminal) -> agg GIF -> ffmpeg MP4 -> sample frames.
set -eu
cd /root/vtool
PY=/root/vtool/.venv-port/bin/python
mkdir -p demo/recording
bash demo/start_server_demo.sh > /dev/null
$PY demo/demo.py --warmup                                    # model into memory before recording
# a pty of fixed size (script) so asciinema records a 100-column terminal
script -q -e -c "stty cols 100 rows 36; TERM=xterm-256color asciinema rec -q --overwrite -c 'bash demo/record_run.sh' demo/recording/demo.cast" /dev/null
# no idle compression (idle limit far above any wait), real speed; Nanum Gothic Coding renders Hangul at double width
/opt/agg/agg --font-family "NanumGothicCoding" --font-dir /usr/share/fonts/truetype/nanum --font-size 28 \
  --idle-time-limit 600 --speed 1 --last-frame-duration 6 --theme monokai --no-loop \
  demo/recording/demo.cast demo/recording/demo.gif
ffmpeg -y -loglevel error -i demo/recording/demo.gif -movflags +faststart -pix_fmt yuv420p \
  -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=30" -c:v libx264 -crf 18 demo/recording/demo_local.mp4
rm -f demo/recording/frame_*.png
dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 demo/recording/demo_local.mp4)
for t in 0.2 0.25 0.5 0.75 0.99; do
  ffmpeg -y -loglevel error -ss "$(echo "$dur*$t" | bc -l)" -i demo/recording/demo_local.mp4 -frames:v 1 "demo/recording/frame_$t.png"
done
ffprobe -v error -select_streams v:0 -show_entries stream=width,height -show_entries format=duration,size -of default=nw=1 demo/recording/demo_local.mp4
