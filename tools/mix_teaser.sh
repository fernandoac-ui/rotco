#!/bin/bash
# Audio for the cadii story teaser (11.5 s), -14 LUFS:
#   real phone audio of the swing (sunrise ambience + the strike), soft piano bed,
#   an airy whoosh on the burn to cream and a shimmer on the wordmark write-on.
# usage: mix_teaser.sh [OUT.wav] [--no-music GAIN_DB]
#   --no-music applies the same gain the music mix got (so the strike sounds the same) + a limiter,
#   instead of normalising the quiet ambience up to -14.
set -e
cd "$(dirname "$0")/.."
OUT=${1:-build/mix_teaser.wav}
MUSIC_VOL=0.85
[ "$2" = "--no-music" ] && MUSIC_VOL=0
DUR=11.5
SRC_START=1.4          # must match SRC_START in teaser.py
ffmpeg -v error -y -ss $SRC_START -t 7.0 -i footage/raw/IMG_9823.mov -i audio/teaser_music_b.mp3 \
  -i audio/sfx/air_whoosh.mp3 -i audio/sfx/shimmer.mp3 -filter_complex "\
[0:a:1]aformat=sample_rates=48000:channel_layouts=stereo,highpass=f=60,afade=t=out:st=5.8:d=0.8[clip];\
[1:a]aformat=sample_rates=48000:channel_layouts=stereo,volume=$MUSIC_VOL,afade=t=out:st=10.8:d=0.7[m];\
[2:a]aformat=sample_rates=48000:channel_layouts=stereo,volume=0.45,adelay=5800|5800[wh];\
[3:a]aformat=sample_rates=48000:channel_layouts=stereo,volume=0.5,adelay=7070|7070[sh];\
[clip][m][wh][sh]amix=inputs=4:normalize=0,atrim=0:$DUR,apad=whole_dur=$DUR[mix]" \
  -map "[mix]" -c:a pcm_s24le "$OUT.pre.wav"
if [ "$2" = "--no-music" ]; then
  ffmpeg -v error -y -i "$OUT.pre.wav" -af "volume=${3}dB,alimiter=limit=0.89:level=false,aresample=48000" -c:a pcm_s16le "$OUT"
  rm "$OUT.pre.wav"; echo "wrote $OUT (gain ${3} dB)"; exit 0
fi
J=$(ffmpeg -v info -i "$OUT.pre.wav" -af loudnorm=I=-14:TP=-1.0:LRA=11:print_format=json -f null - 2>&1 | sed -n '/^{/,/^}/p')
get() { echo "$J" | python3 -c "import json,sys; print(json.load(sys.stdin)['$1'])"; }
ffmpeg -v error -y -i "$OUT.pre.wav" -af "loudnorm=I=-14:TP=-1.0:LRA=11:measured_I=$(get input_i):measured_TP=$(get input_tp):measured_LRA=$(get input_lra):measured_thresh=$(get input_thresh):offset=$(get target_offset):linear=true,aresample=48000" -c:a pcm_s16le "$OUT"
rm "$OUT.pre.wav"
echo "wrote $OUT (input I=$(get input_i), gain $(python3 -c "print(round(-14-$(get input_i),2))") dB)"
