#!/bin/bash
# Music for the aesthetic cut + soft real ambience from the ending clip, -14 LUFS.
set -e
cd "$(dirname "$0")/.."
OUT=${1:-build/mix_aesthetic.wav}
DUR=23.6
ffmpeg -v error -y -i audio/aes_music_b.mp3 -ss 9.0 -t 5.0 -i footage/raw/Clip_C.mov -filter_complex "\
[0:a]atrim=0:$DUR,asetpts=PTS-STARTPTS,aformat=sample_rates=48000:channel_layouts=stereo,afade=t=out:st=22.4:d=1.2[m];\
[1:a]aformat=sample_rates=48000:channel_layouts=stereo,highpass=f=200,lowpass=f=6000,volume=0.25,\
afade=t=in:st=0:d=1.2,afade=t=out:st=3.6:d=1.4,adelay=18630|18630[amb];\
[m][amb]amix=inputs=2:normalize=0,atrim=0:$DUR,apad=whole_dur=$DUR[mix]" -map "[mix]" -c:a pcm_s24le "$OUT.pre.wav"
J=$(ffmpeg -v info -i "$OUT.pre.wav" -af loudnorm=I=-14:TP=-1.0:LRA=11:print_format=json -f null - 2>&1 | sed -n '/^{/,/^}/p')
get() { echo "$J" | python3 -c "import json,sys; print(json.load(sys.stdin)['$1'])"; }
ffmpeg -v error -y -i "$OUT.pre.wav" -af "loudnorm=I=-14:TP=-1.0:LRA=11:measured_I=$(get input_i):measured_TP=$(get input_tp):measured_LRA=$(get input_lra):measured_thresh=$(get input_thresh):offset=$(get target_offset):linear=true,aresample=48000" -c:a pcm_s16le "$OUT"
rm "$OUT.pre.wav"
echo "wrote $OUT (input I=$(get input_i))"
