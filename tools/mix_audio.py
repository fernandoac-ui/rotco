#!/usr/bin/env python3
"""Mix music + SFX + real crowd audio for the reel, loudness-normalised for Instagram (-14 LUFS).
usage: mix_audio.py OUT.wav [--no-music]"""
import os, sys, subprocess, json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, 'audio')
RAW = os.path.join(ROOT, 'footage', 'raw')
DUR = 45.4
no_music = '--no-music' in sys.argv
out = sys.argv[1]

# (file, start_in_reel, volume, src_trim_start, src_trim_dur, fade_in, fade_out)
ev = []
def add(f, t, vol, ss=0.0, dur=None, fi=0.0, fo=0.0):
    ev.append((f, t, vol, ss, dur, fi, fo))

S = lambda n: os.path.join(A, 'sfx', n + '.mp3')
for T in [2.0, 6.0, 16.0, 20.0, 22.0, 34.0, 38.0]:
    add(S('whoosh1'), T - 0.29, 0.55)
for T in [4.0, 11.5, 18.0, 28.0, 36.0, 42.0]:
    add(S('whoosh2'), T - 0.08, 0.45)
# drop 1: tee shot
add(S('riser'), 8.0 - 1.45, 0.45)
add(S('reverse'), 8.0 - 1.26, 0.55)
add(S('golfhit'), 7.97, 0.95)
add(S('boom2'), 8.0, 0.75)
add(S('boom'), 8.0, 1.6)
# chip shot
add(S('golfhit'), 12.97, 0.55)
# putt -> celebration
add(S('cup'), 23.15, 0.8)
add(S('reverse'), 24.0 - 1.26, 0.55)
add(S('boom2'), 24.0, 0.75)
add(S('boom'), 24.0, 1.6)
add(os.path.join(RAW, 'Clip_B.mov'), 23.7, 1.5, ss=6.3, dur=5.2, fi=0.15, fo=1.2)
add(S('cheer'), 24.0, 0.35, fo=1.0)
# photo dump
for T in [40.0, 40.5, 41.0, 41.5]:
    add(S('shutter'), T - 0.01, 0.75)
# text pops
for T in [0.2, 0.45, 16.25, 16.5, 22.2, 42.2, 42.55]:
    add(S('pop'), T, 0.4)

inputs = []
fc = []
labels = []
if not no_music:
    inputs += ['-i', os.path.join(A, 'music_v2.mp3')]
    fc.append(f'[0:a]atrim=start=0.04,asetpts=PTS-STARTPTS,aformat=sample_rates=48000:channel_layouts=stereo,'
              f'volume=0.9,afade=t=out:st={DUR - 0.8}:d=0.8[m]')
    labels.append('[m]')
for i, (f, t, vol, ss, dur, fi, fo) in enumerate(ev):
    idx = len(inputs) // 2
    inputs += ['-i', f]
    chain = f'[{idx}:a]'
    trim = f'atrim=start={ss}' + (f':duration={dur}' if dur else '')
    chain += f'{trim},asetpts=PTS-STARTPTS,aformat=sample_rates=48000:channel_layouts=stereo,volume={vol}'
    if fi:
        chain += f',afade=t=in:st=0:d={fi}'
    if fo and dur:
        chain += f',afade=t=out:st={dur - fo}:d={fo}'
    elif fo:
        chain += f',areverse,afade=t=in:st=0:d={fo},areverse'
    ms = int(round(t * 1000))
    chain += f',adelay={ms}|{ms}[e{i}]'
    fc.append(chain)
    labels.append(f'[e{i}]')
fc.append(f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:dropout_transition=0,"
          f"atrim=0:{DUR},apad=whole_dur={DUR}[mix]")
pre = out + '.pre.wav'
subprocess.run(['ffmpeg', '-v', 'error', '-y', *inputs, '-filter_complex', ';'.join(fc), '-map', '[mix]',
                '-c:a', 'pcm_s24le', pre], check=True)
if no_music:
    # keep SFX at the same absolute level they have in the music mix, so a song added in the app sits on top
    gain = float(os.environ.get('MIX_GAIN_DB', '-2.3'))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', pre, '-af', f'volume={gain}dB,alimiter=limit=0.89:level=false',
                    '-c:a', 'pcm_s16le', out], check=True)
    os.remove(pre); print('wrote', out); sys.exit(0)
# two-pass loudnorm to -14 LUFS / -1 dBTP
r = subprocess.run(['ffmpeg', '-v', 'info', '-i', pre, '-af', 'loudnorm=I=-14:TP=-1.0:LRA=11:print_format=json',
                    '-f', 'null', '-'], capture_output=True, text=True).stderr
js = json.loads(r[r.rindex('{'):r.rindex('}') + 1])
print('measured', {k: js[k] for k in ['input_i', 'input_tp', 'input_lra']})
af = (f"loudnorm=I=-14:TP=-1.0:LRA=11:measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
      f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true")
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', pre, '-af', af + ',aresample=48000', '-c:a', 'pcm_s16le', out],
               check=True)
os.remove(pre)
print('wrote', out)
