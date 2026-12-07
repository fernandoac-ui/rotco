#!/usr/bin/env python3
"""Aesthetic / classic / urban cut: 1080x1920 @24fps, no text.
Film look (lifted blacks, olive greens, halation, bloom, grain, gate weave, flicker),
slow motion, dissolves and light leaks. Ends on Clip_C (walk to the green, skyline).

usage: aesthetic.py OUT.mp4 [--preview] [--model M.onnx] [--frames t1,t2,...]
"""
import os, sys, math, argparse, subprocess, time
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reel
from reel import Seg, interp, clamp, crop_rect, render_crop, src_frame, CLIPS, FS, RAW, probe

FPS = 24
W, H = reel.W, reel.H
DUR = 23.6
reel.SR_BLEND = 0.5

for _c in ['Clip_C', 'Clip_D']:
    w_, h_, f_ = probe(os.path.join(RAW, _c + '.mov'))
    CLIPS[_c] = dict(path=os.path.join(RAW, _c + '.mov'), w=w_, h=h_, fps=f_)

# music: audio/aes_music_b.mp3 (84 BPM, bars at 1.47 + 2.86k, drums in ~10.5, outro from ~20.1)
SEGS = [
    Seg(0.00, 2.90, 'Video_08', (0.0, 2.32), cx=0.5, zoom=[(0, 1.04), (2.9, 1.0)]),
    Seg(2.90, 5.76, 'Video_11', (6.0, 8.29), cx=[(0, 0.55), (2.86, 0.5)]),
    Seg(5.76, 8.62, 'Video_01', (0.9, 3.19), zoom=[(0, 1.04), (2.86, 1.12)], cy=0.5),
    Seg(8.62, 10.05, 'Clip_D', (0.0, 1.14), cx=[(0, 0.36), (1.43, 0.38)], zoom=[(0, 1.0), (1.43, 1.04)]),
    Seg(10.05, 12.91, 'Clip_A', (0.844, 1.988), cx=0.42, cy=0.58, zoom=[(0, 1.12), (2.86, 1.2)]),
    Seg(12.91, 14.34, 'Video_09', (0.0, 1.14), cx=0.45),
    Seg(14.34, 15.77, 'Video_03', (5.0, 6.14), cx=0.5),
    Seg(15.77, 17.20, 'Clip_B', (9.6, 10.74), cx=0.45, zoom=1.12),
    Seg(17.20, 18.63, 'Video_10', (0.5, 1.64), cx=0.5),
    Seg(18.63, 21.49, 'Clip_C', (8.5, 10.79), zoom=[(0, 1.03), (2.86, 1.08)]),
    Seg(21.49, DUR, 'Clip_C', (18.0, 18.0 + (DUR - 21.49) * 0.8), zoom=[(0, 1.08), (2.11, 1.03)]),
]
DISSOLVES = {8.62: 0.5, 17.20: 0.5, 18.63: 0.7, 21.49: 0.6}   # cut time -> dissolve duration
LEAKS = [(2.6, 1.0, 0), (9.85, 1.2, 1), (15.5, 0.9, 2), (18.3, 1.3, 3)]  # (start, dur, seed)
FADE_IN = 0.8
FADE_OUT = (22.5, DUR)

# ------------------------------------------------------------------ film look
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - 0.38 * np.clip(((xx - W / 2) / (W * 0.66)) ** 2 + ((yy - H / 2) / (H * 0.6)) ** 2, 0, 1) ** 1.4)[..., None]
del yy, xx
rng = np.random.default_rng(11)
GRAIN = [cv2.resize(rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32), (W, H),
                    interpolation=cv2.INTER_CUBIC)[..., None] for _ in range(24)]
LUMA = np.array([0.299, 0.587, 0.114], np.float32)

def film_grade(img, n, t):
    x = np.clip(img / 255.0, 0, 1).astype(np.float32)
    x *= np.array([1.035, 1.0, 0.95], np.float32)                     # warm balance
    hsv = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_RGB2HSV)            # H 0..360
    Hh, S, V = cv2.split(hsv)
    g = np.clip(1 - np.abs(Hh - 92) / 50, 0, 1)                        # greens/limes -> olive, calmer
    Hh = Hh - 14 * g; S = S * (1 - 0.42 * g); V = V * (1 - 0.06 * g)
    b = np.clip(1 - np.abs(Hh - 212) / 28, 0, 1)                       # sky -> soft teal
    Hh = Hh - 8 * b; S = S * (1 - 0.2 * b)
    S = S * 0.88
    x = cv2.cvtColor(cv2.merge([np.mod(Hh, 360), S, V]), cv2.COLOR_HSV2RGB)
    s = 0.7 * x + 0.3 * (x * x * (3 - 2 * x))                          # gentle contrast
    x = 0.06 + 0.885 * s                                               # lifted blacks, soft whites
    lum = x @ LUMA
    sh = ((1 - lum) ** 2)[..., None]; hi = (lum ** 2)[..., None]
    x = x + sh * np.array([-0.012, 0.012, 0.03], np.float32) + hi * np.array([0.035, 0.012, -0.03], np.float32)
    # halation + bloom (quarter res)
    small = cv2.resize(x, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    sl = small @ LUMA
    hal = np.clip((sl - 0.72) / 0.25, 0, 1)[..., None] * np.array([1.0, 0.45, 0.2], np.float32)
    hal = cv2.GaussianBlur(hal, (0, 0), 5)
    bloom = cv2.GaussianBlur(small, (0, 0), 9)
    hal = cv2.resize(hal, (W, H), interpolation=cv2.INTER_LINEAR)
    bloom = cv2.resize(bloom, (W, H), interpolation=cv2.INTER_LINEAR)
    x = x + hal * 0.22
    x = 1 - (1 - x) * (1 - bloom * 0.14)                               # screen
    x *= VIG
    # flicker + grain
    fl = 1 + 0.012 * math.sin(n * 2.3) * math.sin(n * 0.71 + 1.3)
    x *= fl
    lum = (x @ LUMA)[..., None]
    x = x + GRAIN[n % 24] * 0.03 * (1 - 0.6 * (2 * np.clip(lum, 0, 1) - 1) ** 2)
    return np.clip(x * 255, 0, 255)

def weave(t):
    dx = 1.6 * math.sin(2 * math.pi * 0.63 * t + 0.4) + 0.7 * math.sin(2 * math.pi * 1.7 * t + 2.1)
    dy = 1.2 * math.sin(2 * math.pi * 0.51 * t + 1.7) + 0.6 * math.sin(2 * math.pi * 2.3 * t)
    return dx, dy

def light_leak(t):
    out = None
    for t0, d, seed in LEAKS:
        if t0 <= t < t0 + d:
            u = (t - t0) / d
            a = math.sin(math.pi * u) ** 1.5
            r = np.random.default_rng(seed)
            lw, lh = 135, 240
            yy, xx = np.mgrid[0:lh, 0:lw].astype(np.float32)
            layer = np.zeros((lh, lw, 3), np.float32)
            side = r.choice([-1, 1])
            for k in range(3):
                cx0 = (0.0 if side < 0 else 1.0) * lw + r.uniform(-0.15, 0.15) * lw
                cy0 = r.uniform(0.15, 0.85) * lh
                vx = side * -r.uniform(0.25, 0.6) * lw; vy = r.uniform(-0.2, 0.2) * lh
                cx = cx0 + vx * u; cy = cy0 + vy * u
                rad = r.uniform(0.35, 0.6) * lw
                col = np.array([[1.0, 0.55, 0.22], [1.0, 0.35, 0.18], [1.0, 0.78, 0.45]][k], np.float32)
                blob = np.exp(-(((xx - cx) / rad) ** 2 + ((yy - cy) / (rad * 1.6)) ** 2))
                layer += blob[..., None] * col * r.uniform(0.5, 0.9)
            layer = np.clip(layer * a, 0, 1)
            out = layer if out is None else np.clip(out + layer, 0, 1)
    if out is None:
        return None
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_CUBIC)

# ------------------------------------------------------------------ render
def seg_index(t):
    for i, s in enumerate(SEGS):
        if s.t0 <= t < s.t1:
            return i
    return len(SEGS) - 1

def seg_image(seg, t, sh):
    u = t - seg.t0
    s = seg.src_time(u)
    ds = (seg.src_time(u + 0.01) - seg.src_time(u - 0.01)) / 0.02
    speed = ds * CLIPS[seg.clip]['fps'] / FPS
    fr = src_frame(seg.clip, s, speed)
    x0, y0, cw, ch = crop_rect(seg.clip, interp(seg.cx, u), interp(seg.cy, u), interp(seg.zoom, u))
    return render_crop(fr, x0, y0, cw, ch, shake=sh)

def preload(seg, margin=0.5):
    c = CLIPS[seg.clip]
    ss = [seg.src_time(u) for u in np.linspace(-margin, seg.dur + margin, 50)]
    FS.load(seg.clip, max(0, int(min(ss) * c['fps']) - 2), int(max(ss) * c['fps']) + 3)

def render_frame(n):
    t = n / FPS
    sh = weave(t)
    i = seg_index(t)
    img = seg_image(SEGS[i], t, sh)
    # dissolve around cut points (centered on the cut)
    for T, d in DISSOLVES.items():
        if abs(t - T) < d / 2:
            a = 0.5 + (t - T) / d          # 0..1 = weight of incoming
            j = seg_index(T)                # incoming segment
            k = j - 1
            if t >= T:   # we are in incoming; blend outgoing extended past its end
                out_img = seg_image(SEGS[k], t, sh)
                img = img * a + out_img * (1 - a)
            else:        # we are in outgoing; blend incoming started early
                in_img = seg_image(SEGS[j], t, sh)
                img = img * (1 - a) + in_img * a
    img = film_grade(img, n, t)
    leak = light_leak(t)
    if leak is not None:
        img = 255 - (255 - img) * (1 - leak * 0.6)
    if t < FADE_IN:
        img *= (t / FADE_IN) ** 1.5
    if t >= FADE_OUT[0]:
        img *= 1 - clamp((t - FADE_OUT[0]) / (FADE_OUT[1] - FADE_OUT[0])) ** 0.8
    return np.clip(img, 0, 255).astype(np.uint8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--preview', action='store_true')
    ap.add_argument('--model', default=''); ap.add_argument('--frames', default='')
    ap.add_argument('--splice', default='', help='existing render: reuse its frames outside --range')
    ap.add_argument('--range', default='', help='a,b seconds to re-render when splicing')
    a = ap.parse_args()
    reel.UP = reel.Upscaler(None if a.preview else a.model)
    reel.FS.cache.clear(); reel.FS.cap = 100
    for s in SEGS:
        preload(s)            # all ranges are small; keep them all
    if a.frames:
        os.makedirs(a.out, exist_ok=True)
        for tt in [float(v) for v in a.frames.split(',')]:
            cv2.imwrite(os.path.join(a.out, f'{tt:06.2f}.jpg'),
                        cv2.cvtColor(render_frame(int(round(tt * FPS))), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        return
    N = int(round(DUR * FPS))
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                            '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast' if a.preview else 'slow',
                            '-crf', '23' if a.preview else ('17' if a.splice else '19'), '-maxrate', '14M', '-bufsize', '28M',
                            '-profile:v', 'high', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', a.out],
                           stdin=subprocess.PIPE)
    t0 = time.time()
    dec = None
    if a.splice:
        ra, rb = [float(v) for v in a.range.split(',')]
        dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', a.splice, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                               stdout=subprocess.PIPE)
    for n in range(N):
        if dec is not None:
            old = dec.stdout.read(W * H * 3)
            if not (ra <= n / FPS < rb) and len(old) == W * H * 3:
                enc.stdin.write(old); continue
        enc.stdin.write(render_frame(n).tobytes())
        if n % 24 == 0:
            el = time.time() - t0
            print(f'frame {n}/{N} {el / (n + 1):.2f}s/frame eta {(N - n) * el / (n + 1) / 60:.1f}min', flush=True)
    enc.stdin.close(); enc.wait()
    print('done', a.out, f'{(time.time() - t0) / 60:.1f} min')

if __name__ == '__main__':
    main()
