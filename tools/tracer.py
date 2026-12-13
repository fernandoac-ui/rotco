#!/usr/bin/env python3
"""Ball tracer for IMG_9823.mov (driving range, sunrise).

Ball positions were measured frame by frame (yellow range ball):
  ascent  frames 123-133: colour + 3-frame-difference detections, fitted with a
          perspective (rational) model -> impact at frame ~120.4, exits top at ~133
  descent frames 164-198: background-subtraction detections, re-enters at the top,
          then passes behind the golfer's head; quadratic fit extrapolated to the
          ground line (landing hidden behind the golfer).
The tracer is drawn on top of the video, growing with the ball, Toptracer-style.

usage: tracer.py OUT.mp4 [--start 2.5] [--end 8.6] [--frames t1,t2]
"""
import os, sys, argparse, subprocess, math
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'footage', 'raw', 'IMG_9823.mov')
W, H, FPS = 1080, 1920, 30
TONEMAP = ('zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,'
           'zscale=t=bt709:m=bt709:r=tv,format=rgb24')

# ---- measured data (frame index in the source, 30 fps) ----
BALL0 = (697.0, 1428.0)                       # ball at address
ASC_P = [6.21133828e+02, 5.91680943e+01, -1.34604193e-01, 7.08994187e+02,
         -8.66946593e+01, 1.52694361e+00, 1.29426553e-01]
T_IMPACT = 120.38
DESC = {164: (450, 5), 165: (449, 15), 166: (449, 26), 167: (448, 36), 168: (447, 48), 169: (446, 59),
        170: (445, 70), 171: (444, 81), 172: (444, 93), 173: (443, 104), 174: (442, 117), 175: (442, 129),
        176: (441, 141), 177: (441, 154), 178: (440, 167), 179: (440, 179), 180: (439, 193), 181: (439, 205),
        182: (438, 219), 183: (438, 232), 184: (438, 245), 185: (437, 259), 186: (437, 273), 187: (437, 287),
        188: (437, 301), 189: (437, 315), 190: (436, 329), 191: (436, 344), 192: (436, 358), 193: (436, 373),
        194: (436, 387), 195: (436, 402), 196: (436, 417), 198: (436, 447)}
GROUND_Y = 855.0                              # far fairway just below the tree line

def asc_xy(t):
    a0, a1, a2, b0, b1, b2, d = ASC_P
    tt = t - 123.0
    den = 1 + d * tt
    x, y = (a0 + a1 * tt + a2 * tt * tt) / den, (b0 + b1 * tt + b2 * tt * tt) / den
    # blend the first instants onto the measured address position
    w = np.clip((t - T_IMPACT) / 0.6, 0, 1)
    x0, y0 = BALL0
    return x0 + (x - x0) * w, y0 + (y - y0) * w

_i = np.array(list(DESC), float)
_px = np.polyfit(_i, [v[0] for v in DESC.values()], 1)
_py = np.polyfit(_i, [v[1] for v in DESC.values()], 2)
def desc_xy(t):
    return np.polyval(_px, t), np.polyval(_py, t)
# landing frame: where the descent reaches the ground line
_r = np.roots([_py[0], _py[1], _py[2] - GROUND_Y]); T_LAND = float(max(r.real for r in _r if abs(r.imag) < 1e-9))
T_EXIT, T_ENTER = 134.0, 160.0

# ---- drawing ----
SS = 2                                         # supersampling
GLOW = np.array([255, 38, 28], np.float32) / 255
CORE = np.array([255, 92, 64], np.float32) / 255
HOT = np.array([255, 214, 170], np.float32) / 255

def path_points(t, y_occ=1e9):
    """list of polylines [(x, y, width)] visible at source-frame time t.
    y_occ: the descent goes behind the golfer below this screen row."""
    lines = []
    if t > T_IMPACT:
        ts = np.linspace(T_IMPACT, min(t, T_EXIT), 160)
        x, y = asc_xy(ts)
        wdt = np.interp(ts, [T_IMPACT, 124, T_EXIT], [15, 10, 6.5])
        lines.append(np.stack([x, y, wdt], 1))
    if t > T_ENTER:
        ts = np.linspace(T_ENTER, min(t, T_LAND), 400)
        x, y = desc_xy(ts)
        wdt = np.interp(ts, [T_ENTER, T_LAND], [5.5, 4.5])
        keep = y < y_occ
        if keep.sum() > 1:
            lines.append(np.stack([x[keep], y[keep], wdt[keep]], 1))
    return lines

def head_point(t, y_occ=1e9):
    if T_IMPACT < t <= T_EXIT:
        x, y = asc_xy(t); return x, y, np.interp(t, [T_IMPACT, 124, T_EXIT], [15, 10, 6.5])
    if T_ENTER < t <= T_LAND:
        x, y = desc_xy(t)
        if y < y_occ - 3:
            return x, y, 5.0
    return None

def draw_tracer(img, t, alpha=1.0, y_occ=1e9):
    lines = path_points(t, y_occ)
    if not lines:
        return img
    allp = np.concatenate(lines)
    m = 60
    x0 = int(max(0, allp[:, 0].min() - m)); x1 = int(min(W, allp[:, 0].max() + m))
    y0 = int(max(0, allp[:, 1].min() - m)); y1 = int(min(H, allp[:, 1].max() + m))
    if x1 <= x0 or y1 <= y0:
        return img
    bw, bh = (x1 - x0) * SS, (y1 - y0) * SS
    core = np.zeros((bh, bw), np.float32); hot = np.zeros((bh, bw), np.float32)
    for pl in lines:
        for (xa, ya, wa), (xb, yb, wb) in zip(pl[:-1], pl[1:]):
            pa = (int(round((xa - x0) * SS * 16)), int(round((ya - y0) * SS * 16)))
            pb = (int(round((xb - x0) * SS * 16)), int(round((yb - y0) * SS * 16)))
            w = (wa + wb) / 2 * SS
            cv2.line(core, pa, pb, 1.0, max(1, int(round(w))), cv2.LINE_AA, shift=4)
            cv2.line(hot, pa, pb, 1.0, max(1, int(round(w * 0.5))), cv2.LINE_AA, shift=4)
    hp = head_point(t, y_occ)
    if hp is not None:
        hx, hy, hw = hp
        c = (int(round((hx - x0) * SS * 16)), int(round((hy - y0) * SS * 16)))
        cv2.circle(core, c, int(hw * 0.95 * SS * 16), 1.0, -1, cv2.LINE_AA, shift=4)
        cv2.circle(hot, c, int(hw * 0.55 * SS * 16), 1.0, -1, cv2.LINE_AA, shift=4)
    core = cv2.resize(core, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    hot = cv2.resize(hot, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    hot = cv2.GaussianBlur(hot, (0, 0), 1.6)
    glow = cv2.GaussianBlur(core, (0, 0), 10) * 1.3 + cv2.GaussianBlur(core, (0, 0), 3.5) * 0.7
    reg = img[y0:y1, x0:x1].astype(np.float32) / 255
    # glow (screen), then solid core, then hot centre
    g = np.clip(glow * alpha, 0, 1)[..., None] * GLOW
    reg = 1 - (1 - reg) * (1 - g)
    a = (core * alpha)[..., None]
    reg = reg * (1 - a * 0.92) + CORE * a * 0.92
    a = (hot * alpha)[..., None]
    reg = reg * (1 - a * 0.75) + HOT * a * 0.75
    img[y0:y1, x0:x1] = np.clip(reg * 255, 0, 255).astype(np.uint8)
    return img

PLATE_T = 3.0           # address: the sky above the golfer's finish position is clear here
class Occluder:
    """Finds where the descent line first meets the golfer (head/cap), comparing the frame
    with a clean plate of the sky taken at address; everything below is hidden."""
    def __init__(self, plate):
        self.plate = plate.astype(np.int16); self.y = None
    def __call__(self, img, t):
        if t < T_ENTER:
            return 1e9
        ts = np.linspace(T_ENTER, T_LAND, 600)
        xs, ys = desc_xy(ts)
        yo = 1e9
        for x, y in zip(xs, ys):
            if y < 380 or y > 690:
                continue
            xi, yi = int(round(x)), int(round(y))
            d = np.abs(img[yi - 2:yi + 3, xi - 2:xi + 3].astype(np.int16) - self.plate[yi - 2:yi + 3, xi - 2:xi + 3]).sum(2)
            if np.median(d) > 70:
                yo = y; break
        if yo > 1e8:
            yo = 690.0 if self.y is not None and self.y < 700 else 1e9
        self.y = yo if self.y is None or yo > 1e8 or self.y > 1e8 else 0.6 * self.y + 0.4 * yo
        return self.y

def look(img):
    """gentle polish of the tone-mapped HDR frame: a little contrast and colour."""
    x = img.astype(np.float32) / 255
    lum = x @ np.array([0.299, 0.587, 0.114], np.float32)
    x = lum[..., None] + (x - lum[..., None]) * 1.12
    x = 0.82 * x + 0.18 * (x * x * (3 - 2 * x))
    return np.clip(x * 255, 0, 255).astype(np.uint8)

def frames(start, end):
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(start), '-to', str(end), '-i', SRC, '-vf', TONEMAP,
           '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = int(round(start * FPS))
    while True:
        buf = p.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        yield n, np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
        n += 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--start', type=float, default=2.5)
    ap.add_argument('--end', type=float, default=8.6); ap.add_argument('--frames', default='')
    a = ap.parse_args()
    print(f'impact frame {T_IMPACT:.2f} ({T_IMPACT / FPS:.2f}s), landing frame {T_LAND:.1f} ({T_LAND / FPS:.2f}s), '
          f'flight {(T_LAND - T_IMPACT) / FPS:.2f}s')
    if a.frames:
        os.makedirs(a.out, exist_ok=True)
        want = {int(round(float(v) * FPS)) for v in a.frames.split(',')}
        occ = Occluder(look(next(frames(PLATE_T, PLATE_T + 0.05))[1]))
        for n, img in frames(min(want) / FPS, max(want) / FPS + 0.05):
            img = look(img); yo = occ(img, n)
            if n in want:
                out = draw_tracer(img, n, y_occ=yo)
                cv2.imwrite(os.path.join(a.out, f'{n:04d}.jpg'), cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
        return
    tmp = a.out + '.video.mp4'
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                            '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '17',
                            '-maxrate', '20M', '-bufsize', '40M', '-pix_fmt', 'yuv420p',
                            '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', tmp],
                           stdin=subprocess.PIPE)
    occ = Occluder(look(next(frames(PLATE_T, PLATE_T + 0.05))[1]))
    for n, img in frames(a.start, a.end):
        img = look(img)
        enc.stdin.write(draw_tracer(img, n, y_occ=occ(img, n)).tobytes())
    enc.stdin.close(); enc.wait()
    # original phone audio (AAC track), same window
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', tmp, '-ss', str(a.start), '-to', str(a.end), '-i', SRC,
                    '-map', '0:v', '-map', '1:a:1', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest',
                    '-movflags', '+faststart', a.out], check=True)
    os.remove(tmp)
    print('wrote', a.out)

if __name__ == '__main__':
    main()
