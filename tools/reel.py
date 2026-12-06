#!/usr/bin/env python3
"""Tournament reel renderer: 1080x1920 @30fps, beat-synced edit with
AI upscaling (Real-ESRGAN general-x4v3 via onnxruntime), speed ramps,
punch-ins, whip pans, flashes, shake, chroma glitch, grade, grain, titles.

usage: reel.py OUT.mp4 [--preview] [--from T] [--to T] [--sheet SHEET.jpg]
"""
import sys, os, math, subprocess, json, argparse, time
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'footage', 'raw')
FONTS = os.path.join(ROOT, 'tools', 'fonts')
SR_MODEL = os.environ.get('SR_MODEL', '')
FPS = 30
W, H = 1080, 1920
DUR = 45.4

LIME = (212, 242, 59)
NAVY = (22, 34, 84)
WHITE = (255, 255, 255)

# ---------------------------------------------------------------- clips
def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=width,height,avg_frame_rate,nb_frames', '-of', 'json', path],
                         capture_output=True, text=True).stdout
    s = json.loads(out)['streams'][0]
    n, d = s['avg_frame_rate'].split('/')
    return int(s['width']), int(s['height']), float(n) / float(d)

CLIPS = {}
for name in ['Video_01.mp4', 'Video_03.mp4', 'Video_04.mp4', 'Video_05.mp4', 'Video_06.mp4',
             'Video_07.mp4', 'Video_08.mp4', 'Video_09.mp4', 'Video_10.mp4', 'Video_11.mp4',
             'Video_12.mp4', 'Clip_A.mov', 'Clip_B.mov']:
    key = name.split('.')[0]
    w, h, fps = probe(os.path.join(RAW, name))
    CLIPS[key] = dict(path=os.path.join(RAW, name), w=w, h=h, fps=fps)

# per-clip exposure gain / saturation tweak
CLIP_GRADE = {'Video_07': (1.10, 1.0), 'Video_05': (1.10, 1.0), 'Video_03': (1.04, 1.0),
              'Video_04': (1.04, 1.0), 'Video_06': (1.03, 1.0), 'Video_12': (1.03, 1.0),
              'Clip_B': (1.0, 1.05), 'Video_02': (1.0, 1.0)}

class FrameSource:
    """Decodes a frame-index range of a clip once and keeps it in memory."""
    def __init__(self):
        self.cache = {}
    def load(self, clip, n0, n1):
        c = CLIPS[clip]
        key = (clip, n0, n1)
        if key in self.cache:
            return
        # drop older ranges of other clips to bound memory
        if len(self.cache) > getattr(self, 'cap', 8):
            self.cache.pop(next(iter(self.cache)))
        cmd = ['ffmpeg', '-v', 'error', '-i', c['path'], '-vf', f"select='between(n\\,{n0}\\,{n1})'",
               '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
        raw = subprocess.run(cmd, capture_output=True).stdout
        arr = np.frombuffer(raw, np.uint8).reshape(-1, c['h'], c['w'], 3)
        self.cache[key] = arr
    def get(self, clip, n):
        for (c, n0, n1), arr in self.cache.items():
            if c == clip and n0 <= n <= n1:
                i = min(n - n0, len(arr) - 1)
                return arr[i]
        raise KeyError((clip, n))

FS = FrameSource()

# ---------------------------------------------------------------- easing
def ease_out_cubic(x): return 1 - (1 - x) ** 3
def ease_in_out(x): return x * x * (3 - 2 * x)
def ease_out_back(x, s=1.70158):
    x -= 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2
def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))

def interp(keys, u):
    """keys: number or list of (u, value); smoothstep between keys."""
    if not isinstance(keys, (list, tuple)):
        return keys
    if u <= keys[0][0]:
        return keys[0][1]
    for (u0, v0), (u1, v1) in zip(keys, keys[1:]):
        if u <= u1:
            x = (u - u0) / (u1 - u0) if u1 > u0 else 1
            return v0 + (v1 - v0) * ease_in_out(x)
    return keys[-1][1]

def interp_lin(keys, u):
    if u <= keys[0][0]:
        return keys[0][1]
    for (u0, v0), (u1, v1) in zip(keys, keys[1:]):
        if u <= u1:
            return v0 + (v1 - v0) * (u - u0) / (u1 - u0)
    return keys[-1][1]

# ---------------------------------------------------------------- edit
class Seg:
    def __init__(self, t0, t1, clip, src, cx=0.5, cy=0.5, zoom=1.0, kind='video', **kw):
        self.t0, self.t1, self.clip = t0, t1, clip
        self.src = src            # (s0, s1) linear, or list of (u, s) keyframes (time remap)
        self.cx, self.cy, self.zoom = cx, cy, zoom
        self.kind = kind
        self.kw = kw
    @property
    def dur(self): return self.t1 - self.t0
    def src_time(self, u):
        if isinstance(self.src, tuple):
            s0, s1 = self.src
            return s0 + (s1 - s0) * u / self.dur
        return remap(self.src, u)

def remap(keys, u):
    """monotone cubic (Fritsch-Carlson) through time-remap keyframes for smooth speed ramps."""
    xs = np.array([k[0] for k in keys], float); ys = np.array([k[1] for k in keys], float)
    if u <= xs[0]: return ys[0] + (u - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    if u >= xs[-1]: return ys[-1] + (u - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    d = np.diff(ys) / np.diff(xs)
    m = np.zeros_like(ys); m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(xs) - 1):
        m[i] = 0 if d[i - 1] * d[i] <= 0 else 2 / (1 / d[i - 1] + 1 / d[i])
    i = int(np.searchsorted(xs, u) - 1)
    h = xs[i + 1] - xs[i]; t = (u - xs[i]) / h
    h00 = 2 * t**3 - 3 * t**2 + 1; h10 = t**3 - 2 * t**2 + t; h01 = -2 * t**3 + 3 * t**2; h11 = t**3 - t**2
    return h00 * ys[i] + h10 * h * m[i] + h01 * ys[i + 1] + h11 * h * m[i + 1]

SEGS = [
    # ---- INTRO / build (0-8)
    Seg(0.0, 2.0, 'Video_03', (0.0, 6.0), cx=[(0, 0.40), (2, 0.47)], zoom=[(0, 1.0), (2, 1.12)]),
    Seg(2.0, 4.0, 'Video_08', (0.5, 6.5), cx=0.5, zoom=[(0, 1.05), (2, 1.0)]),
    Seg(4.0, 5.0, 'Video_09', (0.5, 2.5), cx=0.45, zoom=1.05),
    Seg(5.0, 6.0, 'Video_11', (6.3, 7.8), cx=[(0, 0.55), (1, 0.5)], zoom=1.0),
    Seg(6.0, 8.0, 'Clip_A', [(0, 0.05), (1.0, 0.98), (2.0, 1.42)], zoom=[(0, 1.0), (2, 1.22)], cy=0.62),
    # ---- DROP A (8-22)
    Seg(8.0, 9.0, 'Clip_A', [(0, 1.42), (1.0, 2.30)], zoom=[(0, 1.22), (1, 1.05)], cy=0.6),
    Seg(9.0, 10.5, 'Video_08', (7.8, 10.8), cx=0.55),
    Seg(10.5, 11.5, 'Video_04', (0.0, 1.5), cx=0.45),
    Seg(11.5, 12.5, 'Video_03', (5.6, 7.2), cx=[(0, 0.5), (1, 0.58)]),
    Seg(12.5, 14.0, 'Video_01', (2.0, 3.5), zoom=[(0, 1.0), (1.5, 1.12)], cy=0.55),
    Seg(14.0, 15.0, 'Video_10', (0.5, 2.5), cx=0.5),
    Seg(15.0, 16.0, 'Video_09', (3.0, 5.0), cx=0.56, zoom=1.05),
    Seg(16.0, 18.0, 'Video_12', (6.0, 12.0), cx=[(0, 0.55), (2, 0.5)]),
    Seg(18.0, 20.0, 'Video_07', (3.0, 10.0), cx=[(0, 0.62), (1.2, 0.5)]),
    Seg(20.0, 22.0, 'Video_08', (10.4, 12.6), cx=0.48),
    # ---- breakdown (22-24)
    Seg(22.0, 24.0, 'Clip_B', (4.6, 6.6), cx=0.47, zoom=[(0, 1.0), (2, 1.3)]),
    # ---- DROP B (24-36)
    Seg(24.0, 26.0, 'Clip_B', (6.6, 8.6), cx=[(0, 0.52), (2, 0.6)], zoom=1.05),
    Seg(26.0, 28.0, 'Clip_B', (9.3, 11.3), cx=0.47, zoom=1.08),
    Seg(28.0, 29.0, 'Video_06', (0.0, 1.5), cx=0.5),
    Seg(29.0, 30.0, 'Video_05', (0.0, 1.0), cx=0.45),
    Seg(30.0, 31.0, 'Clip_B', (15.5, 16.5), cx=0.5),
    Seg(31.0, 32.0, 'Video_04', (1.2, 3.2), cx=0.5),
    Seg(32.0, 33.0, 'Clip_B', (12.0, 13.0), cx=0.38, zoom=1.05),
    Seg(33.0, 34.0, 'Clip_A', (15.2, 16.4), zoom=1.15, cx=0.35, cy=0.6),
    Seg(34.0, 36.0, 'Video_04', (4.0, 8.0), cx=0.55, zoom=[(0, 1.12), (2, 1.0)]),
    # ---- breakdown 2 (36-40)
    Seg(36.0, 38.0, 'Video_06', (4.0, 12.0), cx=0.5),
    Seg(38.0, 40.0, 'Video_05', (1.0, 9.3), cx=0.5),
    # ---- photo dump (40-42)
    Seg(40.0, 42.0, None, None, kind='photos', photos=[
        dict(t=40.0, clip='Video_08', s=9.0, cx=0.55, ang=-4, dx=-10, dy=-20),
        dict(t=40.5, clip='Clip_B', s=10.3, cx=0.45, ang=3, dx=20, dy=10),
        dict(t=41.0, clip='Video_04', s=0.7, cx=0.45, ang=-2, dx=-15, dy=25),
        dict(t=41.5, clip='Video_12', s=12.3, cx=0.48, ang=4, dx=10, dy=-10),
    ]),
    # ---- outro (42-45.4)
    Seg(42.0, 45.4, 'Video_10', (2.0, 10.0), cx=0.55, zoom=[(0, 1.1), (3.4, 1.0)]),
]

# global FX (times in reel seconds)
WHIPS = [(2.0, 'h'), (4.0, 'v'), (6.0, 'h'), (11.5, 'v'), (16.0, 'h'), (18.0, 'v'), (20.0, 'h'),
         (22.0, 'h'), (28.0, 'v'), (34.0, 'h'), (36.0, 'v'), (38.0, 'h'), (42.0, 'v')]
WHIP_W = 0.1
FLASHES = [(8.0, 0.2, 0.9), (24.0, 0.22, 0.9), (13.0, 0.12, 0.35), (40.0, 0.1, 0.8),
           (40.5, 0.1, 0.8), (41.0, 0.1, 0.8), (41.5, 0.1, 0.8), (42.0, 0.15, 0.5)]
SHAKES = [(8.0, 0.5, 26), (24.0, 0.6, 30), (13.0, 0.25, 10), (24.5, 0.3, 12), (25.0, 0.3, 12)]
PUNCHES = [(8.0, 0.3, 0.14), (24.0, 0.35, 0.16), (13.0, 0.2, 0.06), (9.0, 0.2, 0.06), (10.5, 0.2, 0.06),
           (12.0, 0.2, 0.05), (25.0, 0.2, 0.06), (26.0, 0.2, 0.07), (27.0, 0.2, 0.06),
           (29.0, 0.2, 0.06), (30.0, 0.2, 0.06), (31.0, 0.2, 0.05), (32.0, 0.2, 0.05), (33.0, 0.2, 0.06)]
CHROMA = [(8.0, 0.12, 12), (9.0, 0.07, 8), (10.5, 0.07, 8), (14.0, 0.07, 8), (15.0, 0.07, 8),
          (24.0, 0.12, 12), (29.0, 0.07, 8), (30.0, 0.07, 8), (31.0, 0.07, 8), (32.0, 0.07, 8),
          (33.0, 0.07, 8)]
FADE_OUT = (44.6, 45.4)

def env(events, t, shape='decay'):
    """sum of envelopes active at t; events: (t0, dur, amount)."""
    v = 0.0
    for e in events:
        t0, d, a = e[0], e[1], e[2]
        if t0 <= t < t0 + d:
            x = (t - t0) / d
            v += a * (1 - x) ** 2
    return v

# ---------------------------------------------------------------- upscaling
class Upscaler:
    def __init__(self, model):
        self.sess = None
        if model:
            import onnxruntime as ort
            so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count()
            self.sess = ort.InferenceSession(model, so, providers=['CPUExecutionProvider'])
    def __call__(self, img):
        """img uint8 RGB -> (upscaled float32 RGB 0..255, factor)"""
        if self.sess is None:
            return img, 1
        x = img.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        y = self.sess.run(None, {'input': x})[0][0].transpose(1, 2, 0)
        return np.clip(y * 255.0, 0, 255), 4

UP = None

SR_BLEND = float(os.environ.get('SR_BLEND', '0.6'))

def render_crop(frame, x0, y0, cw, ch, out_w=W, out_h=H, shake=(0, 0), mode='blend'):
    """crop rect (float, source px) -> out_w x out_h. With SR enabled, blends the AI-upscaled
    image with a classic Lanczos+unsharp upscale (SR_BLEND = SR weight) so faces stay natural."""
    if mode == 'blend' and UP.sess is not None and SR_BLEND < 1.0:
        sr = render_crop(frame, x0, y0, cw, ch, out_w, out_h, shake, mode='sr')
        lz = render_crop(frame, x0, y0, cw, ch, out_w, out_h, shake, mode='lz')
        return sr * SR_BLEND + lz * (1 - SR_BLEND)
    sh, sw = frame.shape[:2]
    pad = 4
    bx0 = int(max(0, math.floor(x0) - pad)); by0 = int(max(0, math.floor(y0) - pad))
    bx1 = int(min(sw, math.ceil(x0 + cw) + pad)); by1 = int(min(sh, math.ceil(y0 + ch) + pad))
    patch = frame[by0:by1, bx0:bx1]
    up, f = (patch, 1) if mode == 'lz' else UP(patch)
    up = up.astype(np.float32)
    # affine: out (X,Y) -> patch-upscaled coords
    sx = cw * f / out_w; sy = ch * f / out_h
    ox = (x0 - bx0) * f + shake[0] * sx; oy = (y0 - by0) * f + shake[1] * sy
    M = np.array([[sx, 0, ox + 0.5 * sx - 0.5], [0, sy, oy + 0.5 * sy - 0.5]], np.float32)
    interp_flag = cv2.INTER_AREA if f > 1 else cv2.INTER_LANCZOS4
    if f > 1 and (sx > 1.0 or sy > 1.0):
        # downscale-ish: pre-resize to target-ish size with INTER_AREA for quality
        tw = int(round((bx1 - bx0) * f / sx)); th = int(round((by1 - by0) * f / sy))
        small = cv2.resize(up, (tw, th), interpolation=cv2.INTER_AREA)
        M2 = np.array([[1, 0, ox / sx], [0, 1, oy / sy]], np.float32)
        out = cv2.warpAffine(small, M2, (out_w, out_h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT)
    else:
        out = cv2.warpAffine(up, M, (out_w, out_h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT)
    if f == 1:
        # mild unsharp to counter upscale softness
        blur = cv2.GaussianBlur(out, (0, 0), 2.0)
        out = cv2.addWeighted(out, 1.5, blur, -0.5, 0)
    return out

def src_frame(clip, s, speed):
    c = CLIPS[clip]
    fpos = max(0.0, s * c['fps'])
    n = int(math.floor(fpos)); fr = fpos - n
    a = FS.get(clip, n).astype(np.float32)
    if speed < 0.95 and fr > 0.05:
        try:
            b = FS.get(clip, n + 1).astype(np.float32)
            return a * (1 - fr) + b * fr
        except KeyError:
            return a
    if fr > 0.5:
        try:
            return FS.get(clip, n + 1).astype(np.float32)
        except KeyError:
            pass
    return a

def crop_rect(clip, cx, cy, zoom, aspect=W / H):
    c = CLIPS[clip]
    sw, sh = c['w'], c['h']
    ch = sh / zoom; cw = ch * aspect
    if cw > sw:  # source narrower than 9:16 -> fit width
        cw = sw / zoom * min(1.0, 1.0); cw = min(cw, sw); ch = cw / aspect
    x0 = clamp(cx * sw - cw / 2, 0, sw - cw); y0 = clamp(cy * sh - ch / 2, 0, sh - ch)
    return x0, y0, cw, ch

# ---------------------------------------------------------------- grade
def build_lut():
    x = np.arange(256) / 255.0
    s = x * x * (3 - 2 * x)
    base = 0.72 * x + 0.28 * s                      # gentle S-curve
    base = np.clip((base - 0.015) / 0.985, 0, 1)   # tiny black lift removal
    r = np.clip(base + 0.025 * np.sin(np.pi * x) * x, 0, 1)        # warm highs
    g = base
    b = np.clip(base + 0.03 * (1 - x) ** 2 * x * 4 - 0.02 * x * x, 0, 1)  # teal-ish shadows
    return [(np.clip(c, 0, 1) * 255).astype(np.uint8) for c in (r, g, b)]
LUT = build_lut()
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = 1 - 0.28 * np.clip(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2, 0, 1) ** 1.5
VIG = VIG[..., None].astype(np.float32)
del yy, xx
rng = np.random.default_rng(7)
GRAIN = [cv2.resize(rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32), (W, H),
                    interpolation=cv2.INTER_LINEAR)[..., None] for _ in range(8)]

def grade(img, clip, n):
    gain, sat = CLIP_GRADE.get(clip, (1.0, 1.0))
    img = img * gain
    lum = img @ np.array([0.299, 0.587, 0.114], np.float32)
    img = lum[..., None] + (img - lum[..., None]) * (1.18 * sat)
    img = np.clip(img, 0, 255).astype(np.uint8)
    r, g, b = cv2.split(img)
    img = cv2.merge([cv2.LUT(r, LUT[0]), cv2.LUT(g, LUT[1]), cv2.LUT(b, LUT[2])]).astype(np.float32)
    img *= VIG
    img += GRAIN[n % 8] * 3.5
    return img

# ---------------------------------------------------------------- text
def font(name, size):
    p = {'anton': os.path.join(FONTS, 'Anton-Regular.ttf'),
         'inter': '/usr/share/fonts/opentype/inter/InterDisplay-BlackItalic.otf'}[name]
    return ImageFont.truetype(p, size)

def render_big(text, size, fill=WHITE, shadow=NAVY, shear=-0.14):
    f = font('anton', size)
    l, t, r, b = f.getbbox(text)
    pad = int(size * 0.35)
    w, h = r - l + pad * 2, b - t + pad * 2
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    sh = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((pad - l + size * 0.05, pad - t + size * 0.06), text, font=f, fill=shadow + (255,))
    soft = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(soft).text((pad - l, pad - t + size * 0.04), text, font=f, fill=(0, 0, 0, 150))
    soft = soft.filter(ImageFilter.GaussianBlur(size * 0.08))
    im = Image.alpha_composite(im, soft); im = Image.alpha_composite(im, sh)
    ImageDraw.Draw(im).text((pad - l, pad - t), text, font=f, fill=fill + (255,))
    a = np.array(im).astype(np.float32)
    M = np.array([[1, shear, -shear * h / 2], [0, 1, 0]], np.float32)
    a = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_CUBIC)
    return a

def render_chip(text, size, fill=LIME, ink=NAVY, slant=0.22):
    f = font('inter', size)
    l, t, r, b = f.getbbox(text)
    px, py = int(size * 0.55), int(size * 0.28)
    tw, th = r - l, b - t
    w, h = tw + px * 2 + int(th * slant) + 8, th + py * 2 + 8
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    k = (th + py * 2) * slant
    d.polygon([(4 + k, 4), (w - 4, 4), (w - 4 - k, h - 4), (4, h - 4)], fill=fill + (255,))
    d.text(((w - tw) / 2 - l, (h - th) / 2 - t), text, font=f, fill=ink + (255,))
    return np.array(im).astype(np.float32)

def composite(img, layer, cx, cy, scale=1.0, alpha=1.0, rot=0.0, wipe=1.0):
    if alpha <= 0.01 or scale <= 0.01:
        return img
    lh, lw = layer.shape[:2]
    if wipe < 1.0:
        layer = layer.copy(); cut = int(lw * clamp(wipe)); layer[:, cut:, 3] = 0
    M = cv2.getRotationMatrix2D((lw / 2, lh / 2), rot, scale)
    M[0, 2] += cx - lw / 2; M[1, 2] += cy - lh / 2
    # restrict to bounding box for speed
    bw, bh = int(lw * scale * 1.3) + 4, int(lh * scale * 1.3) + 4
    x0 = int(max(0, cx - bw / 2)); y0 = int(max(0, cy - bh / 2))
    x1 = int(min(W, cx + bw / 2)); y1 = int(min(H, cy + bh / 2))
    if x1 <= x0 or y1 <= y0:
        return img
    M[0, 2] -= x0; M[1, 2] -= y0
    warped = cv2.warpAffine(layer, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    a = warped[..., 3:4] / 255.0 * alpha
    reg = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = reg * (1 - a) + warped[..., :3] * a
    return img

class Title:
    def __init__(self, layer, t0, t1, cx, cy, anim='pop', pulse=None, rot=0.0):
        self.layer, self.t0, self.t1, self.cx, self.cy = layer, t0, t1, cx, cy
        self.anim, self.pulse, self.rot = anim, pulse or [], rot
    def draw(self, img, t, shake):
        if not (self.t0 <= t < self.t1):
            return img
        u = t - self.t0; out = self.t1 - t
        scale, alpha, wipe, dy = 1.0, 1.0, 1.0, 0.0
        if self.anim == 'pop':
            x = clamp(u / 0.22); scale = 0.55 + 0.45 * ease_out_back(x, 2.2); alpha = clamp(u / 0.06)
        elif self.anim == 'wipe':
            x = clamp(u / 0.2); wipe = ease_out_cubic(x); alpha = clamp(u / 0.05)
        elif self.anim == 'slam':
            x = clamp(u / 0.14); scale = 1.9 - 0.9 * ease_out_cubic(x); alpha = clamp(u / 0.05)
        elif self.anim == 'rise':
            x = clamp(u / 0.3); dy = 70 * (1 - ease_out_cubic(x)); alpha = clamp(u / 0.2)
        for pt in self.pulse:
            if pt <= t < pt + 0.2:
                scale *= 1 + 0.08 * (1 - (t - pt) / 0.2) ** 2
        if out < 0.14:
            x = 1 - out / 0.14; alpha *= 1 - x; scale *= 1 + 0.12 * x
        return composite(img, self.layer, self.cx + shake[0] * 0.5, self.cy + dy + shake[1] * 0.5,
                         scale, alpha, self.rot, wipe)

TITLES = []
def build_titles():
    TITLES.clear()
    TITLES.append(Title(render_chip('DÍA DE', 64), 0.2, 3.75, W / 2, 655, 'wipe', rot=4))
    TITLES.append(Title(render_big('TORNEO', 300), 0.45, 3.75, W / 2, 900, 'pop', pulse=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5]))
    TITLES.append(Title(render_chip('PURA', 64), 16.25, 17.9, W / 2, 690, 'wipe', rot=4))
    TITLES.append(Title(render_big('BUENA VIBRA', 210), 16.5, 17.9, W / 2, 900, 'pop', pulse=[17.0, 17.5]))
    TITLES.append(Title(render_big('¿ENTRA...?', 200), 22.2, 23.96, W / 2, 860, 'pop', pulse=[22.5, 23.0, 23.5, 23.75]))
    TITLES.append(Title(render_big('¡ADENTRO!', 250, fill=LIME), 24.0, 25.9, W / 2, 880, 'slam'))
    TITLES.append(Title(render_big('NOS VEMOS', 230), 42.2, 45.2, W / 2, 860, 'pop'))
    TITLES.append(Title(render_chip('EN EL PRÓXIMO TORNEO', 54), 42.55, 45.2, W / 2, 1060, 'wipe', rot=4))

# ---------------------------------------------------------------- frame render
def seg_at(t):
    for s in SEGS:
        if s.t0 <= t < s.t1:
            return s
    return SEGS[-1]

def preload(seg, margin=0.25):
    if seg.kind == 'photos':
        for p in seg.kw['photos']:
            c = CLIPS[p['clip']]; n = int(p['s'] * c['fps'])
            FS.load(p['clip'], n, n + 1)
        return
    c = CLIPS[seg.clip]
    ss = [seg.src_time(u) for u in np.linspace(-margin, seg.dur + margin, 50)]
    n0 = max(0, int(min(ss) * c['fps']) - 2); n1 = int(max(ss) * c['fps']) + 3
    FS.load(seg.clip, n0, n1)

def base_frame(t, extra_shake=(0, 0)):
    seg = seg_at(t)
    u = t - seg.t0
    if seg.kind == 'photos':
        return photo_frame(seg, t), None
    s = seg.src_time(u)
    ds = (seg.src_time(u + 0.01) - seg.src_time(u - 0.01)) / 0.02
    speed = ds * CLIPS[seg.clip]['fps'] / FPS     # source frames per output frame
    frame = src_frame(seg.clip, s, speed)
    zoom = interp(seg.zoom, u) * (1 + env(PUNCHES, t))
    cx, cy = interp(seg.cx, u), interp(seg.cy, u)
    x0, y0, cw, ch = crop_rect(seg.clip, cx, cy, zoom)
    img = render_crop(frame, x0, y0, cw, ch, shake=extra_shake)
    return img, seg.clip

PHOTO_CACHE = {}
def photo_frame(seg, t):
    photos = [p for p in seg.kw['photos'] if p['t'] <= t]
    top = photos[-1]
    key = ('bg', top['t'])
    if key not in PHOTO_CACHE:
        fr = src_frame(top['clip'], top['s'], 1.0)
        x0, y0, cw, ch = crop_rect(top['clip'], top['cx'], 0.5, 1.0)
        bg = render_crop(fr, x0, y0, cw, ch)
        bg = cv2.GaussianBlur(cv2.resize(bg, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 6)
        PHOTO_CACHE[key] = cv2.resize(bg, (W, H), interpolation=cv2.INTER_LINEAR) * 0.55
    img = PHOTO_CACHE[key].copy()
    for p in photos:
        pk = ('ph', p['t'])
        if pk not in PHOTO_CACHE:
            fr = src_frame(p['clip'], p['s'], 1.0)
            pw, ph = 900, 1125          # 4:5 photo
            x0, y0, cw, ch = crop_rect(p['clip'], p['cx'], 0.5, 1.0, aspect=pw / ph)
            pic = render_crop(fr, x0, y0, cw, ch, out_w=pw, out_h=ph)
            pic = grade_photo(pic)
            b = 26
            card = np.full((ph + b * 2 + 70, pw + b * 2, 4), 255, np.float32)
            card[b:b + ph, b:b + pw, :3] = pic
            # soft shadow layer
            shadow = np.zeros((card.shape[0] + 80, card.shape[1] + 80, 4), np.float32)
            shadow[40:-40, 40:-40, 3] = 150
            shadow[..., 3] = cv2.GaussianBlur(shadow[..., 3], (0, 0), 18)
            shadow[52:52 + card.shape[0], 40:40 + card.shape[1]] = np.where(
                card[..., 3:4] > 0, card, shadow[52:52 + card.shape[0], 40:40 + card.shape[1]])
            PHOTO_CACHE[pk] = shadow
        layer = PHOTO_CACHE[pk]
        u = t - p['t']
        sc = 0.9 * (1 + 0.18 * (1 - ease_out_cubic(clamp(u / 0.12))))
        img = composite(img, layer, W / 2 + p['dx'], H / 2 - 60 + p['dy'], sc, 1.0, p['ang'])
    return img

def grade_photo(pic):
    return pic  # graded with the full frame later

def whip_amount(t):
    for T, d in WHIPS:
        if abs(t - T) < WHIP_W + 1e-6:
            x = 1 - abs(t - T) / WHIP_W
            sign = -1 if t < T else 1
            return x, d, sign
    return 0, None, 0

def motion_blur(img, length, direction):
    length = int(length) | 1
    if length < 3:
        return img
    if direction == 'h':
        k = np.ones((1, length), np.float32) / length
    else:
        k = np.ones((length, 1), np.float32) / length
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)

def shake_at(t, n):
    a = env(SHAKES, t)
    if a <= 0:
        return (0.0, 0.0)
    r = np.random.default_rng(n)
    return tuple(r.uniform(-1, 1, 2) * a)

def render_frame(n):
    t = n / FPS
    sh = shake_at(t, n)
    img, clip = base_frame(t, sh)
    # whip pan
    x, d, sign = whip_amount(t)
    if x > 0:
        off = sign * (x ** 2) * (W if d == 'h' else H) * 0.35
        M = np.float32([[1, 0, off if d == 'h' else 0], [0, 1, off if d == 'v' else 0]])
        img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        img = motion_blur(img, 8 + 220 * x ** 1.5, d)
    img = np.clip(img, 0, 255)
    img = grade(img, clip, n)
    # chroma split
    c = env(CHROMA, t)
    if c > 0.5:
        k = int(c)
        r = np.roll(img[..., 0], k, axis=1); b = np.roll(img[..., 2], -k, axis=1)
        img = np.dstack([r, img[..., 1], b])
    for ti in TITLES:
        img = ti.draw(img, t, sh)
    f = env(FLASHES, t)
    if f > 0:
        img = img * (1 - f) + 255 * f
    if t >= FADE_OUT[0]:
        img *= 1 - clamp((t - FADE_OUT[0]) / (FADE_OUT[1] - FADE_OUT[0]))
    return np.clip(img, 0, 255).astype(np.uint8)

# ---------------------------------------------------------------- main
def main():
    global UP
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--preview', action='store_true')
    ap.add_argument('--model', default=SR_MODEL)
    ap.add_argument('--from', dest='t_from', type=float, default=0)
    ap.add_argument('--to', dest='t_to', type=float, default=DUR)
    ap.add_argument('--frames', type=str, default='', help='comma list of times to dump as jpg into OUT dir')
    a = ap.parse_args()
    UP = Upscaler(None if a.preview else a.model)
    build_titles()
    if a.frames:
        os.makedirs(a.out, exist_ok=True)
        for tt in [float(x) for x in a.frames.split(',')]:
            n = int(round(tt * FPS)); preload(seg_at(n / FPS))
            cv2.imwrite(os.path.join(a.out, f'{tt:06.2f}.jpg'), cv2.cvtColor(render_frame(n), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        return
    n0, n1 = int(round(a.t_from * FPS)), int(round(a.t_to * FPS))
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                            '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow' if not a.preview else 'veryfast',
                            '-crf', '19' if not a.preview else '23', '-maxrate', '14M', '-bufsize', '28M', '-profile:v', 'high', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                            a.out], stdin=subprocess.PIPE)
    cur = None; t_start = time.time()
    for n in range(n0, n1):
        seg = seg_at(n / FPS)
        if seg is not cur:
            preload(seg); cur = seg
        enc.stdin.write(render_frame(n).tobytes())
        if n % 30 == 0:
            el = time.time() - t_start; done = n - n0 + 1
            print(f'frame {n}/{n1} t={n / FPS:.1f}s  {el / done:.2f}s/frame  eta {(n1 - n) * el / done / 60:.1f}min',
                  flush=True)
    enc.stdin.close(); enc.wait()
    print('done', a.out, f'{(time.time() - t_start) / 60:.1f} min')

if __name__ == '__main__':
    main()
