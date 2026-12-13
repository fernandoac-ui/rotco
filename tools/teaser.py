#!/usr/bin/env python3
"""Instagram Story teaser (1080x1920, 30 fps, ~11.5 s).

The IMG_9823 swing with the ball tracer recoloured to the cadii navy, a short teaser line
("Something's in the air."), a burn-to-cream transition and the cadii end card
(bird mascot + script wordmark + COMING SOON).

usage: teaser.py OUT_VIDEO.mp4            (video only; audio is mixed by mix_teaser.sh)
       teaser.py OUTDIR --frames 2.0,4.5   (stills at teaser times, for checking)
"""
import os, sys, argparse, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tracer as T

ROOT = T.ROOT
W, H, FPS = 1080, 1920, 30
SRC_START, SRC_END = 1.4, 8.2            # source window of IMG_9823 (s)
DUR = 11.5

# timeline (teaser seconds)
TXT1, TXT2 = 3.05, 3.45                  # teaser line, word groups in
BURN0, BURN1 = 6.0, 6.7                  # burn to cream
BIRD0, BIRD1 = 6.65, 7.45
WORD0, WORD1 = 7.25, 8.35                # wordmark write-on
SOON0, SOON1 = 8.45, 9.05

NAVY = np.array([1, 24, 63], np.float32) / 255          # sampled from the logo
NAVY_HI = np.array([46, 84, 150], np.float32) / 255      # satin highlight along the line centre
CREAM = np.array([245, 241, 232], np.float32) / 255

FONT_SERIF = os.path.join(ROOT, 'tools', 'fonts', 'CormorantGaramond-MediumItalic.ttf')
FONT_SANS = '/usr/share/fonts/opentype/inter/Inter-Medium.otf'
BIRD_PNG = os.path.join(ROOT, 'footage', 'brand', 'cadii_pajaro.png')
WORD_PNG = os.path.join(ROOT, 'footage', 'brand', 'cadii_wordmark.png')


def sstep(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)

def ease_out(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1)
    return 1 - (1 - x) ** 3


# ---------------- navy tracer ----------------
def draw_navy(img, n, y_occ=1e9, alpha=1.0):
    """img float RGB 0..1, n = source frame index. Navy core, satin centre, soft white halo
    so the dark line still separates from the dawn sky."""
    lines = T.path_points(n, y_occ)
    if not lines or alpha <= 0:
        return img
    allp = np.concatenate(lines)
    m, SS = 60, T.SS
    x0 = int(max(0, allp[:, 0].min() - m)); x1 = int(min(W, allp[:, 0].max() + m))
    y0 = int(max(0, allp[:, 1].min() - m)); y1 = int(min(H, allp[:, 1].max() + m))
    if x1 <= x0 or y1 <= y0:
        return img
    bw, bh = (x1 - x0) * SS, (y1 - y0) * SS
    core = np.zeros((bh, bw), np.float32); hot = np.zeros((bh, bw), np.float32)
    def P(x, y):
        return int(round((x - x0) * SS * 16)), int(round((y - y0) * SS * 16))
    for pl in lines:
        for (xa, ya, wa), (xb, yb, wb) in zip(pl[:-1], pl[1:]):
            w = (wa + wb) / 2 * SS * 0.85
            cv2.line(core, P(xa, ya), P(xb, yb), 1.0, max(1, int(round(w))), cv2.LINE_AA, shift=4)
            cv2.line(hot, P(xa, ya), P(xb, yb), 1.0, max(1, int(round(w * 0.38))), cv2.LINE_AA, shift=4)
    hp = T.head_point(n, y_occ)
    if hp is not None:
        hx, hy, hw = hp
        cv2.circle(core, P(hx, hy), int(hw * 0.85 * SS * 16), 1.0, -1, cv2.LINE_AA, shift=4)
        cv2.circle(hot, P(hx, hy), int(hw * 0.35 * SS * 16), 1.0, -1, cv2.LINE_AA, shift=4)
    core = cv2.resize(core, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    hot = cv2.GaussianBlur(cv2.resize(hot, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA), (0, 0), 1.2)
    halo = cv2.GaussianBlur(core, (0, 0), 7) * 0.55 + cv2.GaussianBlur(core, (0, 0), 2.2) * 0.45
    reg = img[y0:y1, x0:x1]
    g = np.clip(halo * 0.6 * alpha, 0, 1)[..., None]
    reg = 1 - (1 - reg) * (1 - g)                     # luminous edge (screen with white)
    a = (core * alpha)[..., None]
    reg = reg * (1 - a) + NAVY * a
    a = (hot * 0.6 * alpha)[..., None]
    reg = reg * (1 - a) + NAVY_HI * a
    img[y0:y1, x0:x1] = reg
    return img


# ---------------- sprites ----------------
def text_sprite(s, font, fill=(255, 255, 255), shadow=0.45, track=0.0):
    """RGBA float sprite (premultiplied) with a soft drop shadow; track = extra letter spacing (px)."""
    pad = 40
    if track:
        widths = [font.getlength(c) for c in s]
        tw = int(sum(widths) + track * (len(s) - 1))
    else:
        tw = int(font.getlength(s))
    asc, desc = font.getmetrics()
    im = Image.new('L', (tw + 2 * pad, asc + desc + 2 * pad), 0)
    d = ImageDraw.Draw(im)
    if track:
        x = pad
        for c, wc in zip(s, widths):
            d.text((x, pad), c, font=font, fill=255); x += wc + track
    else:
        d.text((pad, pad), s, font=font, fill=255)
    a = np.asarray(im, np.float32) / 255
    sh = cv2.GaussianBlur(np.roll(a, 3, 0), (0, 0), 6) * shadow if shadow else np.zeros_like(a)
    col = np.array(fill, np.float32) / 255
    rgba = np.zeros(a.shape + (4,), np.float32)
    rgba[..., :3] = col * a[..., None]            # premultiplied: text colour + black shadow
    rgba[..., 3] = a + sh * (1 - a)
    return rgba

def logo_sprite(path, width):
    """alpha of the logo (cropped, resized) filled with the exact navy -> premultiplied RGBA."""
    im = Image.open(path).convert('RGBA')
    a = np.asarray(im, np.float32)[..., 3] / 255
    ys, xs = np.where(a > 0.02)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h = int(round(a.shape[0] * width / a.shape[1]))
    a = cv2.resize(a, (width, h), interpolation=cv2.INTER_AREA)
    rgba = np.zeros(a.shape + (4,), np.float32)
    rgba[..., :3] = NAVY * a[..., None]; rgba[..., 3] = a
    return rgba

def over(dst, spr, cx, top, alpha=1.0, mask=None):
    """composite premultiplied sprite centred at x=cx, top edge at y=top (floats allowed)."""
    sh, sw = spr.shape[:2]
    x0 = cx - sw / 2
    xi, yi = int(np.floor(x0)), int(np.floor(top))
    fx, fy = x0 - xi, top - yi
    if fx or fy:
        M = np.float32([[1, 0, fx], [0, 1, fy]])
        spr = cv2.warpAffine(spr, M, (sw + 1, sh + 1), flags=cv2.INTER_LINEAR)
        if mask is not None:
            mask = cv2.warpAffine(mask, M, (sw + 1, sh + 1), flags=cv2.INTER_LINEAR)
        sh, sw = spr.shape[:2]
    a0, b0 = max(0, yi), min(H, yi + sh); c0, d0 = max(0, xi), min(W, xi + sw)
    if a0 >= b0 or c0 >= d0:
        return dst
    s = spr[a0 - yi:b0 - yi, c0 - xi:d0 - xi] * alpha
    if mask is not None:
        s = s * mask[a0 - yi:b0 - yi, c0 - xi:d0 - xi][..., None]
    dst[a0:b0, c0:d0] = dst[a0:b0, c0:d0] * (1 - s[..., 3:4]) + s[..., :3]
    return dst


class Assets:
    def __init__(self):
        f1 = ImageFont.truetype(FONT_SERIF, 100)
        self.l1 = text_sprite('Something’s', f1)
        self.l2 = text_sprite('in the air.', f1)
        self.bird = logo_sprite(BIRD_PNG, 500)
        self.word = logo_sprite(WORD_PNG, 600)
        fs = ImageFont.truetype(FONT_SANS, 38)
        self.soon = text_sprite('COMING SOON', fs, fill=tuple(int(v * 255) for v in NAVY), shadow=0, track=16)
        # bottom gradient for the teaser line
        y = np.arange(H, dtype=np.float32)
        self.grad = (np.clip((y - 1280) / (H - 1280), 0, 1) ** 1.3 * 0.55)[:, None, None]
        # wordmark write-on mask geometry
        self.wh, self.ww = self.word.shape[:2]
        yy, xx = np.mgrid[0:self.wh, 0:self.ww].astype(np.float32)
        self.word_xs = xx + (yy - self.wh / 2) * 0.35     # slanted like the script

    def word_mask(self, t):
        p = ease_out(WORD0, WORD1, t) * 0.85 + sstep(WORD0, WORD1, t) * 0.15
        edge = -90 + p * (self.ww + 220)
        return np.clip((edge - self.word_xs) / 70.0, 0, 1)


# ---------------- frame composition ----------------
BIRD_TOP, WORD_TOP, SOON_Y = 515, 1130, 1415

def card(A, t):
    img = np.empty((H, W, 3), np.float32); img[:] = CREAM
    pb = sstep(BIRD0, BIRD1, t)
    if pb > 0:
        over(img, A.bird, W / 2, BIRD_TOP + 36 * (1 - ease_out(BIRD0, BIRD1, t)), pb)
    if t > WORD0:
        over(img, A.word, W / 2, WORD_TOP, sstep(WORD0, WORD0 + 0.25, t), mask=A.word_mask(t))
    ps = sstep(SOON0, SOON1, t)
    if ps > 0:
        over(img, A.soon, W / 2, SOON_Y - 40 + 10 * (1 - ease_out(SOON0, SOON1, t)), ps * 0.9)
    # slow push-in for life
    z = 1 + 0.02 * np.clip((t - BURN1) / (DUR - BURN1), 0, 1)
    if z > 1:
        M = cv2.getRotationMatrix2D((W / 2, H * 0.48), 0, z)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return img

def video_frame(A, t, img):
    """img float RGB (graded, tracer drawn) at teaser time t."""
    pt = sstep(TXT1, TXT1 + 0.6, t) * (1 - sstep(BURN0, BURN0 + 0.4, t))
    if pt > 0:
        img = img * (1 - A.grad * pt)
        for spr, t0, top in ((A.l1, TXT1, 1455), (A.l2, TXT2, 1560)):
            a = sstep(t0, t0 + 0.6, t) * (1 - sstep(BURN0, BURN0 + 0.4, t))
            if a > 0:
                over(img, spr, W / 2, top + 16 * (1 - ease_out(t0, t0 + 0.8, t)), a)
    p = sstep(BURN0, BURN1, t)
    if p > 0:
        img = 1 - (1 - img) * (1 - 0.85 * p)
        s = 14 * p
        if s > 0.3:
            img = cv2.GaussianBlur(img, (0, 0), s)
        q = sstep(BURN0 + 0.25, BURN1, t)
        img = img * (1 - q) + CREAM * q
    if t >= BIRD0:
        c = card(A, t)
        q = sstep(BURN0 + 0.25, BURN1, t)
        img = img * (1 - q) + c * q if q < 1 else c
    return img

def line_alpha(t):
    return 1 - sstep(BIRD0 - 0.05, BIRD0 + 0.55, t)

def render(out, want=None):
    A = Assets()
    occ = T.Occluder(T.look(next(T.frames(T.PLATE_T, T.PLATE_T + 0.05))[1]))
    nfr = int(round(DUR * FPS))
    enc = None
    if want is None:
        enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                                '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow',
                                '-crf', '17', '-maxrate', '16M', '-bufsize', '32M', '-pix_fmt', 'yuv420p',
                                '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', out],
                               stdin=subprocess.PIPE)
    src = T.frames(SRC_START, SRC_END)
    last = None
    for i in range(nfr):
        t = i / FPS
        if t < BURN1 + 0.05:
            try:
                n, raw = next(src)
            except StopIteration:
                n, raw = last
            last = (n, raw)
            g = T.look(raw)
            yo = occ(g, n)
            if want is not None and i not in want:
                continue
            img = video_frame(A, t, g.astype(np.float32) / 255)
            # the line outlives the scene: as the frame burns to cream the golfer fades, so the
            # descent is revealed down to the landing, then the line hands over to the bird
            rev = sstep(BURN0 + 0.1, BURN1, t)
            yo_eff = yo if yo > 1e8 else yo + rev * (T.GROUND_Y + 20 - yo)
            img = draw_navy(img, n, y_occ=yo_eff, alpha=line_alpha(t))
        else:
            if want is not None and i not in want:
                continue
            img = draw_navy(card(A, t), int(T.T_LAND) + 5, alpha=line_alpha(t))
        o = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
        if want is not None:
            cv2.imwrite(os.path.join(out, f't{t:05.2f}.jpg'), cv2.cvtColor(o, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            if i >= max(want):
                break
        else:
            enc.stdin.write(o.tobytes())
    if enc:
        enc.stdin.close(); enc.wait()
        print('wrote', out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--frames', default='')
    a = ap.parse_args()
    if a.frames:
        os.makedirs(a.out, exist_ok=True)
        render(a.out, {int(round(float(v) * FPS)) for v in a.frames.split(',')})
    else:
        render(a.out)

if __name__ == '__main__':
    main()
