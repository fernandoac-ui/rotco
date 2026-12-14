#!/usr/bin/env python3
"""Putt tracer for IMG_6779.mov (practice green, hand-held iPhone, HLG HDR, 30 fps).

The putt rolls away from the camera (double break) towards a far flag. The tracer is a navy
line painted on the green behind the ball:
  1. analysis (cached in build/putt_cache.pkl):
     - yellow-ball candidates per frame: min(R,G) - B > 120 (the ball has almost no blue;
       the sunlit grass sits around 70-90),
     - camera motion: each frame registered to frame 130 with a homography of the ground
       plane (features on the green only, golfer masked out; LK + RANSAC, chained estimate
       refined directly against the reference -> static balls stay within ~1 px),
     - ball track in reference coordinates with a constant-velocity gate; the two balls
       already resting near the far flag are excluded.
  2. render: the smoothed path (reference coords) up to the current frame is mapped into
     each frame, tapered with perspective (ball diameter = 0.081 * (y - 877)), and
     painted only where the pixel is grass, so the putter, the shaft, the shoes and the
     ball itself stay in front of the line.

usage: putt_tracer.py OUT.mp4 [--start 2.4] [--end 9.1] | OUTDIR --frames 4.6,6.0
"""
import os, sys, argparse, subprocess, pickle
import numpy as np, cv2
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'footage', 'raw', 'IMG_6779.mov')
CACHE = os.path.join(ROOT, 'build', 'putt_cache.pkl')
W, H, FPS = 1080, 1920, 30
TONEMAP = ('zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,'
           'zscale=t=bt709:m=bt709:r=tv,format=rgb24')
REF = 130                      # reference frame (the last one before impact)
ADDRESS_GUESS = (730.0, 1340.0)
STATIC_BALLS = [(611.0, 966.0), (522.0, 969.5)]     # resting near the far flag (reference coords)
D_K, D_Y0 = 0.0808, 877.0      # apparent ball diameter = D_K * (y - D_Y0), reference coords
WIDTH = 0.38                   # line width as a fraction of the ball diameter

NAVY = np.array([1, 24, 63], np.float32) / 255
NAVY_HI = np.array([46, 84, 150], np.float32) / 255


def frames(start=0.0, end=None):
    cmd = ['ffmpeg', '-v', 'error', '-ss', str(start)] + (['-to', str(end)] if end else []) + \
          ['-i', SRC, '-vf', TONEMAP, '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = int(round(start * FPS))
    while True:
        buf = p.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        yield n, np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
        n += 1
    p.stdout.close(); p.wait()

def tr(Hm, x, y):
    v = Hm @ np.array([x, y, 1.0]); return v[:2] / v[2]


# ---------------- analysis ----------------
def ball_candidates(f):
    r, g, b = [f[..., k].astype(np.int16) for k in range(3)]
    Y = np.minimum(r, g) - b
    k, lab, stats, _ = cv2.connectedComponentsWithStats((Y > 120).astype(np.uint8), 8)
    out = []
    for j in range(1, k):
        x, y, w, h, a = stats[j]
        if a < 3 or w > 60 or h > 60:
            continue
        sub = Y[y:y + h, x:x + w] * (lab[y:y + h, x:x + w] == j)
        wgt = np.clip(sub - 100, 0, None).astype(np.float64)
        yy, xx = np.mgrid[y:y + h, x:x + w]
        out.append(((xx * wgt).sum() / wgt.sum(), (yy * wgt).sum() / wgt.sum(), int(a), int(w), int(h)))
    return out

def register(G):
    """homographies frame -> REF (full-res coords) of the ground plane."""
    N = len(G); S = 2.0
    Sm = np.diag([S, S, 1.0]); Si = np.linalg.inv(Sm)
    def lk_h(a, b, mask=None, thr=1.0):
        pts = cv2.goodFeaturesToTrack(b, 1500, 0.003, 6, mask=mask, blockSize=5)
        p0, st, _ = cv2.calcOpticalFlowPyrLK(b, a, pts, None, winSize=(21, 21), maxLevel=4)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=4)
        ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pb - pts, axis=2)[:, 0] < 0.5)
        return cv2.findHomography(pts[ok], p0[ok], cv2.RANSAC, thr, maxIters=5000, confidence=0.999)[0]
    # 1) chained estimate
    step = [np.eye(3)] + [lk_h(G[i - 1], G[i]) for i in range(1, N)]      # i -> i-1
    C = [None] * N; C[REF] = np.eye(3)
    for i in range(REF + 1, N): C[i] = C[i - 1] @ step[i]
    for i in range(REF - 1, -1, -1): C[i] = C[i + 1] @ np.linalg.inv(step[i + 1])
    # 2) refine each frame directly against the reference, ground features only
    ref = G[REF]
    mask = np.zeros_like(ref); mask[470:, :] = 255; mask[:760, :235] = 0
    out = []
    for n in range(N):
        wn = cv2.warpPerspective(G[n], C[n], (540, 960))
        valid = cv2.warpPerspective(np.full_like(G[n], 255), C[n], (540, 960))
        m = cv2.bitwise_and(mask, cv2.erode(valid, np.ones((9, 9), np.uint8)))
        pts = cv2.goodFeaturesToTrack(ref, 1500, 0.003, 6, mask=m, blockSize=5)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(ref, wn, pts, None, winSize=(25, 25), maxLevel=3)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(wn, ref, p1, None, winSize=(25, 25), maxLevel=3)
        ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pb - pts, axis=2)[:, 0] < 0.3)
        R = cv2.findHomography(p1[ok], pts[ok], cv2.RANSAC, 0.8, maxIters=5000, confidence=0.999)[0]
        out.append(Sm @ (R @ C[n]) @ Si)
    return out

def track_ball(CF, cands):
    N = len(CF)
    def cref(n):
        res = []
        for a, b, ar, w, h in cands[n]:
            p = tr(CF[n], a, b)
            if any(np.hypot(*(p - np.array(s))) < 6 for s in STATIC_BALLS):
                continue
            res.append((p, ar))
        return res
    addr = []
    for n in range(REF - 30, REF + 1):
        cs = [q for q in cref(n) if np.hypot(*(q[0] - np.array(ADDRESS_GUESS))) < 60 and q[1] > 200]
        if cs:
            addr.append(max(cs, key=lambda q: q[1])[0])
    P0 = np.median(addr, 0)
    trk = {REF: P0}; last = P0; v = np.zeros(2); miss = 0
    for n in range(REF + 1, N):
        pred = last + v * (miss + 1)
        r = 10 + 1.5 * np.linalg.norm(v) * (miss + 1)
        cs = [q for q in cref(n) if np.hypot(*(q[0] - pred)) < r]
        if cs:
            p = min(cs, key=lambda q: np.hypot(*(q[0] - pred)))[0]
            vn = (p - last) / (miss + 1)
            v = vn if n < REF + 4 else 0.6 * v + 0.4 * vn
            last = p; miss = 0; trk[n] = p
        else:
            miss += 1
            if miss > 12:
                break
    return trk

def analyse():
    if os.path.exists(CACHE):
        return pickle.load(open(CACHE, 'rb'))
    G, cands = [], []
    for n, f in frames():
        G.append(cv2.cvtColor(cv2.resize(f, (540, 960), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY))
        cands.append(ball_candidates(f))
    CF = register(G)
    trk = track_ball(CF, cands)
    data = {'H': CF, 'track': trk}
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    pickle.dump(data, open(CACHE, 'wb'))
    return data


# ---------------- path ----------------
class Path:
    """smoothed ball path in reference coordinates, sampled at fractional frame times."""
    def __init__(self, trk):
        ks = sorted(trk); n0, n1 = ks[0], ks[-1]
        t = np.arange(n0 + 1, n1 + 1)
        xs = np.interp(t, ks, [trk[k][0] for k in ks]); ys = np.interp(t, ks, [trk[k][1] for k in ks])
        xs = savgol_filter(xs, 9, 2, mode='interp'); ys = savgol_filter(ys, 9, 2, mode='interp')
        self.t = np.r_[n0, t].astype(float); self.x = np.r_[trk[n0][0], xs]; self.y = np.r_[trk[n0][1], ys]
        self.n0, self.n1 = n0, n1
    def upto(self, n, per=6):
        """dense polyline from the address to the ball position at frame n."""
        if n <= self.n0:
            return None
        n = min(n, self.n1)
        ts = np.linspace(self.n0, n, max(2, int((n - self.n0) * per)))
        return np.stack([np.interp(ts, self.t, self.x), np.interp(ts, self.t, self.y)], 1)


# ---------------- drawing ----------------
def grass_matte(f):
    """1 where the pixel is grass (line visible), 0 on the putter, shaft, shoes, ball."""
    x = f.astype(np.float32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
    s = hsv[..., 1].astype(np.float32)
    gr = np.clip((g / (r + 1) - 1.06) / 0.05, 0, 1) * np.clip((s - 70) / 40, 0, 1)
    gr *= (np.minimum(r, g) - b < 125)
    gr = cv2.erode(gr, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(gr, (0, 0), 1.0)

def draw_line(img, f, poly_ref, Hinv, matte=None):
    """img float RGB 0..1. poly_ref: Nx2 reference coords -> drawn in this frame, tapered."""
    if poly_ref is None or len(poly_ref) < 2:
        return img
    pts = np.array([tr(Hinv, x, y) for x, y in poly_ref])
    wd = np.maximum(1.6, WIDTH * D_K * (poly_ref[:, 1] - D_Y0))
    # the line starts under the ball at address: ease its width in over the first ~ball radius
    m, SS = 50, 2
    x0 = int(max(0, pts[:, 0].min() - m)); x1 = int(min(W, pts[:, 0].max() + m))
    y0 = int(max(0, pts[:, 1].min() - m)); y1 = int(min(H, pts[:, 1].max() + m))
    if x1 <= x0 or y1 <= y0:
        return img
    core = np.zeros(((y1 - y0) * SS, (x1 - x0) * SS), np.float32); hot = np.zeros_like(core)
    def P(p):
        return int(round((p[0] - x0) * SS * 16)), int(round((p[1] - y0) * SS * 16))
    for a, b_, wa, wb in zip(pts[:-1], pts[1:], wd[:-1], wd[1:]):
        w = (wa + wb) / 2 * SS
        cv2.line(core, P(a), P(b_), 1.0, max(1, int(round(w))), cv2.LINE_AA, shift=4)
        cv2.line(hot, P(a), P(b_), 1.0, max(1, int(round(w * 0.36))), cv2.LINE_AA, shift=4)
    core = cv2.resize(core, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    hot = cv2.GaussianBlur(cv2.resize(hot, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA), (0, 0), 1.0)
    halo = cv2.GaussianBlur(core, (0, 0), 5) * 0.5 + cv2.GaussianBlur(core, (0, 0), 1.8) * 0.5
    mt = matte[y0:y1, x0:x1] if matte is not None else 1.0
    reg = img[y0:y1, x0:x1]
    g = np.clip(halo * 0.45 * mt, 0, 1)[..., None]
    reg = 1 - (1 - reg) * (1 - g)
    a = (core * mt)[..., None]
    reg = reg * (1 - a) + NAVY * a
    a = (hot * 0.55 * mt)[..., None]
    reg = reg * (1 - a) + NAVY_HI * a
    img[y0:y1, x0:x1] = reg
    return img

def look(f):
    x = f.astype(np.float32) / 255
    lum = x @ np.array([0.299, 0.587, 0.114], np.float32)
    x = lum[..., None] + (x - lum[..., None]) * 1.06
    x = 0.85 * x + 0.15 * (x * x * (3 - 2 * x))
    return np.clip(x, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--start', type=float, default=2.4)
    ap.add_argument('--end', type=float, default=9.1); ap.add_argument('--frames', default='')
    a = ap.parse_args()
    d = analyse(); CF, trk = d['H'], d['track']
    path = Path(trk)
    print(f'impact after frame {REF} ({REF / FPS:.2f}s); tracked to frame {path.n1}')
    want = None
    if a.frames:
        os.makedirs(a.out, exist_ok=True)
        want = sorted({int(round(float(v) * FPS)) for v in a.frames.split(',')})
        a.start, a.end = want[0] / FPS, want[-1] / FPS + 0.05
    else:
        tmp = a.out + '.video.mp4'
        enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                                '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '17',
                                '-maxrate', '20M', '-bufsize', '40M', '-pix_fmt', 'yuv420p',
                                '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', tmp],
                               stdin=subprocess.PIPE)
    for n, f in frames(a.start, a.end):
        if want is not None and n not in want:
            continue
        img = look(f)
        img = draw_line(img, f, path.upto(n), np.linalg.inv(CF[n]), grass_matte(f))
        o = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
        if want is not None:
            cv2.imwrite(os.path.join(a.out, f'{n:04d}.jpg'), cv2.cvtColor(o, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        else:
            enc.stdin.write(o.tobytes())
    if want is None:
        enc.stdin.close(); enc.wait()
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', tmp, '-ss', str(a.start), '-to', str(a.end), '-i', SRC,
                        '-map', '0:v', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest',
                        '-movflags', '+faststart', a.out], check=True)
        os.remove(tmp)
        print('wrote', a.out)

if __name__ == '__main__':
    main()
