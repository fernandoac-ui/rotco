#!/usr/bin/env python3
"""Shot tracer for IMG_0071.mov (tee shot filmed down the line, hand-held iPhone, HLG HDR, 30 fps).

Reference tracer, made to compare against the Cadii app. Two parts, kept apart on purpose:

  1. MEASURED (frames 162-195, ~1.1 s after impact): the ball was located frame by frame in
     stabilised coordinates (every frame registered to frame 161, the impact frame, with a
     homography of the static background; LK + RANSAC, chained and then refined directly
     against the reference). Over the grass it is a light blur; against the buildings and
     the sky it is a dark dot (it is backlit), found as the darkest blob against a temporal
     median of the neighbouring frames. After frame ~196 it is under one pixel and the
     HEVC compression wipes it out: it cannot be seen in the file any more.
  2. ESTIMATED (the rest of the flight): a 3D ball-flight model (gravity, drag and Magnus
     lift at ~0.95 kg/m3, i.e. ~2,200 m of altitude, plus a constant side acceleration for the
     curve) is projected through a pinhole camera and fitted to the measured points
     (residual ~1.4 px rms). Priors: iPhone main lens with stabilisation crop (f ~1550 px), phone
     held at ~1.45 m, usual drag/lift coefficients. The fit gives a slight draw; carry
     and landing are estimates, not measurements.

The clip runs at its own timing (frames match the original); after the last frame the
image freezes while the line finishes the flight in real time, then holds.

usage: shot_tracer_0071.py OUT.mp4 [--csv OUT.csv] [--refit] | OUTDIR --frames 5.5,6.5,10.7
"""
import os, sys, argparse, subprocess, pickle
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'footage', 'raw', 'IMG_0071.mov')
CACHE = os.path.join(ROOT, 'build', 'tracer0071_cache.pkl')
W, H, FPS = 1080, 1920, 30
TONEMAP = ('zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,'
           'zscale=t=bt709:m=bt709:r=tv,format=rgb24')
REF = 161                       # impact frame; all coordinates below are in this frame
LAST = 323                      # last frame of the clip
TEE = (470.0, 1274.0)           # ball on the tee

# ---- measured ball positions (reference coords, px) ----
# 162-166 by eye on zoomed stabilised crops (162-163 are motion-blurred streaks: centroid),
# 167-195 dark-blob detector refined to sub-pixel; 187-188 not detectable.
OBS = {162: (492.0, 1179.0), 163: (526.0, 1013.0), 164: (548.0, 904.0), 165: (563.0, 825.0),
       166: (573.0, 766.0), 167: (581.0, 718.4), 168: (587.2, 679.3), 169: (592.2, 646.8),
       170: (596.3, 619.8), 171: (599.9, 596.2), 172: (602.8, 576.2), 173: (605.0, 558.3),
       174: (606.9, 542.9), 175: (608.7, 528.7), 176: (609.8, 515.9), 177: (610.9, 504.2),
       178: (611.9, 493.7), 179: (613.0, 484.0), 180: (613.7, 475.2), 181: (614.0, 467.3),
       182: (614.4, 459.9), 183: (614.8, 452.2), 184: (615.2, 445.9), 185: (615.2, 440.2),
       186: (614.9, 434.1), 189: (615.0, 419.0), 190: (615.0, 416.0), 191: (615.0, 412.0),
       192: (614.0, 408.0), 193: (615.0, 405.0), 194: (614.0, 401.0), 195: (614.0, 399.0)}

# ---- flight model ----
G, RHO = 9.81, 0.95
KR = RHO * 0.001432 / (2 * 0.04593)          # rho * ball area / (2 * mass)
DT = 1 / 120.
# v0 [m/s], launch [deg], Cd, Cl, f [px], camera distance behind the ball [m], horizon row [px],
# impact time [s], start direction [rad, + = right], side acceleration [m/s^2, - = left]
FIT_P = [62.505622079, 18.422792843, 0.28175813255, 0.26701838323, 1739.9504173, 7.2929035493,
         923.46235575, 5.3855633196, 0.069715014837, -1.5401547152]

def flight(v0, th_deg, cd, cl, T=10.0):
    th = np.radians(th_deg)
    st = np.array([0, 0, v0 * np.cos(th), v0 * np.sin(th)]); out = [st]
    def f(s):
        _, _, vx, vy = s; v = np.hypot(vx, vy)
        return np.array([vx, vy, -KR * cd * v * vx - KR * cl * v * vy, -G - KR * cd * v * vy + KR * cl * v * vx])
    for _ in range(int(T / DT)):
        k1 = f(st); k2 = f(st + DT / 2 * k1); k3 = f(st + DT / 2 * k2); k4 = f(st + DT * k3)
        st = st + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4); out.append(st)
        if st[1] < -3:
            break
    return np.array(out)

def project(p, t, trj=None):
    """image positions (reference coords) at times t [s]; also depth from camera [m]."""
    v0, th, cd, cl, f, d0, yh, t0, az, al = p
    if trj is None:
        trj = flight(v0, th, cd, cl)
    T = np.arange(len(trj)) * DT; tt = np.clip(np.asarray(t, float) - t0, 0, None)
    s = np.interp(tt, T, trj[:, 0]); y = np.interp(tt, T, trj[:, 1])
    hc = (TEE[1] - yh) * d0 / f                       # camera height, from the tee's image row
    xc = -(TEE[0] - 540) * d0 / f
    X = s * np.sin(az) + 0.5 * al * tt ** 2; Z = s * np.cos(az) + d0
    return np.stack([540 + f * (X - xc) / Z, yh - f * (y - hc) / Z], 1), Z, trj, hc

def landing(p):
    trj = flight(*p[:4]); T = np.arange(len(trj)) * DT
    i = np.where((trj[:, 1] < 0) & (T > 0.5))[0][0]
    tl = T[i - 1] + DT * trj[i - 1, 1] / (trj[i - 1, 1] - trj[i, 1])
    return tl, trj

def refit():
    from scipy.optimize import least_squares
    ks = np.array(sorted(OBS), float); O = np.array([OBS[int(k)] for k in ks])
    F0 = 1550.0
    def res(p):
        U, _, _, hc = project(p, ks / FPS)
        r = U - O; r[:2] *= 0.5                       # blurred streaks: looser
        pri = [(p[4] - F0) / (0.15 * F0), (hc - 1.45) / 0.2, (p[2] - 0.27) / 0.04, (p[3] - 0.20) / 0.05,
               p[9] / 1.5, (p[6] - 915) / 40, (p[0] - 58) / 6]
        return np.concatenate([r.ravel() / 2.0, pri])
    best = None
    for v0 in (42, 55, 68):
        for th in (14, 22, 30):
            p0 = [v0, th, 0.25, 0.18, F0, F0 * 1.5 / 360, 915, (REF + 0.5) / FPS, 0.04, 0.0]
            lb = [25, 4, 0.1, 0.0, F0 * 0.7, 1.0, 800, REF / FPS, -0.5, -8]
            ub = [90, 45, 0.5, 0.4, F0 * 1.3, 30, 1050, (REF + 1) / FPS, 0.5, 8]
            r = least_squares(res, p0, bounds=(lb, ub), x_scale=[5, 3, 0.05, 0.05, 75, 1, 20, 0.01, 0.03, 0.5])
            if best is None or r.cost < best.cost:
                best = r
    print('FIT_P =', [float(v) for v in best.x])
    return list(best.x)


# ---- stabilisation ----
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

def register():
    """homographies frame -> REF (full-res coords) of the static background."""
    if os.path.exists(CACHE):
        return pickle.load(open(CACHE, 'rb'))
    Gs = [cv2.cvtColor(cv2.resize(f, (540, 960), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
          for _, f in frames()]
    N = len(Gs)
    mask = np.full((960, 540), 255, np.uint8); mask[220:720, 20:340] = 0; mask[:180, :] = 0  # golfer, empty sky
    def lk(a, b, m, thr):
        pts = cv2.goodFeaturesToTrack(b, 1500, 0.003, 6, mask=m, blockSize=5)
        p0, st, _ = cv2.calcOpticalFlowPyrLK(b, a, pts, None, winSize=(21, 21), maxLevel=4)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=4)
        ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pb - pts, axis=2)[:, 0] < 0.5)
        return cv2.findHomography(pts[ok], p0[ok], cv2.RANSAC, thr, maxIters=5000, confidence=0.999)[0]
    step = [np.eye(3)] + [lk(Gs[i - 1], Gs[i], mask, 1.0) for i in range(1, N)]
    C = [None] * N; C[REF] = np.eye(3)
    for i in range(REF + 1, N): C[i] = C[i - 1] @ step[i]
    for i in range(REF - 1, -1, -1): C[i] = C[i + 1] @ np.linalg.inv(step[i + 1])
    S = np.diag([2.0, 2.0, 1.0]); Si = np.linalg.inv(S); out = []
    for n in range(N):
        wn = cv2.warpPerspective(Gs[n], C[n], (540, 960))
        valid = cv2.warpPerspective(np.full_like(Gs[n], 255), C[n], (540, 960))
        m = cv2.bitwise_and(mask, cv2.erode(valid, np.ones((9, 9), np.uint8)))
        R = np.linalg.inv(lk(wn, Gs[REF], m, 0.8))
        out.append(S @ (R @ C[n]) @ Si)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    pickle.dump(out, open(CACHE, 'wb'))
    return out


# ---- drawing ----
NAVY = np.array([1, 24, 63], np.float32) / 255
NAVY_HI = np.array([46, 84, 150], np.float32) / 255
SS = 2

class Trace:
    """dense samples of the flight: time (frame units), reference coords, line width."""
    def __init__(self, p):
        self.p = p
        tl, trj = landing(p)
        self.t0, self.tland = p[7] * FPS, (p[7] + tl) * FPS
        t = np.linspace(self.t0, self.tland, int((self.tland - self.t0) * 8) + 2)
        U, Z, _, _ = project(p, t / FPS, trj)
        self.t, self.xy = t, U
        self.w = np.clip(10.0 * (p[5] / Z) ** 0.45, 4.6, 10.0)
    def upto(self, n):
        k = self.t <= n
        if k.sum() < 2:
            return None
        pts, w = self.xy[k], self.w[k]
        if n < self.tland:                              # exact head position
            i = k.sum()
            a = (n - self.t[i - 1]) / (self.t[i] - self.t[i - 1])
            pts = np.vstack([pts, self.xy[i - 1] + a * (self.xy[i] - self.xy[i - 1])])
            w = np.r_[w, w[-1]]
        return pts, w

def draw(img, seg, Hinv, head=True):
    """img float RGB 0..1; seg = (points in reference coords, widths)."""
    if seg is None:
        return img
    pts = cv2.perspectiveTransform(seg[0].reshape(-1, 1, 2).astype(np.float64), Hinv).reshape(-1, 2)
    wd = seg[1]
    m = 40
    x0 = int(max(0, pts[:, 0].min() - m)); x1 = int(min(W, pts[:, 0].max() + m))
    y0 = int(max(0, pts[:, 1].min() - m)); y1 = int(min(H, pts[:, 1].max() + m))
    if x1 <= x0 or y1 <= y0:
        return img
    core = np.zeros(((y1 - y0) * SS, (x1 - x0) * SS), np.float32); hot = np.zeros_like(core)
    def P(q):
        return int(round((q[0] - x0) * SS * 16)), int(round((q[1] - y0) * SS * 16))
    for a, b, wa, wb in zip(pts[:-1], pts[1:], wd[:-1], wd[1:]):
        w = (wa + wb) / 2 * SS
        cv2.line(core, P(a), P(b), 1.0, max(1, int(round(w))), cv2.LINE_AA, shift=4)
        cv2.line(hot, P(a), P(b), 1.0, max(1, int(round(w * 0.38))), cv2.LINE_AA, shift=4)
    if head:
        cv2.circle(core, P(pts[-1]), int(wd[-1] * 0.85 * SS * 16), 1.0, -1, cv2.LINE_AA, shift=4)
        cv2.circle(hot, P(pts[-1]), int(wd[-1] * 0.35 * SS * 16), 1.0, -1, cv2.LINE_AA, shift=4)
    core = cv2.resize(core, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    hot = cv2.GaussianBlur(cv2.resize(hot, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA), (0, 0), 1.0)
    halo = cv2.GaussianBlur(core, (0, 0), 6) * 0.55 + cv2.GaussianBlur(core, (0, 0), 2.0) * 0.45
    reg = img[y0:y1, x0:x1]
    g = np.clip(halo * 0.55, 0, 1)[..., None]
    reg = 1 - (1 - reg) * (1 - g)                     # soft white edge, keeps the navy off the sky
    a = core[..., None]
    reg = reg * (1 - a) + NAVY * a
    a = (hot * 0.6)[..., None]
    reg = reg * (1 - a) + NAVY_HI * a
    img[y0:y1, x0:x1] = reg
    return img

def look(f):
    x = f.astype(np.float32) / 255
    lum = x @ np.array([0.299, 0.587, 0.114], np.float32)
    x = lum[..., None] + (x - lum[..., None]) * 1.06
    x = 0.85 * x + 0.15 * (x * x * (3 - 2 * x))
    return np.clip(x, 0, 1)


def write_csv(path, tr, CF):
    """per-frame ball position: original-frame pixels (what the app sees) and reference coords."""
    rows = ['frame,time_s,phase,x_px,y_px,x_ref,y_ref,measured_x_px,measured_y_px']
    for n in range(REF + 1, int(np.ceil(tr.tland)) + 1):
        tn = min(n, tr.tland)
        q = np.array([[np.interp(tn, tr.t, tr.xy[:, 0]), np.interp(tn, tr.t, tr.xy[:, 1])]])
        Hn = CF[min(n, LAST)]
        v = cv2.perspectiveTransform(q.reshape(1, 1, 2), np.linalg.inv(Hn))[0, 0]
        phase = 'measured' if n in OBS else ('estimated' if n <= LAST else 'estimated_after_clip')
        if n > 195 and n <= LAST:
            phase = 'estimated'
        mx = my = ''
        if n in OBS:
            mo = cv2.perspectiveTransform(np.array(OBS[n], float).reshape(1, 1, 2), np.linalg.inv(Hn))[0, 0]
            mx, my = f'{mo[0]:.1f}', f'{mo[1]:.1f}'
        rows.append(f'{n},{n / FPS:.3f},{phase},{v[0]:.1f},{v[1]:.1f},{q[0, 0]:.1f},{q[0, 1]:.1f},{mx},{my}')
    open(path, 'w').write('\n'.join(rows) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--frames', default='')
    ap.add_argument('--csv', default=''); ap.add_argument('--refit', action='store_true')
    ap.add_argument('--hold', type=float, default=1.2, help='seconds to hold after landing')
    a = ap.parse_args()
    p = refit() if a.refit else FIT_P
    CF = register()
    tr = Trace(p)
    tl, trj = landing(p)
    U, Z, _, hc = project(p, np.array(sorted(OBS)) / FPS)
    rms = np.sqrt(((U - np.array([OBS[k] for k in sorted(OBS)])) ** 2).sum(1).mean())
    print(f'impact frame {tr.t0:.2f}; measured to frame {max(OBS)}; fit rms {rms:.2f} px; '
          f'landing frame {tr.tland:.1f} (flight {tl:.2f} s, carry ~{np.interp(tl, np.arange(len(trj)) * DT, trj[:, 0]):.0f} m, '
          f'apex ~{trj[:, 1].max():.0f} m, ball speed ~{p[0] * 3.6:.0f} km/h, launch {p[1]:.1f} deg)')
    if a.csv:
        write_csv(a.csv, tr, CF); print('wrote', a.csv)
    n_end = int(np.ceil(tr.tland + a.hold * FPS))
    if a.frames:
        os.makedirs(a.out, exist_ok=True)
        want = sorted({int(round(float(v) * FPS)) for v in a.frames.split(',')})
        last = None
        for n, f in frames(max(0, min(want) - 1) / FPS, min(LAST, max(want)) / FPS + 0.05):
            last = f
            if n in want:
                img = draw(look(f), tr.upto(n), np.linalg.inv(CF[n]))
                cv2.imwrite(os.path.join(a.out, f'{n:04d}.jpg'),
                            cv2.cvtColor(np.clip(img * 255 + .5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
        for n in want:
            if n > LAST:
                f = next(frames(LAST / FPS, LAST / FPS + 0.05))[1]
                img = draw(look(f), tr.upto(n), np.linalg.inv(CF[LAST]), head=n < tr.tland)
                cv2.imwrite(os.path.join(a.out, f'{n:04d}.jpg'),
                            cv2.cvtColor(np.clip(img * 255 + .5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
        return
    tmp = a.out + '.video.mp4'
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                            '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '17',
                            '-maxrate', '20M', '-bufsize', '40M', '-pix_fmt', 'yuv420p',
                            '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', tmp],
                           stdin=subprocess.PIPE)
    def put(img):
        enc.stdin.write(np.clip(img * 255 + .5, 0, 255).astype(np.uint8).tobytes())
    last = None
    for n, f in frames():
        last = look(f)
        put(draw(last.copy(), tr.upto(n), np.linalg.inv(CF[n])))
    Hl = np.linalg.inv(CF[LAST])
    for n in range(LAST + 1, n_end + 1):                # freeze: the flight finishes in real time
        put(draw(last.copy(), tr.upto(min(n, tr.tland)), Hl, head=n < tr.tland))
    enc.stdin.close(); enc.wait()
    dur = (n_end + 1) / FPS; clip = (LAST + 1) / FPS
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', tmp, '-i', SRC, '-map', '0:v', '-map', '1:a:0',
                    '-af', f'afade=t=out:st={clip - 0.5:.2f}:d=0.5,apad', '-t', f'{dur:.3f}',
                    '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', a.out], check=True)
    os.remove(tmp)
    print('wrote', a.out, f'({dur:.1f} s)')

if __name__ == '__main__':
    main()
