"""Finds the repeat of the stitches in a photo of knit-side fabric, then the legs and joins that fit it. No training.

The picture is compared with shifted copies of itself; it matches best when shifted by whole stitches. Each strong shift is tried
as "one stitch along the row", and the one whose legs form the most even rows is kept. That fixes size and direction together.
"""
import numpy as np, cv2
from legfind import response, pick
from joins import join
from strands import W

def selfmatch(im):
    """How well the picture matches itself at every shift; centre = no shift."""
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); s = min(im.shape[:2]) / 8; H, L = im.shape[:2]; tot = 0
    win = np.hanning(H)[:, None] * np.hanning(L)[None]; ft = lambda a: np.fft.rfft2(a, [2 * H, 2 * L]); N = np.fft.irfft2(abs(ft(win)) ** 2); b = lambda a, q: cv2.GaussianBlur(a, (0, 0), q)
    for c in range(3):
        d = b(lab[..., c], 1) - b(lab[..., c], s); d = d / (np.sqrt(b(d * d, s)) + 3); r = np.fft.fftshift(np.fft.irfft2(abs(ft(d * win)) ** 2) / np.maximum(N, N.max() * .05)); tot = tot + r
    return (tot / tot[H, L])[H - H // 2:H + H // 2 + 1, L - L // 2:L + L // 2 + 1]

def shifts(im, n=12, lo=9):
    """The strongest shifts, as (match, dx, dy), one of each +/- pair."""
    r = selfmatch(im).astype(np.float32); y0, x0 = r.shape[0] // 2, r.shape[1] // 2; k = max(3, int(min(im.shape[:2]) / 40) | 1)
    r = r - cv2.GaussianBlur(r, (0, 0), min(im.shape[:2]) / 10); P = np.argwhere((r == cv2.dilate(r, np.ones((k, k)))) & (r > 0)) - [y0, x0]
    P = [(float(r[y + y0, x + x0]), int(x), int(y)) for y, x in P if (x, y) > (0, 0) and np.hypot(x, y) >= lo and np.hypot(x / r.shape[1], y / r.shape[0]) < .4]
    return sorted(P, reverse=True)[:n]

def support(A, B, p, u, lam, rounds):
    """A, B: strength of legs leaning each way at every pixel. A leg gains from legs of the other lean half a stitch away on each side,
    and from its own kind a whole stitch away. The windows are loose, so stretched fabric still agrees."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(.36 * p) | 1,) * 2); H, L = A.shape; a, b = A, B
    sh = lambda m, d: cv2.warpAffine(cv2.dilate(m, k), np.float32([[1, 0, -d * u[0]], [0, 1, -d * u[1]]]), (L, H), borderMode=cv2.BORDER_REFLECT)
    for _ in range(rounds):
        f = lambda own, x, y: own + lam * (sh(y, .5 * p) + sh(y, -.5 * p) + .5 * (sh(x, p) + sh(x, -p))) / 3
        a, b = f(A, a, b), f(B, b, a); m = 1 + lam; a, b = a / m, b / m
    return a, b

def fit(im, v, thick=.3, lam=1., rounds=1, long=.85):
    """Legs and joins if one stitch along the row is the shift v and the yarn is thick * |v| wide."""
    p = np.hypot(*v); u = np.array(v) / p; col = np.arctan2(v[0], -v[1]); w = thick * p; z = W / w; g = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC)
    n = 24; ratio = min(3., long / thick); R = response(g, W, ratio, n); lean = (np.arange(n) * np.pi / n - col + np.pi / 2) % np.pi - np.pi / 2
    S = [np.where(((lean > .1) & (lean < 1.05) if k else (lean < -.1) & (lean > -1.05))[:, None, None], R, 0) for k in (0, 1)]
    a, b = support(S[0].max(0), S[1].max(0), p * z, u, lam, rounds) if rounds else (S[0].max(0), S[1].max(0))
    R = sum(np.where(s == s.max(0), m, 0) * (s > 0) for s, m in zip(S, (a, b))); P = pick(R.astype(np.float32), W, ratio, .2); F = [(s + .5) / z - .5 for _, s in P]
    J = join(F, w, col=col, pitch=p); m = [f[1] for f in F]; to = {}; q = 0.
    for i, _, c, _ in J: to.setdefault(i, []).append(c); to.setdefault(c, []).append(i)
    for k, x in to.items():
        if len(x) == 2: d = np.abs((m[x[0]] - m[x[1]]) @ u); q += np.exp(-((d - p) / (.2 * p)) ** 2) * P[k][0]
    return dict(fragments=F, joins=J, width=w, pitch=np.array(v), regular=q / max(1, len(F)))

def trace(im):
    """Best fit over the strongest shifts, or None if nothing repeats. The photo should be one piece of fabric, 5 to 50 stitches across."""
    F = [dict(fit(im, (x, y)), match=r) for r, x, y in shifts(im) if .3 * np.hypot(x, y) >= 3.5]
    return max(F, key=lambda f: f['regular'] * f['match'], default=None)

def draw(im, R, size=900):
    z = size / max(im.shape[:2]); v = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC); F = R['fragments']
    for f in F: cv2.polylines(v, [np.int32(f * z)], False, (255, 255, 0), 3, cv2.LINE_AA)
    for a, b, c, e in R['joins']: cv2.line(v, *[tuple(int(q) for q in F[k][-s] * z) for k, s in ((a, b), (c, e))], (0, 0, 255), 2, cv2.LINE_AA)
    return v

if __name__ == '__main__':
    import sys
    im = cv2.imread(sys.argv[1]); R = trace(im)
    if R is None: sys.exit('no repeating stitches found')
    cv2.imwrite(sys.argv[2], draw(im, R)); print(f"stitch {np.hypot(*R['pitch']):.0f} px wide, {len(R['fragments'])} legs, {len(R['joins'])} joins")
