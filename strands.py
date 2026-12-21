"""Photo -> visible yarn strands, with no training: a strand is a lit ridge about one yarn wide.

python3 strands.py photo.jpg out [yarn width in px]   writes out.jpg and out.json
Finds what is visible only. It does not say which strand goes over, or join strands across hidden parts.
"""
import sys, json, numpy as np, cv2
from scipy.signal import find_peaks
from skimage.morphology import skeletonize
from skimage.filters import apply_hysteresis_threshold

W, ANGLES = 14, 24                                               # working strand width in px; directions tried

def ridge(g, w=W, n=ANGLES, long=.55):
    """Strength of a bright ridge w px wide at each pixel, and its direction (radians, y down)."""
    s, l = .38 * w, long * w; r = int(3 * l) | 1; y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32); out = []
    for t in np.arange(n) * np.pi / n:
        u, v = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
        k = (1 - v * v / s ** 2) * np.exp(-v * v / (2 * s * s) - u * u / (2 * l * l)); k -= k.mean()
        out.append(cv2.filter2D(g, cv2.CV_32F, k / np.abs(k).sum(), borderType=cv2.BORDER_REFLECT))
    out = np.stack(out); return out.max(0), out.argmax(0) * np.pi / n

def flat(im, w):
    """Brightness with slow lighting changes and contrast differences removed."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32); b = lambda a: cv2.GaussianBlur(a, (0, 0), 2.5 * w)
    d = g - b(g); return d / (np.sqrt(b(d * d)) + 4)

def width(im, lo=3, hi=120):
    """Yarn width in px: the finest ridge width that stands out. The strongest one is often a rib or a colour stripe.
    Peaks under 65% of the strongest are plies and fuzz, not yarn. Returns the width and the curve."""
    ws, e = np.geomspace(lo, max(4 * lo, min(hi, min(im.shape[:2]) / 4)), 22), []
    for w in ws:
        z = min(1, 10 / w) if w > 10 else 2 if w < 7 else 1; g = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z <= 1 else cv2.INTER_CUBIC)
        r, _ = ridge(flat(g, w * z), w * z, 12, .75); e.append(float(np.sqrt((np.maximum(r, 0) ** 2).mean())))
    pk = [i for i in range(1, len(e) - 1) if e[i - 1] < e[i] >= e[i + 1] and e[i] > .65 * max(e)] or [int(np.argmax(e))]
    return float(ws[pk[0]]), list(zip(ws.tolist(), e))

def photo_width(im, size=180):
    """Yarn width over a whole photo: lower quartile of nine patches, since a patch of rib or motif reads too wide.
    Only for photos where a patch holds many stitches; for a close-up of a few stitches use width()."""
    h, w = im.shape[:2]; s = size // 2; at = lambda n: [int(v) for v in np.linspace(s, max(s, n - s), 5)[1:4]]
    return float(np.percentile([width(im[max(0, y - s):y + s, max(0, x - s):x + s])[0] for y in at(h) for x in at(w)], 25))

def lines(r, th, w=W, hi=.22, lo=.10):
    """Thin the ridge to centre lines, cut where the direction jumps, drop scraps."""
    h, wd = r.shape; yy, xx = np.mgrid[:h, :wd].astype(np.float32); nx, ny = -np.sin(th), np.cos(th)
    at = lambda k: cv2.remap(r, (xx + k * nx).astype(np.float32), (yy + k * ny).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    top = (r >= at(1)) & (r >= at(-1)) & (r > at(.4 * w)) & (r > at(-.4 * w))
    m = cv2.dilate((top & (r > lo)).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    sk = skeletonize(apply_hysteresis_threshold(np.where(m, r, 0), lo, hi)); left = {tuple(p) for p in np.argwhere(sk)}
    turn = lambda a, b: abs((a - b + np.pi / 2) % np.pi - np.pi / 2); out = []
    for p in sorted(left, key=lambda p: -r[p]):
        if p not in left: continue
        left.discard(p); parts = []
        for sgn in (1, -1):                                      # walk both ways from the strongest point
            q, d, part = p, sgn * np.array([np.sin(th[p]), np.cos(th[p])]), []
            while True:
                near = [((a * d[0] + b * d[1]) / np.hypot(a, b) - .1 * np.hypot(a, b), (q[0] + a, q[1] + b)) for a in range(-2, 3) for b in range(-2, 3) if (a or b) and (q[0] + a, q[1] + b) in left]
                near = [x for x in near if x[0] > .4 and turn(th[x[1]], th[q]) < .5]
                if not near: break
                n = max(near)[1]; left -= {(q[0] + a, q[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)}; left.discard(n); part.append(n)
                e = np.array([np.sin(th[n]), np.cos(th[n])]); d = e if e @ d > 0 else -e; q = n
            parts.append(part)
        s = np.array(parts[1][::-1] + [p] + parts[0], np.float32)[:, ::-1]
        if np.hypot(*np.diff(s, axis=0).T).sum() >= .8 * w: out.append(s[::2] if len(s) > 4 else s)
    return out

def cut(s, g, w=W, dip=.2):
    """Split a line where the yarn dives: a dark dip along it."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]; t = np.arange(0, d[-1], 1.); p = np.stack([np.interp(t, d, s[:, k]) for k in (0, 1)], 1)
    if len(p) < 1.6 * w: return [s]
    q = lambda x: cv2.remap(x, p[:, 0].astype(np.float32)[None], p[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0]
    b = q(cv2.GaussianBlur(g, (0, 0), .16 * w)); c = find_peaks(-b, prominence=dip, distance=int(.5 * w))[0]
    e = [0] + [i for i in c if .4 * w < i < len(p) - .4 * w] + [len(p)]
    return [x[::2] for x in (p[i + (i > 0):j - (j < len(p))] for i, j in zip(e, e[1:])) if len(x) >= .8 * w]

def find(im, w=None, long=.55, dip=.2):
    w = w or width(im)[0]; z = W / w; g = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC)
    g = flat(g, W); r, th = ridge(g, long=long)
    return dict(fragments=[(p + .5) / z - .5 for s in lines(r, th) for p in cut(s, g, dip=dip)], joins=[], width=w)

def draw(im, R):
    v = im.copy(); t = max(2, int(R['width'] / 7))
    for n, s in enumerate(R['fragments']):
        c = cv2.cvtColor(np.uint8([[[n * 47 % 180, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist(); cv2.polylines(v, [np.int32(np.round(s))], False, c, t, cv2.LINE_AA)
    return v

if __name__ == '__main__':
    im = cv2.imread(sys.argv[1]); R = find(im, float(sys.argv[3]) if len(sys.argv) > 3 else None)
    cv2.imwrite(sys.argv[2] + '.jpg', draw(im, R)); json.dump(dict(width=R['width'], strands=[np.round(s, 1).tolist() for s in R['fragments']]), open(sys.argv[2] + '.json', 'w'))
    print(len(R['fragments']), 'strands, yarn width', round(R['width'], 1), 'px')
