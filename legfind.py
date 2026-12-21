"""Photo -> stitch legs: short straight pieces of yarn, about one yarn wide and a few long. No training.

Unlike strands.py this looks for whole pieces of a known shape, so stacked stitches stay apart, and it uses colour as well as light.
"""
import numpy as np, cv2
from strands import flat, W

def channels(im, w=W):
    """Light and the two colour axes, with slow changes removed. Colour is scaled by the picture's overall contrast."""
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); b = lambda a: cv2.GaussianBlur(a, (0, 0), 2.5 * w)
    c = [lab[..., k] - b(lab[..., k]) for k in (1, 2)]; s = np.sqrt(sum(b(x * x) for x in c) + b((lab[..., 0] - b(lab[..., 0])) ** 2)) + 4
    return [flat(im, w)] + [x / s for x in c]

def shape(t, w, ratio):
    """Filter for a piece w wide and ratio*w long at angle t: yarn inside, something darker or of another colour around."""
    h = int(w * ratio * .5 + w); y, x = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32); u, v = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
    r = np.sqrt((v / (.5 * w)) ** 2 + (u / (.5 * ratio * w)) ** 2 ); inn = np.clip((1.05 - r) * 4, 0, 1)
    ring = np.clip((1.75 - np.sqrt((v / (.5 * w)) ** 2 + (u / (.5 * ratio * w + .15 * w)) ** 2)) * 4, 0, 1) * (1 - np.clip((1.2 - r) * 4, 0, 1))
    return (inn / inn.sum() - ring / ring.sum()).astype(np.float32)

def response(im, w=W, ratio=2.4, n=24, colour=1.):
    ch = channels(im, w); out = []
    for t in np.arange(n) * np.pi / n:
        k = shape(t, w, ratio); d = [cv2.filter2D(c, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) for c in ch]
        out.append(np.sqrt(np.maximum(d[0], 0) ** 2 + colour * (d[1] ** 2 + d[2] ** 2)))
    return np.stack(out)

def pick(R, w=W, ratio=2.4, thr=.35):
    """Strongest pieces first; a piece may not lie on one already taken."""
    n = len(R); m = R.max(0); a = R.argmax(0); top = (m == cv2.dilate(m, np.ones((5, 5), np.uint8))) & (m > thr); P = np.argwhere(top); P = P[np.argsort(-m[top])]
    taken = np.zeros(m.shape, np.uint8); out = []
    for y, x in P:
        t = a[y, x] * np.pi / n; d = np.array([np.cos(t), np.sin(t)]) * .5 * ratio * w; c = np.array([x, y], float); me = np.zeros_like(taken)
        cv2.line(me, tuple(int(v) for v in c - .75 * d), tuple(int(v) for v in c + .75 * d), 1, max(1, int(.6 * w)))
        if (taken & me).sum() > .25 * me.sum(): continue
        taken |= me; out.append((float(m[y, x]), np.stack([c - .85 * d, c, c + .85 * d])))
    return out

def legs_in(im, w, ratio=3., thr=.2, colour=1.):
    z = W / w; g = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC)
    P = pick(response(g, W, ratio, colour=colour), W, ratio, thr); return dict(fragments=[(s + .5) / z - .5 for _, s in P], strength=[r for r, _ in P], joins=[], width=w)
