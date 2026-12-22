"""Small learned finder of stitch legs. ResNet-18 pretrained on ImageNet, trained on hand-marked real photos only (examples/legs_train.json).

Maps at a quarter of the input size: 0 leg centre, 1 leg body, 2-3 direction (cos 2a, sin 2a), 4 length in stitch widths, 5 bar rather than leg.
A bar is yarn running along the row: a ladder rung, the strand under a yarn over, a purl bump.
"""
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F, torchvision

PITCH = 56                                                       # input is resized so one stitch is this many px wide

class Up(nn.Module):
    def __init__(s, i, k, o):
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(i + k, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), nn.Dropout2d(.1))
    def forward(s, x, k): return s.c(torch.cat([F.interpolate(x, size=k.shape[-2:], mode='bilinear', align_corners=False), k], 1))

class LegNet(nn.Module):
    def __init__(s, weights=None):
        super().__init__(); r = torchvision.models.resnet18(weights=None)
        if weights: r.load_state_dict(torch.load(weights, weights_only=True))
        s.s0 = nn.Sequential(r.conv1, r.bn1, r.relu); s.pool = r.maxpool; s.l = nn.ModuleList([r.layer1, r.layer2, r.layer3]); s.u = nn.ModuleList([Up(256, 128, 96), Up(96, 64, 64)])
        s.out = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, 6, 1)); nn.init.constant_(s.out[-1].bias[:1], -3.)
        s.register_buffer('mu', torch.tensor([.406, .456, .485])[None, :, None, None]); s.register_buffer('sd', torch.tensor([.225, .224, .229])[None, :, None, None])
    def forward(s, x):                                           # BGR, 0..1
        x = ((x - s.mu) / s.sd).flip(1); y = s.pool(s.s0(x)); f = []
        for l in s.l: y = l(y); f.append(y)
        for u, k in zip(s.u, f[1::-1]): y = u(y, k)
        return s.out(y)

def targets(legs, h, w, width, known=1.3, bars=(), no=()):
    """Maps for legs in input px. Pixels far from any marked leg are unknown and don't count."""
    H, W = h // 4, w // 4; t = np.zeros((7, H, W), np.float32); yy, xx = np.mgrid[:H, :W].astype(np.float32) * 4 + 1.5; near = np.full((H, W), 1e9, np.float32)
    for n, l in enumerate([*legs, *bars]):
        a, b = l[0], l[-1]; d = b - a; L = np.hypot(*d); u = d / L; m = (a + b) / 2; p, q = (xx - m[0]) * u[0] + (yy - m[1]) * u[1], -(xx - m[0]) * u[1] + (yy - m[1]) * u[0]
        t[0] = np.maximum(t[0], np.exp(-(p / (.28 * L)) ** 2 / 2 * 2 - (q / (.28 * width)) ** 2)); dist = np.hypot(np.maximum(np.abs(p) - L / 2, 0), q); c = dist < near; near = np.minimum(near, dist)
        ang = 2 * np.arctan2(d[1], d[0]); t[2][c], t[3][c], t[4][c], t[5][c] = np.cos(ang), np.sin(ang), L / PITCH, n >= len(legs)
    t[1] = near < .42 * width; t[6] = near < known * width
    for l in no: cv2.line(t[6], *(tuple(int(round(v / 4)) for v in p) for p in (l[0], l[-1])), 1., 3)
    return t

def loss(p, t):
    k = t[:, 6]; g = t[:, 0]; s = p[:, 0].sigmoid().clamp(1e-4, 1 - 1e-4)
    heat = -(torch.where(g > .9, (1 - s) ** 2 * s.log() * 2, (1 - g) ** 3 * s ** 2 * (1 - s).log()) * k).sum() / ((g > .9).sum() + 1)
    body = (F.binary_cross_entropy_with_logits(p[:, 1], t[:, 1], reduction='none') * k).sum() / (k.sum() + 1); o = t[:, 1]
    kind = (F.binary_cross_entropy_with_logits(p[:, 5], t[:, 5], reduction='none') * o).sum() / (o.sum() + 1)
    return heat + body + kind + ((p[:, 2:4] - t[:, 2:4]).abs().sum(1) * o).sum() / (o.sum() + 1) + ((p[:, 4] - t[:, 4]).abs() * o).sum() / (o.sum() + 1)

@torch.no_grad()
def maps(net, im, flips=((0, 0), (1, 0), (0, 1), (1, 1))):
    """Averaged over flips."""
    h, w = im.shape[:2]; H, W = -(-h // 16) * 16, -(-w // 16) * 16; x = cv2.copyMakeBorder(im, 0, H - h, 0, W - w, cv2.BORDER_REFLECT); x = torch.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32) / 255); out = 0
    for fx, fy in flips:
        d = [k for k, f in ((3, fx), (2, fy)) if f]; p = net(x.flip(d) if d else x); p = p.flip(d).clone() if d else p; p[:, [0, 1, 5]] = p[:, [0, 1, 5]].sigmoid(); p[:, 3] *= -1 if fx != fy else 1; out = out + p / len(flips)
    return out[0].numpy()

def find(net, im, pitch, thr=.3, sizes=(1., 1.3, 1.7)):
    """Legs in a photo whose stitches are pitch px wide. Looks at several sizes, since loose fabric has thin yarn for its stitch width."""
    C = []
    for k in sizes:
        z = k * PITCH / pitch; M = maps(net, cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC)); s = cv2.GaussianBlur(M[0], (0, 0), .7)
        for y, x in np.argwhere((s == cv2.dilate(s, np.ones((3, 3)))) & (s > thr)):
            a = np.arctan2(M[3, y, x], M[2, y, x]) / 2; h = np.clip(M[4, y, x], .25, 2.) * PITCH / 2 * np.array([np.cos(a), np.sin(a)]); c = np.array([x, y]) * 4 + 2.; C.append((float(s[y, x]), M[5, y, x] > .5, np.stack([c - h, c, c + h]) / z - .5))
    C.sort(key=lambda c: -c[0]); out, cell = [], {}; l3 = np.array([l for _, _, l in C]).reshape(-1, 3, 2); E = l3[:, 2] - l3[:, 0]; L = np.hypot(*E.T); far = .7 * max(L, default=1) + 1e-6; at = np.floor(l3[:, 1] / far).astype(int)
    for n, c in enumerate(C):                                    # strongest first; a mark on top of a stronger one goes
        J = [j for a in (-1, 0, 1) for b in (-1, 0, 1) for j in cell.get((at[n, 0] + a, at[n, 1] + b), ())]
        if J:
            e = E[J] / L[J, None]; d = l3[n, 1] - l3[J, 1]; p, q = np.abs((d * e).sum(1)), np.abs(d[:, 1] * e[:, 0] - d[:, 0] * e[:, 1]); w = .3 * L[J]
            if ((np.hypot(p, q) < .7 * w) | (q < w) & (p < .6 * L[J]) & (np.abs(e @ E[n]) > .7 * L[n])).any(): continue
        out.append(c); cell.setdefault(tuple(at[n]), []).append(n)
    return dict(fragments=[l for _, b, l in out if not b], bars=[l for _, b, l in out if b], strength=[v for v, b, _ in out if not b], bar_strength=[v for v, b, _ in out if b], joins=[], width=.3 * pitch)

END = 1.45                                                       # the marks are down to half at this many times the stitch width (1.3 to 1.55 on 22 of 26 photos that are read surely)

def judge(P, V):
    """Stitch sizes from how dense the marks are (V) when the photo is shown as if stitches were P px wide. -> as sizes"""
    V = np.array(V); K = [k for k in range(1, len(V) - 1) if V[k] >= V[k - 1] and V[k] > V[k + 1] and V[k] > .1]; i = max(K, key=lambda k: V[k]) if K else int(np.argmax(V)); d = 0.; sure = bool(K)          # a true size is a peak; noise only grows towards the smallest size
    if 0 < i < len(V) - 1: a, b, c = V[i - 1:i + 2]; d = .5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0.
    Z = [P[i] * (P[1] / P[0]) ** d]; k = int(np.flatnonzero(V >= V.max() / 2)[-1]) if V.max() > 0 else len(V) - 1
    if k < len(V) - 1:                                           # shown too large, the strands of thick yarn pass for legs; shown too small, nothing does. So the large end tells the size where the peak is off
        end = P[k] * (P[1] / P[0]) ** ((V[k] - V.max() / 2) / (V[k] - V[k + 1])) / END; Z = [end] + Z if end > 1.2 * Z[0] else Z          # or the picture holds two sizes, as a close-up set into it does
    return [float(z) for z in Z], sure

def sizes(net, im, lo=11., steps=1.3):
    """Stitch width in px, found by the network: its marks are densest and surest when the photo is shown at the size it learned.
    grid.py needs a regular fabric; this also works where holes repeat instead of stitches.
    -> ([the likely size, another if there is doubt], is there a peak at all, {size: how dense})"""
    h, w = im.shape[:2]; P = np.geomspace(lo, min(h, w) / 2.2, max(2, int(round(np.log(min(h, w) / 2.2 / lo) / np.log(steps))) + 1)); V = []
    for p in P:
        s = int(min(6 * p, h, w)); v = []; X, Y = (sorted({int(round(c * (n - s))) for c in ((.5,) if n < 1.6 * s else (.2, .5, .8))}) for n in (w, h)); T = [(x, y) for y in Y for x in X]
        for x, y in T[::2] if len(T) > 5 else T:
            M = maps(net, cv2.resize(im[y:y + s, x:x + s], None, fx=PITCH / p, fy=PITCH / p, interpolation=cv2.INTER_AREA if p > PITCH else cv2.INTER_CUBIC), ((0, 0),)); g = cv2.GaussianBlur(M[0], (0, 0), .7); v.append(g[(g == cv2.dilate(g, np.ones((3, 3)))) & (g > .3)].sum() / (s / p) ** 2)
        V.append(np.mean(sorted(v)[-3:]))                          # the clearest parts of the photo
    return *judge(P, V), dict(zip(P.round(1).tolist(), np.round(V, 3).tolist()))

def span(Z, V):
    """From sizes: the largest size at which the marks are still dense, if that is well above the likely one, then the likely one. There the network sees stitches and few of the strands."""
    P, V = np.array(list(V)), np.array(list(V.values())); m = .8 * V.max(); k = int(np.flatnonzero(V >= m)[-1]); big = float(P[k] if k == len(V) - 1 or not m else P[k] * (P[k + 1] / P[k]) ** ((V[k] - m) / (V[k] - V[k + 1]))); return ([big] if big > 1.2 * Z[0] else []) + Z[:1]

def stitch(net, im): Z, sure, V = sizes(net, im); return Z[0], sure, V

def column(legs, bars=()):
    """Unit vector up the column, and 0..1 how well the marks agree on it. Two legs of a V lean equally to both sides of it, and bars lie across it."""
    v = np.array([f[-1] - f[0] for f in [*legs, *bars]]).reshape(-1, 2); L = np.hypot(*v.T); c = (L * np.where(np.arange(len(v)) < len(legs), 1, -1) * np.exp(2j * np.arctan2(v[:, 1], v[:, 0]))).sum()
    return np.array([np.cos(np.angle(c) / 2), np.sin(np.angle(c) / 2)]), abs(c) / max(L.sum(), 1e-9) if len(v) > 5 else 0.

def across(legs, step, bars=()):
    """The stitch repeat turned along the row. A photo can repeat as strongly up the column as along the row; then grid.py's step points the wrong way."""
    u, sure = column(legs, bars); p = np.hypot(*step); return np.array(step, float) if not sure or abs(u @ step) < .7 * p else p * np.array([-u[1], u[0]])

def sort_kinds(R, d):
    """Bars run along the row, legs up the column. Where the marks clearly agree on a column, that settles which is which."""
    A = R['fragments'] + R['bars']; u = d / np.hypot(*d)
    if column(R['fragments'], R['bars'])[1] < .4: return R
    bar = [abs((f[-1] - f[0]) @ u) > .87 * np.hypot(*(f[-1] - f[0])) for f in A]; R.update(fragments=[f for f, b in zip(A, bar) if not b], bars=[f for f, b in zip(A, bar) if b]); return R

def trace(net, im, p=None, joins=True):
    """Stitch size, legs and bars from the network, then joins along the row. grid.py's step is used for the row only where it agrees on the size."""
    import grid; from joins import join
    g = np.array(grid.trace(im)['pitch'], float)
    if not p: p, sure, _ = stitch(net, im); p = p if sure else np.hypot(*g)
    R = find(net, im, p); d = g if .75 < np.hypot(*g) / p < 1.33 else np.array([p, 0.]); R['pitch'] = d = across(R['fragments'], d, R['bars']); sort_kinds(R, d); R['joins'] = join(R['fragments'], .3 * p, col=np.arctan2(d[0], -d[1]), pitch=p) if joins else []; return R

if __name__ == '__main__':                                       # python3 legnet.py weights.pth in.jpg out.jpg
    import sys, grid
    net = LegNet(); net.load_state_dict(torch.load(sys.argv[1], weights_only=True)); net.eval(); im = cv2.imread(sys.argv[2]); R = trace(net, im); cv2.imwrite(sys.argv[3], grid.draw(im, R)); print(len(R['fragments']), 'legs', len(R['bars']), 'bars', len(R['joins']), 'joins, stitch', np.round(R['pitch']))
