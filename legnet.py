"""Small learned finder of stitch legs. ResNet-18 pretrained on ImageNet, trained on hand-marked real photos only (examples/legs_train.json).

Maps at a quarter of the input size: 0 leg centre, 1 leg body, 2-3 direction (cos 2a, sin 2a), 4 length in stitch widths.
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
        s.out = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, 5, 1)); nn.init.constant_(s.out[-1].bias[:1], -3.)
        s.register_buffer('mu', torch.tensor([.406, .456, .485])[None, :, None, None]); s.register_buffer('sd', torch.tensor([.225, .224, .229])[None, :, None, None])
    def forward(s, x):                                           # BGR, 0..1
        x = ((x - s.mu) / s.sd).flip(1); y = s.pool(s.s0(x)); f = []
        for l in s.l: y = l(y); f.append(y)
        for u, k in zip(s.u, f[1::-1]): y = u(y, k)
        return s.out(y)

def targets(legs, h, w, width, known=1.3):
    """Maps for legs in input px. Pixels far from any marked leg are unknown and don't count."""
    H, W = h // 4, w // 4; t = np.zeros((6, H, W), np.float32); yy, xx = np.mgrid[:H, :W].astype(np.float32) * 4 + 1.5; near = np.full((H, W), 1e9, np.float32)
    for l in legs:
        a, b = l[0], l[-1]; d = b - a; L = np.hypot(*d); u = d / L; m = (a + b) / 2; p, q = (xx - m[0]) * u[0] + (yy - m[1]) * u[1], -(xx - m[0]) * u[1] + (yy - m[1]) * u[0]
        t[0] = np.maximum(t[0], np.exp(-(p / (.28 * L)) ** 2 / 2 * 2 - (q / (.28 * width)) ** 2)); dist = np.hypot(np.maximum(np.abs(p) - L / 2, 0), q); c = dist < near; near = np.minimum(near, dist)
        ang = 2 * np.arctan2(d[1], d[0]); t[2][c], t[3][c], t[4][c] = np.cos(ang), np.sin(ang), L / PITCH
    t[1] = near < .42 * width; t[5] = near < known * width; return t

def loss(p, t):
    k = t[:, 5]; g = t[:, 0]; s = p[:, 0].sigmoid().clamp(1e-4, 1 - 1e-4)
    heat = -(torch.where(g > .9, (1 - s) ** 2 * s.log() * 2, (1 - g) ** 3 * s ** 2 * (1 - s).log()) * k).sum() / ((g > .9).sum() + 1)
    body = (F.binary_cross_entropy_with_logits(p[:, 1], t[:, 1], reduction='none') * k).sum() / (k.sum() + 1); o = t[:, 1]
    return heat + body + ((p[:, 2:4] - t[:, 2:4]).abs().sum(1) * o).sum() / (o.sum() + 1) + ((p[:, 4] - t[:, 4]).abs() * o).sum() / (o.sum() + 1)

@torch.no_grad()
def maps(net, im):
    """Averaged over four flips."""
    h, w = im.shape[:2]; H, W = -(-h // 16) * 16, -(-w // 16) * 16; x = cv2.copyMakeBorder(im, 0, H - h, 0, W - w, cv2.BORDER_REFLECT); x = torch.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32) / 255); out = 0
    for fx, fy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        d = [k for k, f in ((3, fx), (2, fy)) if f]; p = net(x.flip(d) if d else x); p = p.flip(d).clone() if d else p; p[:, :2] = p[:, :2].sigmoid(); p[:, 3] *= -1 if fx != fy else 1; out = out + p / 4
    return out[0].numpy()

def find(net, im, pitch, thr=.3, sizes=(1., 1.3, 1.7)):
    """Legs in a photo whose stitches are pitch px wide. Looks at several sizes, since loose fabric has thin yarn for its stitch width."""
    C = []
    for k in sizes:
        z = k * PITCH / pitch; M = maps(net, cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC)); s = cv2.GaussianBlur(M[0], (0, 0), .7)
        for y, x in np.argwhere((s == cv2.dilate(s, np.ones((3, 3)))) & (s > thr)):
            a = np.arctan2(M[3, y, x], M[2, y, x]) / 2; h = np.clip(M[4, y, x], .25, 1.5) * PITCH / 2 * np.array([np.cos(a), np.sin(a)]); c = np.array([x, y]) * 4 + 2.; C.append((float(s[y, x]), np.stack([c - h, c, c + h]) / z - .5))
    out = []
    for v, l in sorted(C, key=lambda c: -c[0]):
        u = l[2] - l[0]; keep = True
        for _, f in out:
            e = f[2] - f[0]; L = np.hypot(*e); e = e / L; d = l[1] - f[1]; p, q = abs(d @ e), abs(d @ [-e[1], e[0]]); w = .3 * L
            if np.hypot(p, q) < .7 * w or q < w and p < .6 * L and abs(e @ u) > .7 * np.hypot(*u): keep = False; break
        if keep: out.append((v, l))
    return dict(fragments=[l for _, l in out], strength=[v for v, _ in out], joins=[], width=.3 * pitch)

def across(F, step):
    """The stitch repeat turned along the row. Two legs of a V lean equally to both sides of their column, so the mean leg axis is the column.
    A photo can repeat as strongly up the column as along the row; then grid.py's step points the wrong way."""
    v = np.array([f[-1] - f[0] for f in F]).reshape(-1, 2); c = (np.hypot(*v.T) * np.exp(2j * np.arctan2(v[:, 1], v[:, 0]))).sum(); u = np.array([np.cos(np.angle(c) / 2), np.sin(np.angle(c) / 2)]); p = np.hypot(*step)
    return np.array(step, float) if len(v) < 6 or abs(u @ step) < .7 * p else p * np.array([-u[1], u[0]])

def trace(net, im, G=None):
    """Stitch size from grid.py, learned legs, then joins along the row."""
    import grid; from joins import join
    G = G or grid.trace(im); p = np.hypot(*G['pitch']); R = find(net, im, p); R['pitch'] = d = across(R['fragments'], G['pitch']); R['joins'] = join(R['fragments'], .3 * p, col=np.arctan2(d[0], -d[1]), pitch=p); return R

if __name__ == '__main__':                                       # python3 legnet.py weights.pth in.jpg out.jpg
    import sys, grid
    net = LegNet(); net.load_state_dict(torch.load(sys.argv[1], weights_only=True)); net.eval(); im = cv2.imread(sys.argv[2]); R = trace(net, im); cv2.imwrite(sys.argv[3], grid.draw(im, R)); print(len(R['fragments']), 'legs', len(R['joins']), 'joins, stitch', np.round(R['pitch']))
