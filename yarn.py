"""Photo -> network maps -> visible yarn fragments -> joins across hidden parts -> ordered yarn paths."""
import sys, json, numpy as np, cv2, torch, networkx as nx
from scipy.ndimage import map_coordinates
from skimage.morphology import skeletonize
from net import Net

def load(w):
    n = Net(); n.load_state_dict(torch.load(w, weights_only=True)); return n.eval()

@torch.no_grad()
def maps(net, im, tta=True):
    h, w = im.shape[:2]; H, W = -(-h // 32) * 32, -(-w // 32) * 32
    x = cv2.copyMakeBorder(im, 0, H - h, 0, W - w, cv2.BORDER_REFLECT)
    x = torch.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32) / 255); out = 0
    for fx, fy in ([(0, 0), (1, 0), (0, 1), (1, 1)] if tta else [(0, 0)]):
        d = [k for k, f in ((3, fx), (2, fy)) if f]; p = net(x.flip(d) if d else x); p = p.flip(d) if d else p.clone()
        p[:, :3] = p[:, :3].sigmoid()
        if fx: p[:, 4] *= -1; p[:, 5] *= -1
        if fy: p[:, 4] *= -1; p[:, 6] *= -1
        out = out + p
    p = (out / (4 if tta else 1))[0].numpy()[:, :h, :w]; p[5:7] *= 16; return p

NB = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
def fragments(M, thr=.35, minlen=6):
    sk = skeletonize(M[1] > thr); P = set(zip(*np.nonzero(sk)))
    nb = lambda p: [q for q in ((p[0] + a, p[1] + b) for a, b in NB) if q in P]
    J = {p for p in P if len(nb(p)) > 2}; P -= J; segs, seen = [], set()
    for p in sorted(P, key=lambda p: len(nb(p))):
        if p in seen: continue
        s = [p]; seen.add(p)
        while True:
            q = [q for q in nb(s[-1]) if q not in seen]
            if not q: break
            s.append(q[0]); seen.add(q[0])
        segs.append(np.array(s, np.float32)[:, ::-1])
    segs = [s for s in segs if len(s) >= 3]
    # at a junction keep the smoothest pair joined; the rest end there
    while True:
        E = [(i, e) for i in range(len(segs)) for e in (0, 1)]; best = None
        pos = np.array([segs[i][0 if e == 0 else -1] for i, e in E]) if E else np.zeros((0, 2)); jp = np.array([p[::-1] for p in J], np.float32).reshape(-1, 2)
        near = np.array([len(jp) and np.abs(jp - p).max(1).min() <= 2 for p in pos], bool)
        for a in np.flatnonzero(near):
            for b in np.flatnonzero(near):
                if a < b and E[a][0] != E[b][0] and np.hypot(*(pos[a] - pos[b])) < 6:
                    c = float(-heading(segs[E[a][0]], E[a][1]) @ heading(segs[E[b][0]], E[b][1]))
                    if c > .75 and (best is None or c > best[0]): best = (c, E[a], E[b])
        if not best: break
        _, (i, e), (j, f) = best; A = segs[i] if e else segs[i][::-1]; B = segs[j][::-1] if f else segs[j]
        segs = [s for k, s in enumerate(segs) if k not in (i, j)] + [np.vstack([A, B])]
    out = []
    for s in segs:
        if len(s) < minlen: continue
        k = min(5, len(s) // 2 * 2 - 1); pad = np.pad(s, ((k // 2,) * 2, (0, 0)), 'edge'); out.append(np.stack([np.convolve(pad[:, d], np.ones(k) / k, 'valid') for d in (0, 1)], 1))
    return out

def heading(s, e, n=6):
    """Unit vector pointing out of end e."""
    a, b = (s[0], s[min(n, len(s) - 1)]) if e == 0 else (s[-1], s[max(-n - 1, -len(s))]); d = a - b; return d / (np.hypot(*d) + 1e-6)

def link(M, F, maxerr=.45):
    ends = [(i, e) for i in range(len(F)) for e in (0, 1)]; pos = np.array([F[i][0 if e == 0 else -1] for i, e in ends]).reshape(-1, 2)
    hop, conf = [], []
    h, w = M.shape[1:]; dy, dx = np.mgrid[-3:4, -3:4]
    for p in pos:
        x = np.clip(np.round(p[0]).astype(int) + dx, 0, w - 1); y = np.clip(np.round(p[1]).astype(int) + dy, 0, h - 1); g = M[2][y, x] + 1e-4
        hop.append([(M[5][y, x] * g).sum() / g.sum(), (M[6][y, x] * g).sum() / g.sum()]); conf.append(g.max())
    hop = np.array(hop).reshape(-1, 2); G = nx.Graph()
    for a in range(len(ends)):
        if conf[a] < .15: continue
        d = np.hypot(*(pos - pos[a] - hop[a]).T)
        for b in np.argsort(d)[:12]:
            if b == a or ends[b][0] == ends[a][0] or conf[b] < .15: continue
            gap = np.hypot(*(pos[b] - pos[a])); err = (d[b] + np.hypot(*(pos[a] - pos[b] - hop[b]))) / 2; lim = maxerr * max(np.hypot(*hop[a]), np.hypot(*hop[b]), 8)
            if err < lim: G.add_edge(a, int(b), weight=1 + 2 * (1 - err / lim))
    mt = nx.max_weight_matching(G); return [(ends[a], ends[b]) for a, b in mt]

def paths(F, L):
    nxt = {}; 
    for a, b in L: nxt[a] = b; nxt[b] = a
    seen, out = set(), []
    def walk(i, e):                                             # enter fragment i at end e
        p = []
        while i not in seen:
            seen.add(i); p.append((i, e)); o = nxt.get((i, 1 - e))
            if o is None: break
            i, e = o
        return p
    for i in range(len(F)):
        for e in (0, 1):
            if i not in seen and (i, e) not in nxt: out.append(walk(i, e))
    for i in range(len(F)):
        if i not in seen: out.append(walk(i, 0))
    return sorted(out, key=len, reverse=True)

def crossing(p, q, F, skip):
    """Fragments lying over the hidden stretch p-q."""
    r = []; d = q - p
    for j, s in enumerate(F):
        if j in skip: continue
        u = (s - p) @ d / (d @ d + 1e-6); v = (s - p) @ np.array([-d[1], d[0]])
        if np.any((np.sign(v[1:]) != np.sign(v[:-1])) & (u[1:] > .02) & (u[1:] < .98)): r.append(j)
    return r

def trace(net, im, scale=1.0, **k):
    """scale: resize first so a strand is ~8-20 px wide. Coordinates come back in the input frame."""
    g = im if scale == 1 else cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    M = maps(net, g); F = fragments(M); L = link(M, F); F = [f / scale for f in F]
    e = lambda t: F[t[0]][0 if t[1] == 0 else -1]
    J = [dict(a=a, b=b, under=crossing(e(a), e(b), F, (a[0], b[0]))) for a, b in L]
    return dict(fragments=F, joins=J, paths=paths(F, L), maps=M)

def draw(im, R, z=2):
    v = cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC); v = cv2.addWeighted(v, .55, np.full_like(v, 255), .45, 0); F = R['fragments']
    q = lambda p: tuple(int(c) for c in np.round(np.asarray(p) * z))
    J = {}
    for j in R['joins']: J[tuple(j['a'])] = j['b']; J[tuple(j['b'])] = j['a']
    for n, P in enumerate(R['paths']):
        col = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[n * 67 % 180, 235, 190 if n % 2 else 140]]]), cv2.COLOR_HSV2BGR)[0, 0]) if len(P) > 1 else (150, 150, 150)
        for i, e in P:
            cv2.polylines(v, [np.int32(np.round(F[i] * z))], False, col, 3, cv2.LINE_AA); o = J.get((i, 1 - e))
            if o:
                a, b = F[i][-1 if e == 0 else 0] * z, F[o[0]][0 if o[1] == 0 else -1] * z; m = max(2, int(np.hypot(*(b - a)) // 5))
                for t in np.linspace(0, 1, m): cv2.circle(v, tuple(int(c) for c in a + (b - a) * t), 1, col, -1, cv2.LINE_AA)
    return v

if __name__ == '__main__':
    w, src, out = sys.argv[1:4]; s = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    im = cv2.imread(src); R = trace(load(w), im, s); cv2.imwrite(out + '.png', draw(im, R))
    json.dump(dict(fragments=[np.round(f, 1).tolist() for f in R['fragments']], joins=R['joins'], paths=R['paths']), open(out + '.json', 'w'))
    print(len(R['fragments']), 'visible fragments,', len(R['joins']), 'joins,', len(R['paths']), 'paths; longest', len(R['paths'][0]) if R['paths'] else 0)
