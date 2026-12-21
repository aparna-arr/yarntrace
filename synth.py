"""Synthetic knitting photos with exact yarn labels.

Loops follow x = t/2pi + a sin2t, y = -h cos t. Depth order comes from the stitch type: the lower
half of a loop obeys its own type, the upper half obeys the type of the stitch worked into it.
That one rule gives knit, purl, rib, garter and seed with correct over/under.
"""
import numpy as np, cv2

def smooth_noise(rng, n, k):
    a = rng.normal(size=max(2, int(np.ceil(n / k)) + 3))
    return np.interp(np.arange(n) / k, np.arange(len(a)), a)

def pattern(rng, R, C):
    k = rng.choice(['stock', 'rev', 'garter', 'rib1', 'rib2', 'seed', 'rand'], p=[.4, .13, .15, .08, .08, .08, .08])
    r, c = np.mgrid[0:R, 0:C]
    S = {'stock': np.ones((R, C)), 'rev': -np.ones((R, C)), 'garter': 1 - 2. * (r % 2), 'rib1': 1 - 2. * (c % 2),
         'rib2': 1 - 2. * (c // 2 % 2), 'seed': 1 - 2. * ((r + c) % 2)}.get(k)
    if S is None: S = np.where(rng.random((R // 3 + 1, C // 3 + 1)) < .5, 1., -1.).repeat(3, 0).repeat(3, 1)[:R, :C]
    return k, S

def make(seed, size=320, stitch=None, mistakes=True):
    rng = np.random.default_rng(seed)
    W = stitch or np.exp(rng.uniform(np.log(26), np.log(80)))       # stitch width, px
    asp = rng.uniform(.62, .92); H = asp                             # row height / stitch width
    n = int(size * 1.75 / W) + 4; m = int(size * 1.75 / (W * H)) + 4
    kind, S = pattern(rng, m + 1, n)
    needle = rng.random() < .35
    top = m if not needle else int(rng.integers(m // 2, max(m // 2 + 1, int(m * .8))))
    rad = rng.uniform(.13, .215)                                     # yarn radius / stitch width
    a0 = rng.uniform(.13, .27); h0 = H * .5 + rng.uniform(.75, 1.25) * rad + .06; d = rad * rng.uniform(.9, 1.3)
    jit = rng.uniform(0, .05)
    twisted = np.zeros((m + 1, n), bool); drop = np.zeros((m + 1, n), bool); events = []
    if mistakes and rng.random() < .35:
        for _ in range(rng.integers(1, 5)): twisted[rng.integers(1, m), rng.integers(1, n - 1)] = True
    if mistakes and rng.random() < .25:
        c = rng.integers(2, n - 2); r1 = rng.integers(m // 4, 3 * m // 4); r2 = min(m, r1 + rng.integers(1, 7)); drop[r1:r2, c] = True
    N = max(48, int(W * 5)); t = (np.arange(N) + .5) / N * 2 * np.pi
    P = []
    for r in range(top):
        last = needle and r == top - 1
        up = S[r + 1] if r + 1 < m + 1 else S[r]
        xs, ys, zs = [], [], []
        for c in range(n):
            a = a0 + rng.normal() * jit * .4; h = h0 * (1 + rng.normal() * jit)
            low = np.clip(-np.cos(t) * 2.2 * -1 * .5 + .5, 0, 1)     # 1 near the base, 0 near the head
            sl = np.full(N, S[r, c]); 
            e = np.clip(.5 + t / .5, .5, 1); sl = e * sl + (1 - e) * S[r, max(c - 1, 0)]
            e = np.clip(.5 + (2 * np.pi - t) / .5, .5, 1); sl = e * sl + (1 - e) * S[r, min(c + 1, n - 1)]
            s = low * sl + (1 - low) * up[c]
            x = t / (2 * np.pi) + a * np.sin(2 * t); y = -h * np.cos(t); z = -s * d * np.cos(2 * t)
            if twisted[r, c]:
                g = np.exp(-((np.abs(t - np.pi) - 2.15) / .5) ** 2)
                x = x + np.sign(np.pi - t) * g * .30; z = z + np.sign(np.pi - t) * g * rad * .6
            if drop[r, c]:
                x = t / (2 * np.pi); y = -h + .12 * h * (1 - np.cos(t)) + .03 * np.sin(3 * t); z = np.zeros(N) - d * .3
            elif last:                                               # live loop sitting on the needle
                w = np.clip((y + h * .2) / h, 0, 1); y = y + w * H * .45
                z = z * (1 - w) + w * np.cos(t / 2) * rad * 3.2
            xs.append(x + c + rng.normal() * jit * .5); ys.append(y + r * H + rng.normal() * jit * .4); zs.append(z)
        p = np.stack([np.concatenate(v) for v in (xs, ys, zs)], 1)
        k = np.hanning(2 * (N // 14) + 1); k /= k.sum()              # smooth joins between stitches
        p = np.stack([np.convolve(np.pad(p[:, i], len(k) // 2, 'edge'), k, 'valid') for i in range(3)], 1)
        P.append(p)
    ny = (top - 1) * H + h0 + H * .1
    # fabric -> image: centre, bend, rotate, perspective
    cx, cy = n / 2 + rng.uniform(-1, 1), (m * H / 2 if not needle else ny - rng.uniform(.0, .3) * size / W)
    th = rng.normal() * .35 if rng.random() < .7 else rng.uniform(-np.pi, np.pi); ph = rng.uniform(0, 6.3, 4); am = rng.uniform(0, .5, 2); fr = rng.uniform(.15, .6, 2)
    persp = rng.normal(size=2) * .10 / (size / W)
    def warp(p):
        x, y = p[:, 0] - cx, p[:, 1] - cy
        x, y = x + am[0] * np.sin(fr[0] * y + ph[0]), y + am[1] * np.sin(fr[1] * x + ph[1])
        x, y = x * np.cos(th) - y * np.sin(th), x * np.sin(th) + y * np.cos(th)
        q = 1 / np.clip(1 + persp[0] * x + persp[1] * y, .5, 2)
        return np.stack([x * W * q + size / 2, -y * W * q + size / 2, p[:, 2] * W * q], 1), q
    zbuf = np.full((size, size), -1e9, np.float32); own = np.full((size, size), -1, np.int32); U = np.zeros((size, size), np.float32)
    pts, tang, rr, rowid = [], [], [], []
    for r, p in enumerate(P):
        q, sc = warp(p); g = np.gradient(q, axis=0); L = np.hypot(g[:, 0], g[:, 1]) + 1e-6
        pts.append(q); tang.append(g[:, :2] / L[:, None]); rr.append(rad * W * sc * (1 + .06 * smooth_noise(rng, len(p), N / 3))); rowid.append(np.full(len(p), r))
    pts = np.concatenate(pts); tang = np.concatenate(tang); rr = np.concatenate(rr); rowid = np.concatenate(rowid)
    us = np.linspace(-1, 1, int(rad * W * 2 * 1.7) + 5)
    keep = np.all((pts[:, :2] > -30) & (pts[:, :2] < size + 30), 1); idx = np.nonzero(keep)[0]
    X = pts[idx, 0, None] - us * rr[idx, None] * tang[idx, 1, None]; Y = pts[idx, 1, None] + us * rr[idx, None] * tang[idx, 0, None]
    Z = pts[idx, 2, None] + rr[idx, None] * np.sqrt(1 - us ** 2)
    xi, yi = np.round(X).astype(int), np.round(Y).astype(int); ok = (xi >= 0) & (yi >= 0) & (xi < size) & (yi < size)
    f = yi[ok] * size + xi[ok]; z = Z[ok]; o = np.broadcast_to(idx[:, None], X.shape)[ok]; u = np.broadcast_to(us, X.shape)[ok]
    s = np.argsort(z, kind='stable'); zbuf.flat[f[s]] = z[s]; own.flat[f[s]] = o[s]; U.flat[f[s]] = u[s]
    # needle
    ndl = np.zeros((size, size), bool); nshade = np.zeros((size, size), np.float32)
    if needle:
        line, _ = warp(np.stack([np.linspace(-3, n + 3, 4000), np.full(4000, ny), np.zeros(4000)], 1)); nr = rng.uniform(.16, .3) * W
        g = np.gradient(line[:, :2], axis=0); g /= np.hypot(*g.T)[:, None] + 1e-6; v = np.linspace(-1, 1, int(nr * 4) + 5)
        X = line[:, 0, None] - v * nr * g[:, 1, None]; Y = line[:, 1, None] + v * nr * g[:, 0, None]; Z = line[:, 2, None] + nr * np.sqrt(1 - v ** 2) * .5 + 0 * X
        xi, yi = np.round(X).astype(int), np.round(Y).astype(int); ok = (xi >= 0) & (yi >= 0) & (xi < size) & (yi < size)
        ok[ok] = Z[ok] > zbuf[yi[ok], xi[ok]]
        ndl[yi[ok], xi[ok]] = True; nshade[yi[ok], xi[ok]] = np.broadcast_to(v, X.shape)[ok]; own[ndl] = -1; zbuf[ndl] = 0
    img = shade(rng, size, own, U, zbuf, tang, rr, rowid, W, rad, ndl, nshade, N)
    return img, labels(size, own, U, pts, tang, rr, rowid, W, rad), dict(kind=kind, W=W, needle=needle)

def shade(rng, size, own, U, zbuf, tang, rr, rowid, W, rad, ndl, nshade, N):
    m = own >= 0; o = np.where(m, own, 0); T = tang[o]
    arc = np.arange(len(rr)) * (W * 2.6 / N)                                # rough arc length, px
    ply = rng.integers(2, 5); tw = rng.uniform(.5, 1.6) * rng.choice([-1, 1]) / (rad * W)
    phi = np.arcsin(np.clip(U, -1, 1)); w = ply * (phi + tw * arc[o]) ; dep = rng.uniform(.1, .8) * (rng.random() < .9)
    un = np.clip(U + dep * np.sin(w) * .8, -1, 1); nz = np.sqrt(1 - un ** 2 * .95)
    nx, ny = -un * T[..., 1], un * T[..., 0]
    l = rng.normal(size=3); l[2] = abs(l[2]) + .8; l /= np.linalg.norm(l)
    lam = np.clip(nx * l[0] + ny * l[1] + nz * l[2], 0, None); amb = rng.uniform(.25, .6)
    sh = amb + (1 - amb) * lam; sh *= 1 - dep * .5 * (np.cos(w) < -.75)
    zz = np.where(own >= 0, zbuf, -rad * W * 2.5); zz = np.maximum(zz, -rad * W * 2.5).astype(np.float32); b = cv2.GaussianBlur(zz, (0, 0), rad * W * .9)
    sh *= np.clip(1 + (zz - b) / (rad * W) * rng.uniform(.15, .5), .25, 1.25)
    hsv = np.uint8([[[rng.integers(0, 180), int(255 * rng.beta(1.6, 1.6)), int(255 * rng.uniform(.22, 1))]]]); base = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0] / 255.
    col = np.tile(base, (len(rr), 1))
    v = rng.random()
    if v < .3:                                                              # variegated
        c2 = rng.random((4, 3)); k = np.abs(smooth_noise(rng, len(rr), N * rng.uniform(.6, 6))); j = (smooth_noise(rng, len(rr), N * 4) * 1.5).astype(int) % 4
        k = np.clip(k, 0, 1)[:, None]; col = col * (1 - k) + c2[j] * k
    elif v < .45:                                                           # stripes
        c2 = rng.random(3); q = rng.integers(1, 5); col[(rowid // q) % 2 == 1] = c2
    A = col[o]
    if rng.random() < .4: A = A * (1 + rng.uniform(.05, .3) * cv2.GaussianBlur(rng.normal(size=(size, size, 1)).astype(np.float32), (0, 0), .8)[..., None] * 2)
    im = A * sh[..., None]
    bg = rng.random(3) * rng.uniform(.05, .9) if rng.random() < .5 else base * rng.uniform(.05, .35)
    B = np.ones((size, size, 3)) * bg + cv2.GaussianBlur(rng.normal(size=(size, size, 3)).astype(np.float32), (0, 0), rng.uniform(1, 12)) * .2
    im = np.where(m[..., None], im, B)
    if ndl.any():
        nc = np.array([.45, .65, .8]) * rng.uniform(.6, 1.2) if rng.random() < .5 else (rng.random(3) if rng.random() < .4 else np.ones(3) * rng.uniform(.5, .85))
        v = nc * (.45 + .6 * np.sqrt(1 - nshade ** 2))[..., None] + (np.exp(-((nshade + .3) / .15) ** 2) * rng.uniform(0, .5))[..., None]
        im = np.where(ndl[..., None], v, im)
    im = np.clip(im, 0, 1).astype(np.float32)
    if rng.random() < .75:                                                  # fuzz
        ys, xs = np.nonzero(m); lay = im.copy()
        if len(ys):
            for i in rng.integers(0, len(ys), int(size * size / 400 * rng.uniform(.2, 2.5))):
                ang = rng.uniform(0, 6.28); L = rng.uniform(.1, .45) * W; bend = rng.normal() * .8
                q = np.array([[xs[i] + L * s * np.cos(ang + bend * s), ys[i] + L * s * np.sin(ang + bend * s)] for s in np.linspace(0, 1, 6)])
                cv2.polylines(lay, [np.int32(q * 8)], False, tuple(float(c) for c in np.clip(im[ys[i], xs[i]] * rng.uniform(.9, 1.5), 0, 1)), 1, cv2.LINE_AA, 3)
        k = rng.uniform(.2, .7); im = im * (1 - k) + lay * k
    g = np.linspace(-1, 1, size); G = 1 + rng.normal() * .15 * g[None] + rng.normal() * .15 * g[:, None]; im = im * G[..., None]
    im = np.clip(im, 0, 1) ** rng.uniform(.7, 1.4); im = im * (1 + rng.normal(size=3) * .06)
    im = cv2.GaussianBlur(im.astype(np.float32), (0, 0), rng.uniform(.4, 1.0 + W / 50))
    im = np.clip(im + rng.normal(size=im.shape) * rng.uniform(0, .035), 0, 1); im = np.uint8(im * 255)
    if rng.random() < .6: im = cv2.imdecode(cv2.imencode('.jpg', im, [1, int(rng.integers(45, 95))])[1], 1)
    return im

def labels(size, own, U, pts, tang, rr, rowid, W, rad):
    """runs: visible stretches of yarn, in yarn order. links[i]: run i continues, hidden, into run i+1."""
    p = np.round(pts[:, :2]).astype(int); inside = np.all((p >= 0) & (p < size), 1)
    vis = np.zeros(len(p), bool); q = p[inside]; o = own[q[:, 1], q[:, 0]]; i = np.nonzero(inside)[0]
    step = np.median(np.hypot(*np.diff(pts[:, :2], axis=0).T)); tol = int(1.2 * rad * W / max(step, 1e-3)) + 2
    vis[i] = (o >= 0) & (np.abs(o - i) < tol)
    runs, prev = [], None; b = np.flatnonzero(np.diff(np.r_[0, vis.astype(int), 0])); b = b.reshape(-1, 2)
    segs = []
    for s, e in b:                                                          # split at row ends, close tiny gaps
        if segs and rowid[segs[-1][0]] == rowid[s] and s - segs[-1][1] < tol // 3 and inside[segs[-1][1]:s].all(): segs[-1][1] = e
        else: segs.append([s, e])
    segs = [x for x in segs if np.hypot(*np.diff(pts[x[0]:x[1], :2], axis=0).T).sum() > .5 * rad * W]
    link = [k + 1 < len(segs) and rowid[segs[k][0]] == rowid[segs[k + 1][0]] and bool(inside[segs[k][1]:segs[k + 1][0]].all()) for k in range(len(segs))]
    cen = np.zeros((size, size), np.uint8)
    end = np.zeros((size, size), np.float32); hop = np.zeros((2, size, size), np.float32); hw = np.zeros((size, size), np.float32)
    lines = [pts[s:e, :2].astype(np.float32) for s, e in segs]
    for L in lines: cv2.polylines(cen, [np.int32(np.round(L * 8))], False, 1, 1, cv2.LINE_8, 3)
    yy, xx = np.mgrid[0:size, 0:size]; R = max(2.5, .55 * rad * W)
    for k, l in enumerate(link):
        if not l: continue
        a, b_ = lines[k][-1], lines[k + 1][0]
        for u, v in ((a, b_), (b_, a)):
            x0, x1, y0, y1 = [int(np.clip(c, 0, size)) for c in (u[0] - 3 * R, u[0] + 3 * R + 1, u[1] - 3 * R, u[1] + 3 * R + 1)]
            g = np.exp(-((xx[y0:y1, x0:x1] - u[0]) ** 2 + (yy[y0:y1, x0:x1] - u[1]) ** 2) / (2 * (R / 1.7) ** 2)); w = g > np.maximum(end[y0:y1, x0:x1], .25)
            end[y0:y1, x0:x1] = np.maximum(end[y0:y1, x0:x1], g); hw[y0:y1, x0:x1][w] = 1
            hop[0, y0:y1, x0:x1][w] = (v - u)[0]; hop[1, y0:y1, x0:x1][w] = (v - u)[1]
    m = own >= 0; T = tang[np.where(m, own, 0)]
    return dict(yarn=m, cen=cen, prof=np.where(m, 1 - np.abs(U), 0).astype(np.float32), end=end, hop=hop, hw=hw,
                ori=np.stack([T[..., 0] ** 2 - T[..., 1] ** 2, 2 * T[..., 0] * T[..., 1]]).astype(np.float32) * m, runs=lines, link=link)

if __name__ == '__main__':
    import sys, time; t = time.time(); tiles = []
    for s in range(12):
        im, L, info = make(s); v = im.copy(); v = cv2.addWeighted(v, .5, np.full_like(v, 255), .5, 0)
        for i, l in enumerate(L['runs']):
            cv2.polylines(v, [np.int32(l)], False, (0, 0, 220), 2)
            if L['link'][i]: cv2.line(v, tuple(np.int32(l[-1]).tolist()), tuple(np.int32(L['runs'][i + 1][0]).tolist()), (220, 90, 0), 2)
        cv2.putText(im, info['kind'], (4, 16), 0, .5, (0, 255, 255), 1); tiles.append(np.vstack([im, v]))
    print((time.time() - t) / 12, 's each'); cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[:6]), np.hstack(tiles[6:])]))
