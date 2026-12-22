"""Joins legs across the hidden parts, for the smooth (knit) side.

A knit loop is a V. Its two legs meet at the bottom and part at the top, where the yarn passes behind the next row; between
two Vs the legs part at the bottom, where the yarn passes behind the row below. So two neighbouring legs that lean opposite
ways are joined at the ends that point AWAY from each other. This holds whichever way up the photo is.
"""
import numpy as np, networkx as nx
from scipy.spatial import cKDTree

def axis(ang, c, i, reach):
    """Column direction near leg i: halfway between the two leans (mean of doubled angles)."""
    k = np.exp(-((c - c[i]) ** 2).sum(1) / (2 * reach ** 2)); return np.angle((k * np.exp(2j * ang)).sum()) / 2

def join(F, w, reach=6., col=None, pitch=None):
    """F: legs as polylines. Returns [(leg, end, leg, end)], each end used once. col, pitch: column direction and stitch width, if known."""
    if len(F) < 2: return []
    a, b = np.array([f[0] for f in F]), np.array([f[-1] for f in F]); c = (a + b) / 2; d = b - a; L = np.hypot(*d.T); ang = np.arctan2(d[:, 1], d[:, 0]); G = nx.Graph(); size = np.median(L)
    ax = np.full(len(F), col) if col is not None else np.array([axis(ang, c, i, reach * w) for i in range(len(F))])
    for i, near in enumerate(cKDTree(c).query_ball_point(c, 1.75 * size if pitch is None else pitch)):
        for j in (j for j in near if j > i):
            m = np.angle(np.exp(2j * ax[i]) + np.exp(2j * ax[j])) / 2; v = np.array([np.cos(m), np.sin(m)]); u = np.array([-v[1], v[0]]); g = c[j] - c[i]
            du, dv = abs(g @ u), abs(g @ v)
            if pitch is None and (du > 1.6 * size or dv > .6 * size or du < .4 * w): continue
            if pitch is not None and not (.2 * pitch < du < .85 * pitch and dv < .35 * pitch): continue
            li, lj = (np.angle(np.exp(2j * (ang[k] - m))) / 2 for k in (i, j))
            if li * lj >= 0 or abs(li) + abs(lj) < .25: continue  # must lean opposite ways
            ei = [F[i][0], F[i][-1]]; ej = [F[j][0], F[j][-1]]
            up = lambda q: q @ v; ti, tj = int(up(ei[1]) > up(ei[0])), int(up(ej[1]) > up(ej[0]))
            hi, lo = (np.hypot(*(ei[ti] - ej[tj])), np.hypot(*(ei[1 - ti] - ej[1 - tj]))); p, q = (ti, tj) if hi > lo else (1 - ti, 1 - tj)
            G.add_edge((i, p), (j, q), weight=2.5 - du / size - 1.5 * dv / size if pitch is None else 2. - 2 * abs(du / pitch - .5) - 2 * dv / pitch)
    return [(*x, *y) for K in nx.connected_components(G) for x, y in nx.max_weight_matching(G.subgraph(K).copy())]          # piece by piece: the same answer as all at once, much faster

def score(F, J, truth, links, w):
    """Of the true join ends: how many are joined to the right leg end, to a wrong one, or to nothing. And legs found."""
    from score import dense
    P = [dense(f) for f in F]; near = {}
    for k, t in enumerate(truth):
        t = dense(t); u = np.gradient(t, axis=0); u /= np.hypot(*u.T)[:, None]; best = (0, None)
        for i, f in enumerate(P):
            D = np.hypot(*(t[:, None] - f[None]).transpose(2, 0, 1)); g = np.gradient(f, axis=0); g /= np.hypot(*g.T)[:, None] + 1e-9
            hit = ((D.min(1) < .4 * w) & (np.abs((g[D.argmin(1)] * u).sum(1)) > .85)).mean()
            if hit > best[0] and len(f) <= 1.6 * len(t): best = (hit, i)
        if best[0] >= .6: i = best[1]; near[k] = (i, int((P[i][-1] - P[i][0]) @ (t[-1] - t[0]) < 0))
    to = {}
    for a, b, c, d in J: to[(a, b)] = (c, d); to[(c, d)] = (a, b)
    r = dict(legs=len(near), of_legs=len(truth), right=0, wrong=0, none=0)
    for a, b, c, d in links:
        if a not in near or c not in near: r['none'] += 1; continue
        x, y = ((near[k][0], e ^ near[k][1]) for k, e in ((a, b), (c, d))); got = [to.get(x), to.get(y)]
        r['right' if got[0] == y else 'none' if got == [None, None] else 'wrong'] += 1
    return r
