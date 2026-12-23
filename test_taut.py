"""Lace pulled tight is still the same fabric, a bar is two strands, and the string can be moved onto the yarn."""
import numpy as np, taut, lace
from scipy.spatial import cKDTree

def mesh(name='ssk, yo', across=(1.9, 0.), up=(.1, 2.1), ratio=6.6):
    a, rows = lace.KNOWN[name]; return taut.tile(name, a, rows, across, up, ratio)

def test_no_strand_passes_another_while_pulling_tight():
    """So the crossings stay those of the pattern. Early on, while the yarn is still thin, each move is looked at; after that strands stay further apart than one move can take them."""
    from relax import passes
    for name in ('ssk, yo', 'yo, k2tog'):
        a, rows = lace.KNOWN[name]; C, K, dx, dy = taut.repeat(a, rows); A, B = np.array([6.3, 0.]), np.array([.3, 7.]); last = [None]; hits, near = [], []
        def watch(r, C):
            P = taut.sheet(C, np.r_[A, 0], np.r_[B, 0], 2, 3); X = np.concatenate([p for p, _ in P]); row = np.repeat(np.arange(len(P)), [len(p) for p, _ in P]); whole = row[:-1] == row[1:]
            if r < 300 and r % 5 and len(last[0]) == len(X): hits.extend((r, i, j) for i, j in passes(last[0], X) if whole[i] and whole[j])
            elif r % 50 == 0 and r >= 300: near.append(min(cKDTree(X[row != k]).query(X[row == k])[0].min() for k in range(2, 4)))
            last[0] = X
        taut.pull(C, K, dx, dy, A, B, rounds=1200, tight=taut.hard(rows), watch=watch); assert not hits and min(near) > .5, (name, hits[:3], near)

def test_a_bar_is_two_strands():
    """Up through the middle of a bar, from hole to hole, two strands are crossed; loose build had them apart."""
    f, X, T, M = lace.lay('ssk, yo', 5, 4, *mesh()); M = M if isinstance(M, dict) else dict(enumerate(M)); H = np.array(list(M.values()), float)[:, :2]; c = H[np.argmin(np.linalg.norm(H - H.mean(0), axis=1))]; d = H - c; q = c + d[np.argmin(np.where(d[:, 1] > .3 * np.abs(d).max(), np.abs(d[:, 0]) * 3 + d[:, 1], 9e9))]
    s = np.linspace(0, 1, 200)[:, None]; line = c + s * (q - c); n = 0; e = q - c
    for a, b in zip(X[:-1, :2], X[1:, :2]):
        v = b - a; D = e[0] * v[1] - e[1] * v[0]
        if abs(D) < 1e-12 or np.linalg.norm(v) > .5: continue
        w = a - c; t, u = (w[0] * v[1] - w[1] * v[0]) / D, (w[0] * e[1] - w[1] * e[0]) / D; n += 0 <= t <= 1 and 0 <= u < 1
    assert n == 2, n

def test_the_string_moves_onto_the_yarn():
    """A row of strands laid a bit beside the marks where the yarn is."""
    import cv2
    m = np.zeros((300, 300), np.uint8); zone = np.ones((300, 300), bool); unit = 60.
    for y in range(40, 300, 60): cv2.line(m, (0, y), (299, y), 1, 14)
    X = np.concatenate([np.c_[np.linspace(10, 290, 120), np.full(120, y + 14.), np.zeros(120)] for y in range(40, 300, 60)]); ok = np.ones(len(X), bool); before = taut.astray(X, ok, m > 0, zone, unit); after = taut.astray(taut.settle(X, ok, m > 0, zone, unit), ok, m > 0, zone, unit); assert before[0] > .8 and after[0] < .05 and after[1] < before[1], (before, after)

def test_photos_of_one_piece_are_weighed_together(monkeypatch):
    """One photo is too close to call, two that lean the same way are not; a photo with no grid of holes doesn't count."""
    net = {'a': dict(zip(('ssk, yo', 'k2tog, yo'), (3., 0.))), 'b': dict(zip(('ssk, yo', 'k2tog, yo'), (1., -3.)))}; monkeypatch.setattr(lace, 'trace', lambda _, im: None if im == 'c' else dict(all=[(m, 0) for m in net[im]], seen=(0, 0), holes=0, grid=(0, 0, 0, 0)))
    monkeypatch.setattr(lace, 'pulled', lambda im, F, s, H, at, t, u, names: [dict(name=m, ratio=3.4, net=net[im][m]) for m in names]); assert lace.together(None, ['a', 'b', 'c']) == ([('ssk, yo', 4.), ('k2tog, yo', -3.)], 7., 2)
