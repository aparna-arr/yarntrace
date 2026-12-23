"""areas.py on marks strewn as the measured tables say, over a net whose stitches are known."""
import os
os.environ.setdefault('YARN_CORES', '1')
import numpy as np
import areas, texture as tx

D = areas.tables(); P = 30.

def marks(face, H, W, seed=0, each=5, tilt=0.):
    """face(column, row): state (areas.STATES) of a stitch; rows of garter and seed are lower. All columns of a photo must have the same row heights: seams run along the rows, or the textures are as high."""
    g = np.random.default_rng(seed); C, A = [], []; y, j = 0., 0
    while y < H:
        s = [face(i, j) for i in range(int(W / P) + 1)]; h = areas.HIGH[areas.STATES[s[0]][0]] * P
        for i, q in enumerate(s):
            t, first = areas.STATES[q]; r = areas.ROWS[t]; row = 0 if r == 1 else (j + first + (i if t == 'seed' else 0)) % 2; T = np.exp(D[t][:, row * tx.NY:(row + 1) * tx.NY]); k = g.choice(T.size, g.poisson(each), p=(T / T.sum()).ravel()); b, v, u = np.unravel_index(k, T.shape); C.append(np.c_[(i + (u + g.random(len(k))) / tx.NX) * P, y + (v + g.random(len(k))) / tx.NY * h]); A.append((b + g.random(len(k))) / tx.NA * np.pi)
        y += h; j += 1
    c = np.concatenate(C) - [0, H]; a = np.concatenate(A); m = np.array([W, -H]) / 2; R = np.array([[np.cos(tilt), np.sin(tilt)], [-np.sin(tilt), np.cos(tilt)]]); c = (c - m) @ R + m; I = (c[:, 0] > 0) & (c[:, 0] < W) & (c[:, 1] < 0) & (c[:, 1] > -H); return c[I], (a[I] + tilt) % np.pi, np.ones(I.sum())

def read(face, H=400, W=420, **k): c, a, w = marks(face, H, W, **k); return areas.read(c, a, w, P, H, W, D)

def right(R, face, wanted):
    """Share of stitches with the wanted texture, by where they lie in the photo."""
    x = [R['place'](np.array([[i + R['start'][0] + .5, j + R['start'][1] + .5]]))[0][0] * [1, -1] for (j, i), s in np.ndenumerate(R['states']) if s >= 0]; s = [areas.STATES[s][0] for s in R['states'].ravel() if s >= 0]; return np.mean([wanted(*q) == t for q, t in zip(x, s)])

def test_garter_above_plain():
    R = read(lambda i, j: 0 if j < 10 else 2); assert R and set(R['ahead']) == {'knit', 'garter'}; assert right(R, None, lambda x, y: 'knit' if y > 400 - 10 * .65 * P else 'garter') > .93
    assert min(R['ahead'].values()) > areas.SURE; assert 'plain knitting' in areas.told(R)['name'] and 'garter stitch' in R['name']

def test_seed_below_plain():
    R = read(lambda i, j: 4 if j < 12 else 0); assert R and set(R['ahead']) == {'knit', 'seed'}; assert right(R, None, lambda x, y: 'seed' if y > 400 - 12 * .5 * P else 'knit') > .93

def test_purl_beside_plain_tilted():
    R = read(lambda i, j: 0 if i < 7 else 1, tilt=np.radians(8)); assert R and set(R['ahead']) == {'knit', 'purl'}

def test_seed_beside_garter():
    R = read(lambda i, j: 4 if i < 6 else 2); assert R and set(R['ahead']) == {'seed', 'garter'}; assert right(R, None, lambda x, y: 'seed' if x < 6 * P else 'garter') > .93

def test_one_texture_is_one():
    for s in (0, 1, 2, 4):
        assert read(lambda i, j: s) is None, areas.STATES[s]

def test_faces_of_garter_alternate():
    R = read(lambda i, j: 0 if j < 10 else 2); F, X = R['faces'], R['states']; top = np.isin(X, (2, 3)).all(1) if np.isin(X, (2, 3)).all(1).any() else np.isin(X, (2, 3)).mean(1) > .8; f = F[top].mean(1) > .5; assert (f[1:] != f[:-1]).all(); assert (F[X == 0] == 0).all()

def test_one_strand():
    import fabric3d
    R = read(lambda i, j: 0 if j < 10 else 2); assert np.isfinite(R['X']).all(); assert (np.diff(R['T']) >= 0).all() or len(R['T']) == len(R['X'])

def test_unclear_bumps_are_not_named():
    A = dict(texture='seed', stitches=40, ahead=10., middle=np.array([5., 9.])); B = dict(texture='knit', stitches=40, ahead=99., middle=np.array([50., 9.]))
    R = areas.told(dict(share=.8, bumps=99., ahead={'seed': 10., 'knit': 99.}, areas=[A, B])); assert "can't tell which pattern" in R['name'] and 'seed' not in R['name']
    assert areas.told(dict(share=.8, ahead={'seed': 10., 'purl': 99.}, areas=[A, dict(B, texture='purl')])) is None; assert areas.told(dict(share=.3, ahead={'seed': 99., 'knit': 99.}, areas=[A, B])) is None
