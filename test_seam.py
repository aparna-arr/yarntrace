"""Ribbing with plain knitting above or below it: the built marks of such a piece are read back with the right columns, and nothing else is taken for one."""
import numpy as np, pytest
import seam, texture as tx
from test_texture import shown

def piece(below, k, m, n=(9, 9), wide=12):
    rib = (np.mgrid[:n[0], :wide][1] % m >= k).astype(int); return np.concatenate([rib, 0 * rib] if below else [0 * rib, rib])

def sunk(f, k, m, below, P=30., wide=.5):
    """As shown, but the ribbing is drawn together: its knit columns are half a stitch wider and hide most of the purl ones, at the same width of a repeat."""
    c, a, w, p, H, W = shown(f, P, turn=0.); u = c[:, 0] / W * f.shape[1] % m; rib = (-c[:, 1] > H / 2) == below; knit = rib & (u < k); c = c + 0; a = a + 0; q = (k + wide) / k
    c[knit, 0] += ((u[knit] - k / 2) * (q - 1)) * W / f.shape[1]; a[knit] = np.arctan2(np.sin(a[knit]), np.cos(a[knit]) * q); K = ~rib | knit | (np.random.default_rng(3).random(len(c)) < .2); return c[K], a[K], w[K], p, H, W

def right(R, below, k, m):
    assert R and (R['seam']['m'], R['seam']['k'], R['seam']['below']) == (m, k, below); F, j = R['faces'], R['seam']['row']; rib, plain = (F[:j], F[j:]) if below else (F[j:], F[:j]); assert not plain.any() and (rib == rib[0]).all() and len(rib) > 5 and len(plain) > 5
    i = R['start'][0] + np.arange(F.shape[1]) + .5; x = R['place'](np.c_[i, 0 * i + R['start'][1] + (j - 3 if below else j + 3)])[0][:, 0]; return x, rib[0], len(R['X']) == len(R['inside']) and R['inside'].mean() > .7

@pytest.mark.parametrize('below', [True, False])
def test_ribbing_joined_to_plain_knitting(below): c, a, w, p, H, W = sunk(piece(below, 1, 2), 1, 2, below); assert right(seam.read(c, a, w, p, H, W), below, 1, 2)[2]

@pytest.mark.parametrize('below, k, m', [(True, 1, 2), (True, 2, 4), (True, 3, 5)])
def test_the_plain_columns_count_the_ribbing(below, k, m):
    c, a, w, p, H, W = sunk(piece(below, k, m, wide=15), k, m, below); S = seam.counted(c, a, w, p, H, W); assert S; x, rib, ok = right(seam.read(c, a, w, p, H, W, S), below, k, m); assert ok
    u = x / W * 15; I = (u > .7) & (u < 14.3) & (np.abs(u % 1 - .5) < .3); assert I.sum() > 4 and ((np.floor(u[I]) % m >= k) == rib[I]).mean() > .8          # knit and purl in the right places

@pytest.mark.parametrize('size', [1.4, 1.65])
def test_a_size_taken_from_the_wide_ribs_is_put_right(size):
    c, a, w, p, H, W = sunk(piece(True, 1, 2, n=(12, 12)), 1, 2, True); S = seam.counted(c, a, w, p * size, H, W); assert S and (S['m'], S['k'], S['below']) == (2, 1, True)

@pytest.mark.parametrize('f', [np.zeros((18, 12), int), piece(True, 1, 2)[:9].repeat(2, 0), piece(True, 3, 6)[:9].repeat(2, 0), np.ones((18, 12), int), np.concatenate([np.zeros((9, 12), int), np.ones((9, 12), int)])], ids=['plain', 'k1p1', 'k3p3', 'purl', 'plain below purl'])
def test_no_seam_where_there_is_none(f): x = shown(f, turn=1.); assert seam.find(*x) is None and seam.counted(*x) is None
