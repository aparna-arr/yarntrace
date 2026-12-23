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

@pytest.mark.parametrize('below, k, m', [(True, 1, 2), (False, 1, 2)])
def test_ribbing_joined_to_plain_knitting(below, k, m):
    f = piece(below, k, m); c, a, w, p, H, W = sunk(f, k, m, below); R = seam.read(c, a, w, p, H, W); assert R and (R['seam']['m'], R['seam']['k'], R['seam']['below']) == (m, k, below)
    F, j = R['faces'], R['seam']['row']; rib, plain = (F[:j], F[j:]) if below else (F[j:], F[:j]); assert not plain.any() and (rib == rib[0]).all() and abs(rib.mean() - (m - k) / m) < .15 and len(rib) > 5 and len(plain) > 5
    assert len(R['X']) == len(R['inside']) and R['inside'].mean() > .7

@pytest.mark.parametrize('f', [np.zeros((18, 12), int), piece(True, 1, 2)[:9].repeat(2, 0), piece(True, 3, 6)[:9].repeat(2, 0), np.ones((18, 12), int), np.concatenate([np.zeros((9, 12), int), np.ones((9, 12), int)])], ids=['plain', 'k1p1', 'k3p3', 'purl', 'plain below purl'])
def test_no_seam_where_there_is_none(f): assert seam.find(*shown(f, turn=1.)) is None
