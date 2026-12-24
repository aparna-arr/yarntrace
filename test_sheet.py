"""The bent sheet on marks a built fabric would show. Nothing is trained on it."""
import numpy as np, torch
import sheet as sh, texture as tx, written as wr
from test_texture import shown
from test_written import F, piece

def bent(M, k=.04):
    """The marks as a photo of a gathered fabric would show them"""
    c, a, w, p, H, W = M; f = lambda c: c + np.c_[k * W * np.sin(c[:, 1] / H * 3), k * H * np.sin(c[:, 0] / W * 3)]; d = np.c_[np.cos(a), np.sin(a)]; e = f(c + d) - f(c - d); return f(c), np.arctan2(e[:, 1], e[:, 0]), w, p, H, W

def test_one_sheet_follows_a_bent_fabric_and_no_stitch_looks_wrong():
    M = bent(shown(piece(F))); R = wr.among([M[:4]], *M[4:], {'steps': F})[0][2]; S = sh.whole(R, *M[4:]); D = sh.against(S); assert R['sure'] and len(D) > 100 and not [g for v, g, _ in sh.wrong(D) if v > wr.SURE]
    k = np.array([[4.5, 6.5], [9.5, 9.5]]) + S['start']; xy, _ = S['place'](k); assert np.hypot(*(xy[1] - xy[0])) > 3 * S['P']

def test_splines_and_their_slopes():
    x = np.linspace(0, 5, 41); f, d = sh.spline(x, 8); e = 1e-5; assert np.allclose(f.sum(1), 1) and np.allclose(d.sum(1), 0, atol=1e-9) and np.allclose((sh.spline(x + e, 8)[0] - sh.spline(x - e, 8)[0]) / 2 / e, d, atol=1e-4)

def test_garter_rows_rest_closer_than_plain_ones():
    G = np.array([[0], [1]]); assert np.allclose(np.exp(sh.rests(G)), .5) and np.allclose(np.exp(sh.rests(np.zeros((4, 4), int))), .68)

def test_many_wrong_stitches_in_one_place_are_no_slip():
    D = {(x, y): -5. for x in range(12) for y in range(12)}; D[5, 5] = D[6, 5] = 7.; (v, g, ordinary), = sh.wrong(D); assert v == 8 and g == [(5, 5), (6, 5)] and ordinary
    for x in range(3, 7): D[x, 6] = D[x, 7] = 7.
    assert not sh.wrong(D)[0][2]
