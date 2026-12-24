import numpy as np, pytest
import build3d as b3, cables as cb, fabric3d as f3, stitches as st, texture as tx

ROPE = ['p3, k6, p3', 'k3, p6, k3'] * 2 + ['p3, c6f, p3', 'k3, p6, k3']
other = lambda R: [r.replace('c6f', 'c6b') for r in R]

def test_which_group_goes_where():
    assert st.cross('c4f') == (2, 2, True, ['k'] * 4) and st.cross('k2') is None
    assert st.cross('2/1 lpc') == (2, 1, True, ['p', 'k', 'k'])  # the two in front are taken aside, the one behind is purled first
    assert st.cross('2/1 rpc') == (1, 2, False, ['k', 'k', 'p'])
    K = cb.chart(ROPE); assert K['crossed'] == [(4, 3, 6, 'l')] and cb.chart(other(ROPE))['crossed'] == [(4, 3, 6, 'r')]
    assert K['step'][4].tolist() == [0] * 3 + [-3] * 3 + [3] * 3 + [0] * 3 and K['arm'][4].tolist() == [0] * 3 + [1] * 3 + [-1] * 3 + [0] * 3          # held in front it goes to the left

def test_flipped_is_the_other_cable():
    a, b = cb.flip(cb.chart(ROPE), 0), cb.chart(other(ROPE)); assert a['crossed'] == b['crossed'] and all((a[k] == b[k]).all() for k in ('face', 'step', 'arm'))

@pytest.mark.parametrize('rows', [ROPE, other(ROPE), ['p1, 2/1 rpc, 2/1 lpc, p1', 'k1, p6, k1'], ['2/2 rc, p2', 'k2, p4', '2| k2, 2/2 rpc', 'p4, k2', 'p2, 2/2 lc', 'p4, k2', '-2| 2/2 lpc, k2', 'k2, p4']])
def test_a_cable_is_one_string_without_a_knot(rows):
    f, K = cb.piece(rows, 2 if len(rows) > 6 else 1, 1 if len(rows) > 2 else 2); X, T, _ = b3.string(f); C = f3.crossings(X, T); J, of, _ = f3.cross_table(f); assert f3.one_strand(X, C) and f3.ravel(J, of) is None

def drawn(K, wrong=None, unit=40., seed=0):
    """Marks as the cable leaves them, moved about a little. wrong: which of the repeats up is crossed the other way"""
    g = np.random.default_rng(seed); b, a = K['face'].shape; M, wide = cb.looks(K); F, _ = cb.looks(cb.flip(K, 0)); P = []
    for j in range(5):
        for x, y, t, q in (F if j == wrong else M):
            if g.random() < min(1, q): P.append((x * unit + g.normal(0, 4), (y + j * b) * .72 * unit + g.normal(0, 4), t + g.normal(0, .15)))
    P = np.array(P); H, W = int(5 * b * .72 * unit), int(wide * unit); return (P[:, :2] - [0, H], P[:, 2] % np.pi, np.ones(len(P)), unit), H, W

def test_right_cable_and_a_wrong_crossing():
    """Checks the reading, not the photo: marks drawn from the model itself. Photos: see NOTES.md"""
    K = cb.chart(ROPE); M, H, W = drawn(K); O = cb.among([M], H, W, {'f': ROPE, 'b': other(ROPE)}); assert O[0][0] == 'f' and O[0][2]['named'] and O[0][2]['sure'] and cb.mistakes(O[0][2]) == []
    M, H, W = drawn(K, wrong=2); R = cb.among([M], H, W, {'f': ROPE})[0][2]; D = cb.mistakes(R); assert len(D) == 1 and abs(-D[0]['at'][1] + H - (2 * 6 + 4.5) * .72 * 40) < 40 and D[0]['row'] == 5

HALF = ['k1, sl1 wyif', 'p2', 'sl1 wyif, k1', 'p2']

def test_where_the_yarn_passes_a_slipped_stitch():
    f = st.knit(3, ['k1, sl1 wyif, k1', 'p1, sl1 wyif, p1', 'k1, sl1, k1', 'p1, sl1, p1']); assert [w for q in f['passed'].values() for _, _, w in q] == ['front', 'back', 'back', 'back']          # in front for the knitter is behind on a wrong side row
    K = cb.chart(HALF); assert K['slip'].tolist() == [[2, 0], [0, 0], [0, 2], [0, 0]] and cb.runs(K) == [(0, 0, 1), (2, 1, 1)]

@pytest.mark.parametrize('rows', [['(sl1, k1) x3', 'p6'], ['(k1, sl1 wyif) x3', 'p6', '(sl1 wyif, k1) x3', 'p6'], ['(k1, sl1 wyif) x3', '(p1, sl1 wyib) x3'], ['k2, sl1, k3', 'k3, sl1, k2', 'p2, sl1, p3', 'k3, sl1, k2', 'k6', 'p6']])
def test_slipped_stitches_are_one_string_without_a_knot(rows):
    f = st.knit(8, ['k8', 'p8'] + [f'k1, {r}, k1' if i % 2 == 0 else f'p1, {r}, p1' for i, r in enumerate(rows * 2)] + ['k8', 'p8']); X, T, _ = b3.string(f); C = f3.crossings(X, T); J, of, _ = f3.cross_table(f); assert f3.one_strand(X, C) and f3.ravel(J, of) is None
    a, b = f3.held(C, lambda p: int(T[int(p)])), f3.held(J, of); assert np.mean([a.get(k) == v for k, v in b.items()]) > .95
