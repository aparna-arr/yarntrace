import numpy as np, pytest
import build3d as b3, cables as cb, fabric3d as f3, stitches as st, texture as tx

ROPE = ['p3, k6, p3', 'k3, p6, k3'] * 2 + ['p3, c6f, p3', 'k3, p6, k3']
other = lambda R: [r.replace('c6f', 'c6b') for r in R]

def test_which_group_goes_where():
    assert st.cross('c4f') == (2, 2, True, ['k'] * 4, 0, False) and st.cross('k2') is None
    assert st.cross('2/1 lpc') == (2, 1, True, ['p', 'k', 'k'], 0, False)  # the two in front are taken aside, the one behind is purled first
    assert st.cross('2/1 rpc') == (1, 2, False, ['k', 'k', 'p'], 0, False)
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
    S, none = cb.faults(dict(R, sure=False), H, W); assert none is None and [round(x['at'][1] - D[0]['at'][1], -2) for x in cb.doubtful(S)] == [0]          # not sure: only a place to look at

def test_a_cable_that_is_not_there():
    """Two cables asked for alone, only one of them in the photo: the one that lies well must not carry the other"""
    two = ['p2, c6f, p2, c6f'] + ['k2, p6, k2, p6', 'p2, k6, p2, k6'] * 2 + ['k2, p6, k2, p6']; one = ['p2, c6f, p8'] + ['k8, p6, k2', 'p2, k6, p8'] * 2 + ['k8, p6, k2']
    for rows, there in ((two, [True, True]), (one, [True, False])):
        M, H, W = drawn(cb.chart(rows)); R = cb.among([M], H, W, {'two': two})[0][2]; S, D = cb.faults(dict(R, sure=True), H, W); assert sorted(f >= cb.THERE for *_, f in cb.ropes(S)) == sorted(there) and (D is None) == (not all(there)), cb.ropes(S)

HALF = ['k1, sl1 wyif', 'p2', 'sl1 wyif, k1', 'p2']

def test_where_the_yarn_passes_a_slipped_stitch():
    f = st.knit(3, ['k1, sl1 wyif, k1', 'p1, sl1 wyif, p1', 'k1, sl1, k1', 'p1, sl1, p1']); assert [w for q in f['passed'].values() for _, _, w in q] == ['front', 'back', 'back', 'back']          # in front for the knitter is behind on a wrong side row
    K = cb.chart(HALF); assert K['slip'].tolist() == [[2, 0], [0, 0], [0, 2], [0, 0]] and cb.runs(K) == [(0, 0, 1), (2, 1, 1)]

@pytest.mark.parametrize('rows', [['(sl1, k1) x3', 'p6'], ['(k1, sl1 wyif) x3', 'p6', '(sl1 wyif, k1) x3', 'p6'], ['(k1, sl1 wyif) x3', '(p1, sl1 wyib) x3'], ['k2, sl1, k3', 'k3, sl1, k2', 'p2, sl1, p3', 'k3, sl1, k2', 'k6', 'p6']])
def test_slipped_stitches_are_one_string_without_a_knot(rows):
    f = st.knit(8, ['k8', 'p8'] + [f'k1, {r}, k1' if i % 2 == 0 else f'p1, {r}, p1' for i, r in enumerate(rows * 2)] + ['k8', 'p8']); X, T, _ = b3.string(f); C = f3.crossings(X, T); J, of, _ = f3.cross_table(f); assert f3.one_strand(X, C) and f3.ravel(J, of) is None
    a, b = f3.held(C, lambda p: int(T[int(p)])), f3.held(J, of); assert np.mean([a.get(k) == v for k, v in b.items()]) > .95

MIXED = ['p2, c4f, p2, yo, k2tog', 'k4, p4, k2', 'p2, k4, p2, ssk, yo', 'k4, p4, k2']

def test_cables_with_lace():
    K = cb.chart(MIXED); assert K['crossed'] == [(0, 4, 4, 'l')] and np.argwhere(K['over']).tolist() == [[0, 1], [2, 0]] and K['behind'] == {(0, 0): [-1], (2, 1): [1]}          # k2tog: the left loop in front, ssk: the right one
    f, _ = cb.piece(MIXED, 1, 2); X, T, _ = b3.string(f); C = f3.crossings(X, T); J, of, _ = f3.cross_table(f); assert f3.one_strand(X, C) and f3.ravel(J, of) is None

def test_rounds_and_rows_are_the_same_fabric():
    ROUND = ['k6, p1, yo, p2tog, p2', 'k6, p5', 'c6f, p5']; K = cb.chart(st.flat(ROUND)); assert len(K['face']) == 6 and [x[1:] for x in K['crossed']] == [(5, 6, 'l')] * 2          # crossed once on a right side row, once on a wrong side row
    for k in ('face', 'step', 'arm', 'over'): assert (K[k][:3] == K[k][3:]).all()
    a, b = (cb.piece(R, 1, 1)[0]['crossed'][0] for R in (['p1, c4f, p1', 'k1, p4, k1'], ['p1, k4, p1', 'k1, c4fp, k1'])); assert (a[3], b[3]) == ('front', 'back')

def test_holes_tell_which_way_the_eyelets_go():
    """Marks and holes drawn from the model itself, what is seen through a hole among them"""
    R = ['p3, c4f, p2, yo, k2tog, k1', 'k3, p3, k2, p4, k3'.replace('k3, p3, k2', 'p3, k2'), 'p3, k4, p2, k1, yo, k2tog', 'p3, k2, p4, k3']; other_ = [R[0].replace('yo, k2tog, k1', 'k1, yo, k2tog'), R[1], R[2].replace('k1, yo, k2tog', 'yo, k2tog, k1'), R[3]]
    K = cb.chart(R); M, H, W = drawn(K); T = cb.table(K, stray=.01); wide = T['wide']; M = np.concatenate([M[0] + [i * W, 0] for i in range(3)]), np.tile(M[1], 3), np.tile(M[2], 3), M[3]; W *= 3; H_ = np.array([((x + i * wide) * 40, H - (y + j * T['high']) * .72 * 40, 9.) for x, y in T['open'] for j in range(5) for i in range(3)]); through = H_[:, :2] * [1, -1]
    M = np.r_[M[0], through], np.r_[M[1], np.zeros(len(through))], np.r_[M[2], np.ones(len(through))], M[3]; assert not np.isnan(cb.holey(M, H_)[1][:-len(H_)]).any() and len(cb.holey(M, H_)[0]) <= len(M[0])
    O = cb.among([M], H, W, {'right': R, 'other': other_, 'none': [r.replace('yo, k2tog', 'k2') for r in R]}, H_); assert O[0][0] == 'right' and O[0][2]['named'] and all(x['nats'] > 0 for x in O[0][2]['cross'])
    S = O[0][2]; assert S['sure'] and cb.eyelets(S, H, W) == []; j = np.flatnonzero(np.isnan(S['a'])); p = S['c'][j]; j = j[np.argmin(np.hypot(*(p - p.mean(0)).T))]; q = np.arange(len(S['a'])) != j          # one hole closed
    D = cb.eyelets(dict(S, c=S['c'][q], a=S['a'][q], w=S['w'][q]), H, W); assert [d['what'] for d in D] == ['missing'] and np.hypot(*(D[0]['at'] - S['c'][j] * [1, -1])) < 40

def test_a_crossing_in_the_wrong_row_and_none_at_all():
    """Marks drawn from the model with one of five crossings changed; laid as one sheet the pattern goes on past it"""
    K = cb.chart(ROPE); assert cb.recrossed(K, 0, 2)['crossed'] == [(0, 3, 6, 'l')] and not cb.recrossed(K, 0)['step'].any() and cb.recrossed(cb.chart(['2/2 rpc, k2', 'k4, p2', 'k2, 2/2 lpc', 'p2, k2, p2']), 0) is None          # knits and purls change places
    long = [r for _ in range(5) for r in ROPE[:4] + ['p3, k6, p3', 'k3, p6, k3']]; at = lambda *rows: [r.replace('k6', 'c6f') if i in rows else r for i, r in enumerate(long)]
    for rows, name in (((4, 10, 16, 22, 28), None), ((4, 10, 22, 28), 'not crossed here'), ((4, 10, 14, 22, 28), 'crossed two rows too early'), ((4, 10, 18, 22, 28), 'crossed two rows too late')):
        L = cb.chart(at(*rows)); g = np.random.default_rng(1); P, wide = cb.looks(L); P = P[g.random(len(P)) < P[:, 3]]; H, W = int(30 * .72 * 40), int(wide * 40); M = P[:, :2] * [40, .72 * 40] + g.normal(0, 3, (len(P), 2)) - [0, H], (P[:, 2] + g.normal(0, .15, len(P))) % np.pi, np.ones(len(P)), 40.
        R = cb.among([M], H, W, {'rope': ROPE})[0][2]; assert R['sure']; S, D = cb.faults(R, H, W); x = min(cb.misplaced(S), key=lambda x: min(x['nats'].values()))
        if name == 'not crossed here': assert min(x['nats'], key=x['nats'].get) == 'forgotten' and x['nats']['forgotten'] < -cb.WRONG and abs(-x['at'][1] + H - 16 * .72 * 40) < 60; continue          # few marks on one rope: it leans that way, but not past the limit
        assert [d['name'] for d in D] == [name][:name is not None]
        if name: assert abs(-D[0]['at'][1] + H - 16 * .72 * 40) < 60

def test_the_sheet_keeps_count_of_the_holes():
    """One yarn over drawn shut in a ladder of them: named there and nowhere else, and not at all where the photo has a dark gap in its place"""
    import cv2
    K = cb.chart(['p3, k4, yo, k2tog, p3', 'k3, p6, k3', 'p3, c4f, yo, k2tog, p3', 'k3, p6, k3']); (c, a, w, u), H, W = drawn(K, unit=40.); g = np.random.default_rng(1); T = cb.table(K, stray=cb.STRAY)
    h = np.array([(x * u, H - (y + j * 4) * T['rho'] * u) for x, y in T['open'] for j in range(5)]) + g.normal(0, 3, (10, 2)); im = g.integers(150, 200, (H, W, 3)).astype(np.uint8); out = np.argsort(h[:, 1])[4]
    M = cb.holey((c, a, w, u), [(*p, 9.) for p in np.delete(h, out, 0)]); R = dict(cb.lay(K, M, H, W), sure=True); S = cb.spread(R, H, W); cb_edge, cb.EDGE = cb.EDGE, .3
    try:
        D = cb.eyelets(S, H, W, im=im); assert [d['what'] for d in D] == ['missing'] and np.hypot(*(D[0]['at'] - h[out])) < 20, D
        cv2.circle(im, tuple(h[out].astype(int).tolist()), 5, (20, 20, 20), -1); assert [d['what'] for d in cb.eyelets(S, H, W, im=im)] == ['closed']
    finally: cb.EDGE = cb_edge

def test_small_crossings_wrong_in_every_repeat():
    """One crossing of 2 over 2 is worth a few nats in thin marks, all of them together are told"""
    K = cb.chart(['p3, k4, p3', 'k3, p4, k3', 'p3, c4f, p3', 'k3, p4, k3']); (c, a, w, u), H, W = drawn(K); k = np.random.default_rng(2).random(len(c)) < .6; R = dict(cb.lay(K, (c[k], a[k], w[k], u), H, W), sure=True); F = cb.flip(K, 0); there, cb.THERE = cb.THERE, -9.
    try: right, wrong = ([d['nats'] for d in cb.faults(X, H, W)[1] if d['name'] == 'crossed the wrong way'] for X in (R, dict(R, chart=F, table=cb.again(R, F))))
    finally: cb.THERE = there
    assert right == [] and len(wrong) >= 3 and min(wrong) < cb.MISPLACED, (right, wrong)
