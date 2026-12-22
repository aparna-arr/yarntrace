"""The slip knot test: real knitting ravels from the working end, a wrong crossing does not."""
import numpy as np, fabric3d as f3, stitches as st

def test_plain_fabric_in_3d_ravels():
    X, T = f3.swatch(5, 6); C = f3.crossings(X, T); assert len(C) == 4 * 6 * 4                             # 4 crossings for each loop pulled through a loop
    assert f3.ravel(C, lambda p: T[int(p)]) is None

def test_wrong_crossing_is_caught():
    X, T = f3.swatch(5, 6); of = lambda p: T[int(p)]; C = f3.crossings(X, T); assert set(f3.held(C, of).values()) == {'knit'}; stuck = 0
    for k in range(len(C)):
        D = list(C); D[k] = D[k][::-1]; s = f3.ravel(D, of) is not None; stuck += s; assert s or set(f3.held(D, of).values()) != {'knit'}
    assert stuck > .8 * len(C)                                   # the others are loops that are no longer pulled through, so they slide out

def test_all_stitches_ravel():
    for co, rows in ((6, ['k6', 'p6', 'k6']), (6, ['k6'] * 4), (6, ['k1, p1, k1, p1, k1, p1'] * 4), (6, ['k1, k2tog, yo, yo, ssk, k1', 'p6', 'k2, yo, k2tog, k2', 'p6']), (5, ['k1, sk2p, k1', 'p3', 'k3']), (4, ['k4', 'p4', 'k1, kfb, k2', 'p5', 'k5']), (4, ['k4', 'k1, kfb, k2', 'k5']), (5, ['k5', 'k1, k2tog, k2', 'k4']), (5, ['k5', 'p1, p2tog, p2', 'k4'])):
        C, of, L = f3.cross_table(st.knit(co, rows)); assert f3.ravel(C, of) is None, rows

def test_table_and_3d_agree():
    """The written stitch rules and the 3D shape give the same crossings, loop by loop."""
    X, T = f3.swatch(4, 5); A = sorted((T[int(p)], T[int(q)]) for p, q in f3.crossings(X, T)); f = st.knit(5, ['k5', 'p5', 'k5']); C, of, L = f3.cross_table(f)
    assert sorted((of(p), of(q)) for p, q in C) == A

def test_dropped_stitch_is_a_loop_nothing_holds():
    f = st.knit(5, ['k5', 'p5', 'k2, drop, k2', 'p4']); C, of, L = f3.cross_table(f); H = f3.held(C, of); live = {L.index(l) for l in f['live']}
    assert [L[i] for i in range(len(L)) if i not in {a for _, a in H} | live] == st.unheld(f)

def test_wrong_side_decreases_enter_the_loop_the_worker_sees_in_front():
    """k2tog has its left loop in front of whoever knits it, so seen from the right side the other one is in front."""
    for rows in (['p5', 'k5', 'k1, k2tog, k2'], ['k5', 'k1, k2tog, k2'], ['k5', 'p1, p2tog, p2']):
        f = st.knit(5, rows); C, of, L = f3.cross_table(f); b = next(i for i, l in enumerate(L) if 'tog' in l[0])
        entered = min((max(c), min(c)) for c in C if max(map(of, c)) == b)[1]; front = f['through'][L[b]][0]
        assert (L[of(entered)] == front) == (L[b][0] == 'p2tog'), rows          # a knit stitch comes through the back loop first, a purl through the front one

def test_kfb_second_stitch_is_a_bump():
    f = st.knit(3, ['k1, kfb, k1']); assert [f['face'][l] for l in f['path'] if l[0] == 'kfb'] == ['knit', 'purl']

def test_knot_test_knows_known_knots():
    t = np.linspace(.03, 2 * np.pi - .03, 400); tre = np.stack([np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)], 1); eight = np.stack([(2 + np.cos(2 * t)) * np.cos(3 * t), (2 + np.cos(2 * t)) * np.sin(3 * t), np.sin(4 * t)], 1); curl = np.stack([np.cos(t), np.sin(t) * np.cos(t), t], 1)
    assert [f3.one_strand(X, f3.crossings(X, None)) for X in (tre, eight, curl)] == [False, False, True]
