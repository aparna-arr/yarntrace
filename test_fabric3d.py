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

GROW = {'kyok': (5, ['k5', 'p5', 'k2, kyok, k2', 'p7', 'k7', 'p7']), 'taken off again': (5, ['k5', 'p5', 'k2, kyok, k2', 'p7', 'k1, ssk, k1, k2tog, k1', 'p5']), 'm5': (5, ['k5', 'p5', 'k2, m5, k2', 'p9', 'k9', 'p9']), 'nupp': (5, ['k5', 'p5', 'k2, m7, k2', 'p2, p7tog, p2', 'k5', 'p5']),
        'between yarn overs': (12, ['k12', 'p12', 'k1, k2tog, yo, k2tog, yo, kyok, yo, ssk, yo, ssk, k2', 'p14', 'k14', 'p14']), 'worked from behind': (5, ['p5', 'k5', 'p5', 'k2, kyok, k2', 'p7', 'k7']), 'three together beside a double yarn over': (9, ['k3, yo, yo, k6', 'p6, k, p4', 'k2, ssksp, k6', 'p9']), 'leaf': (10, ['k3, yo, k1, yo, k3, cdd', 'p10', 'k2, yo, k3, yo, k2, cdd', 'p10'])}

def test_many_stitches_from_one_are_still_one_string():
    import build3d as b3
    for n, (co, rows) in GROW.items():
        f = st.knit(co, rows); X, T, _ = b3.string(f, even=True); C = f3.crossings(X, T); assert f3.one_strand(X, C), n; L = f['path']; unit = []
        for i, l in enumerate(L): unit.append(unit[-1] if l[0] == 'wrap' or i and L[i - 1][0] == 'wrap' else i)          # all that is made from one loop comes out of it together
        K, of, _ = f3.cross_table(f); assert f3.ravel(K, lambda p: unit[of(p)]) is None, n; a, b = f3.held(C, lambda p: int(T[int(p)])), f3.held(K, of); assert np.mean([a.get(k) == v for k, v in b.items()]) > .9, n

LIFT = {'over two': (7, ['k7', 'p7', 'k2, sl1, k2, psso, k2', 'p6', 'k6', 'p6']), 'on a purl side': (7, ['k7', 'k7', 'k2, sl1, k2, psso, k2', 'p6', 'k6', 'p6']), 'over a yarn over': (7, ['k7', 'p7', 'k2, sl1, k1, yo, k1, psso, k2', 'p7', 'k7', 'p7']), 'over three': (8, ['k8', 'p8', 'k2, sl1, k3, psso, k2', 'p7', 'k7', 'p7']),
        'between purl ribs': (8, ['p2, k3, p3', 'k3, p3, k2', 'p2, sl1, k2, psso, p3', 'k3, p1, yo, p1, k2', 'p2, k3, p3', 'k3, p3, k2']), 'yarn over beside it': (7, ['k7', 'p7', 'k2, yo, sl1, k2, psso, k2', 'p7', 'k7', 'p7'])}

def test_a_slipped_stitch_lifted_over_several_is_still_one_string():
    """Slipped as if to purl (sl1) or to knit (sl1k): the loop lies round all it was lifted over, in 3D as in the table."""
    import build3d as b3
    for n, (co, rows) in LIFT.items():
        for how in ('sl1,', 'sl1k,'):
            f = st.knit(co, [r.replace('sl1,', how) for r in rows]); assert len(f['inside']) > 1 and bool(f['bent']) == (how == 'sl1,'); X, T, _ = b3.string(f, even=True); C = f3.crossings(X, T); assert f3.one_strand(X, C), n; L = f['path']; unit = []
            for i, l in enumerate(L): unit.append(unit[-1] if i and l in f['inside'] and f['inside'].get(L[i - 1]) == f['inside'][l] else i)          # they come out of it together
            K, of, _ = f3.cross_table(f); assert f3.ravel(K, lambda p: unit[of(p)]) is None, n; a, b = f3.held(C, lambda p: int(T[int(p)])), f3.held(K, of); assert all(a.get(k) == v for k, v in b.items()), n

def test_both_halves_of_a_cable_are_held():
    import build3d as b3
    P = lambda n: [f'k{n}', f'p{n}']
    for c, a in (('c4f', 4), ('c6b', 6), ('2/1 rc', 3), ('1/1 lpc', 2), ('2/2 rpc', 4)):
        f = st.knit(a + 2, P(a + 2) + [f'k1, {c}, k1', f'p{a + 2}'] + P(a + 2)); X, T, _ = b3.string(f); H = f3.held(f3.crossings(X, T), lambda p: int(T[int(p)])); L = f['path']; no = {l: i for i, l in enumerate(L)}
        for l in L:
            for s in f['through'][l]: assert H[no[l], no[s]] == f['face'][l], (c, l, s)
    f = st.knit(6, P(6) + ['k2, drop, yo, k3', 'p6', 'k6', 'p6']); X, T, _ = b3.string(f); L = f['path']; off = L.index(f['off'][0]); H = f3.held(f3.crossings(X, T), lambda p: int(T[int(p)])); assert not any(j == off and v in ('knit', 'purl') for (_, j), v in H.items())          # nothing is pulled through a dropped loop

def test_cables_of_three_parts():
    import build3d as b3, cables as cb
    P = lambda n: [f'k{n}', f'p{n}']
    for c, a in (('2/1/2 rc', 5), ('2/1/2 lpc', 5), ('2/1f/2 rc', 5), ('3/1/3 lc', 7)):
        f = st.knit(a + 2, P(a + 2) + [f'k1, {c}, k1', f'p{a + 2}'] + P(a + 2)); X, T, _ = b3.string(f); C = f3.crossings(X, T); H = f3.held(C, lambda p: int(T[int(p)])); L = f['path']; no = {l: i for i, l in enumerate(L)}; assert f3.one_strand(X, C)
        for l in L:
            for s in f['through'][l]: assert H[no[l], no[s]] == f['face'][l], (c, l, s)
        K = cb.chart([f'k1, {c}, k1', f'p{a + 2}']); w = a // 2; assert K['step'][0].tolist() == [0] + [-w - 1] * w + [0] + [w + 1] * w + [0] and abs(K['arm'][0, 1 + w]) == 2
        R = cb.flip(K, 0); assert (R['arm'][0] * K['arm'][0] == [0] + [-1] * w + [4] + [-1] * w + [0]).all() and R['crossed'][0][3] != K['crossed'][0][3]          # crossed the wrong way: the outer groups, the middle stays
