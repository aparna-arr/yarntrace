from stitches import knit, unheld, drop, signs, diagnose
# name: cast on, repeating rows, expected stitch count after each row. Common public-domain stitch patterns.
F = {
 'stockinette': (12, ['k12', 'p12'], [12, 12]),
 'garter': (12, ['k12'], [12]),
 'seed': (12, ['(k, p) x6', '(p, k) x6'], [12, 12]),
 'rib 2x2': (12, ['(k2, p2) x3', '(k2, p2) x3'], [12, 12]),
 'cable 4 front': (12, ['p4, k4, p4', 'k4, p4, k4', 'p4, c4f, p4', 'k4, p4, k4'], [12] * 4),
 'mesh yo ssk': (12, ['k, (yo, ssk) x5, k', 'p12'], [12, 12]),
 'mesh k2tog yo': (12, ['k, (k2tog, yo) x5, k', 'p12'], [12, 12]),
 'mesh, no plain row': (12, ['k, (yo, k2tog) x5, k'], [12]),
 'feather and fan': (18, ['k18', 'p18', 'k2tog, k2tog, k2tog, (yo, k) x6, k2tog, k2tog, k2tog', 'k18'], [18] * 4),
 'centred eyelets': (13, ['k2, (k, yo, cdd, yo, k2) x1, k5', 'p13'], [13, 13]),
 'chevron, changing count': (9, ['k, yo, k7, yo, k', 'p11', 'k, ssk, k5, k2tog, k', 'p9'], [11, 11, 9, 9]),
 'slip stitch': (9, ['(k, sl) x4, k', 'p9'], [9, 9]),
}
def test_all():
    for name, (n, rows, want) in F.items():
        try:
            for i, w in enumerate(want): assert len(knit(n, rows[:i + 1])['live']) == w, (i, w)
            f = knit(n, rows * 3)
            assert not unheld(f), 'loop held by nothing'
            assert len(f['path']) == len(set(f['path']))
        except AssertionError as e: raise AssertionError(f'{name}: {e}')
def test_faces():
    f = knit(4, ['k4', 'p4']); assert set(f['face'].values()) == {'knit'}
    f = knit(4, ['k4', 'k4']); assert {f['face'][l] for l in f['path'] if l[1] == 1} == {'purl'}
def test_lost_double_yarn_over():
    good = knit(4, ['k2, yo, yo, k2', 'p2, k, p, p2']); assert not unheld(good) and len(good['live']) == 6
def test_drop():
    f = knit(5, ['k5', 'p5'] * 3); gone, free = drop(f, f['live'][2], 3)
    assert len(gone) == 3 and len(free) == 1                     # one strand per row, one free loop
    f = knit(5, ['k5', 'p5', 'k2, yo, k3', 'p6']); gone, free = drop(f, f['live'][3], 4)
    assert not free and {l[0] for l in gone} == {'p', 'yo'}      # a yarn over runs down to nothing
    f = knit(6, ['k6', 'p6', 'k2, k2tog, k2', 'p5']); gone, free = drop(f, f['live'][2], 3)
    assert len(free) == 2                                        # through a decrease: two loops, two columns
def test_bad_rows():
    for row in ('k3', 'k6'):
        try: knit(5, [row])
        except AssertionError: continue
        raise Exception('wrong count accepted')
def test_mistakes():
    """Each published mistake, knitted into several fabrics, must be told apart by what it leaves in the fabric."""
    grounds = {'stockinette': ('k{n}', 'p{n}'), 'garter': ('k{n}', 'k{n}'), 'reverse': ('p{n}', 'k{n}')}
    for g, (a, b) in grounds.items():
        A, B = (lambda n: a.format(n=n)), (lambda n: b.format(n=n)); s = a[0]
        base = [A(12), B(12)] * 2
        plan = knit(12, base + [A(12), B(12)] * 2)
        bad = {
         'dropped stitch': base + [f'{s}5, drop, {s}6', B(11), A(11), B(11)],
         'accidental yarn over': base + [f'{s}6, yo, {s}6', B(13), A(13), B(13)],
         'dropped stitch with accidental yarn over': base + [f'{s}5, drop, yo, {s}6', B(12), A(12), B(12)],
         'turned mid-row': base + [f'{s}5, turn', f'{b[0]}5', A(12), B(12)],
         'enlarged stitch': base + [f'{s}6, yo, {s}6', f'{b[0]}6, drop, {b[0]}6', A(12), B(12)],
         'nothing found': base + [A(12), B(12)] * 2}
        for want, rows in bad.items():
            got = diagnose(signs(knit(12, rows), plan)); assert got == want, (g, want, got)
    lace = ['k2, (k2tog, yo) x4, k2', 'p12']
    assert diagnose(signs(knit(12, lace), knit(12, lace))) == 'nothing found'       # planned holes are not mistakes
    miss = knit(12, ['k2, (k2tog, yo) x3, k2tog, k2', 'p11'])
    assert diagnose(signs(miss, knit(12, lace))) == 'missed yarn over or increase'
    c = lambda x: knit(12, ['p4, k4, p4', 'k4, p4, k4', f'p4, c4{x}, p4', 'k4, p4, k4'])
    assert diagnose(signs(c('b'), c('f'))) == 'cable crossed the wrong way'
def test_yarn_over_stops_a_run():
    f = knit(12, ['k12', 'p12', 'k6, yo, k6', 'p13', 'k13']); gone, free = drop(f, f['live'][6], 99)
    assert not free and [l[1] for l in sorted(gone, key=lambda l: l[1])] == [2, 3, 4]

def test_a_slipped_stitch_lifted_over_others_is_read_as_one():
    import stitches as st
    assert [st.parse(t) for t in ('k2, sl1, k2, psso', 'sl1k, k1, yo, k1, psso', 'sl 1, k, k, psso', 'sl1, k2, k')] == [['k', 'k', 'k2ot'], ['kyoko'], ['k2ot'], ['sl', 'k', 'k', 'k']]
    f = st.knit(3, ['sl1, k2, psso']); a, b = f['live'][::-1] if f['live'][0][2] else f['live']; assert f['through'][a][0] == f['through'][b][0] and f['through'][a][1] != f['through'][b][1] and not st.unheld(f)
