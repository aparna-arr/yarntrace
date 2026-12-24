import cables as cb, fixes as fx, stitches as st

def pair(good, bad, cast_on, above=4):
    """The piece as the pattern has it and with one row worked otherwise (bad: {row: text}), with plain rows above"""
    n = lambda r: 'k' if r % 2 == 0 else 'p'; w = lambda rows: sum(st.uses(s) if st.cross(s) or s[:2] == 'sl' else st.ST[s][1] for s in st.parse(rows[-1])); G = list(good); B = [bad.get(r, t) for r, t in enumerate(good)]
    return [st.knit(cast_on, Q + [f'{n(len(Q) + i)}{w(Q)}' for i in range(above)]) for Q in (B, G)]

ROWS = ['k8', 'p8', 'k1, c6f, k1', 'p8']

def test_what_has_to_come_off_for_a_cable():
    wrong, right = pair(ROWS, {2: 'k1, c6b, k1'}, 8); assert fx.smallest(wrong, right, 2) == (1, 3) and fx.same_but(wrong, right, 2, 4, 3) and not fx.same_but(wrong, right, 2, 1, 2)          # crossed the wrong way: either half of it, no less
    wrong, right = pair(ROWS, {2: 'k8'}, 8); assert fx.smallest(wrong, right, 2) == (1, 6)          # not crossed: the strands reach the two halves in the other order, so both come off
    wrong, right = pair(['k8', 'p8', 'k8', 'p8', 'k1, c6f, k1'], {2: 'k1, c6f, k1', 4: 'k8'}, 8); assert fx.same_but(wrong, right, 2, 1, 6) and not fx.same_but(wrong, right, 4, 1, 6)          # too early: down to where it was crossed, not to where it should be

def test_what_has_to_come_off_for_single_stitches():
    wrong, right = pair(['k6', 'p6', 'k6'], {2: 'k2, p1, k3'}, 6); assert fx.smallest(wrong, right, 2) == (3, 1)          # counted along the yarn of the row below, that runs the other way
    wrong, right = pair(['k6', 'p6', 'k2, k2tog, yo, k2'], {2: 'k2, ssk, yo, k2'}, 6, above=3); assert fx.smallest(wrong, right, 2)[1] == 1 and len([l for l in fx.ladder(wrong, [l for l in wrong['path'] if l[1] == 1][2:4]) if l[1] == 5]) == 1          # two loops below, but one column above
    wrong, right = pair(['k6', 'p6', 'k3, sl1, k2'], {2: 'k6'}, 6); assert fx.smallest(wrong, right, 2) == (2, 1)
    wrong, right = pair(['k6', 'p6', 'k3, sl1 wyif, k2'], {2: 'k3, sl1, k2'}, 6); assert fx.smallest(wrong, right, 2) == (2, 1)          # the yarn on the other side
    wrong, right = pair(['k6', 'p6', 'k3, yo, k3'], {2: 'k6'}, 6); assert fx.smallest(wrong, right, 2, over=True) == (3, 0) and fx.smallest(wrong, right, 2) == None          # a missed yarn over: nothing comes off, a column is made from the strand

def test_every_mistake_has_a_mend():
    K = cb.chart(['p3, k6, p3', 'k3, p6, k3'] * 2 + ['p3, c6f, p3', 'k3, p6, k3']); d = dict(row=5, first=3)
    t = fx.fix(dict(d, name='crossed the wrong way'), K); assert t.startswith('take only the 3 stitches off the needle that go to the left') and 'below row 5' in t
    t = fx.fix(dict(d, name='crossed two rows too early'), K); assert t.startswith('take all 6') and 'below row 3' in t and 'at row 5' in t
    assert 'below row 5' in fx.fix(dict(d, name='crossed two rows too late'), K) and 'below row 5' in fx.fix(dict(d, name='not crossed here'), K)
    K = cb.chart(['k1, sl1 wyif', 'p2', 'sl1 wyif, k1', 'p2']); assert 'lying in front of it' in fx.fix(dict(name='worked instead of slipped', row=1, column=0), K) and 'bring it behind' in fx.fix(dict(name='the yarn passes on the other side', row=1, column=0), K)
    assert 'right one on top' in fx.fix(dict(name='decrease leans the wrong way: the pattern says ssk', row=1)); t = fx.fix(dict(name='looks like a purl from the front, the pattern has a knit', row=3, many=1)); assert 'row 3' in t and 'behind' in t
    import re
    for f in ('cables', 'chart', 'lace', 'faults', 'written'):          # names in the source that nothing is said about
        for n in re.findall(r"name=f?'([^']+)'", open(f + '.py').read()):
            if '{' not in n and n != 'the fabric is not what the rows say here': assert fx.fix(dict(name=n, row=1, column=0, first=3), cb.chart(['p3, c6f, p3', 'k3, p6, k3'])), (f, n)

def test_mends_that_failed_on_the_3d_string():
    t = fx.fix(dict(name='yarn over missing: the pattern has a hole here', row=3)); assert 'let nothing down there' in t and 'open loop, not twisted' in t          # was taken for a wrong purl
    t = fx.fix(dict(name='hole where the pattern has none: a yarn over too many', row=3)); assert 'until its yarn over is undone too' in t
    assert 'below row 3' in fx.fix(dict(name='looks like a purl from the front, the pattern has a knit', row=3))
    for n, o in (('ssk', 'right left'), ('k2tog', 'left right'), ('cdd', 'middle right left'), ('k3tog', 'left middle right'), ('sk2p', 'right left middle'), ('p2tog', 'left right'), ('ssp', 'right left'), ('p3tog', 'left middle right')): assert fx.on_top(n) == o.split(), n
    K = cb.chart(['k1, c6f, k1', 'p8', 'k8', 'p8']); assert 'below row 1' in (t := fx.fix(dict(name='crossed two rows too late', row=1, first=1), K)) and 'at row 3 straight across' in t

def test_cables_of_three_parts():
    for c, w in (('2/1/2 rc', '2/1/2 lc'), ('2/1f/2 lc', '2/1f/2 rc')):
        wrong, right = pair(['k7', 'p7', f'k1, {c}, k1', 'p7'], {2: f'k1, {w}, k1'}, 7); assert fx.same_but(wrong, right, 2, 1, 2) and fx.same_but(wrong, right, 2, 4, 2) and not fx.same_but(wrong, right, 2, 1, 1), c          # either outer group, the middle stays
    d = dict(name='crossed the wrong way', row=1, first=1); assert 'in front of the other 3' in fx.fix(d, cb.chart(['k1, 2/1/2 rc, k1', 'p7'])) and 'behind the 1 in the middle' in fx.fix(d, cb.chart(['k1, 2/1f/2 rc, k1', 'p7']))

def test_a_dropped_column_in_a_mesh_lets_go_of_two_loops_a_row():
    M = ['p10', 'k2, (ssk, yo) x3, k2']; f = st.knit(10, ['k10'] + M * 5); L = lambda r, n: next(l for l in f['path'] if l[1] == r and l[2] == n); gone, free = st.drop(f, L(10, 4), 4)
    assert sorted((l[1], l[0]) for l in gone if l[0] != 'yo') == [(7, 'p'), (7, 'p'), (8, 'ssk'), (9, 'p'), (9, 'p'), (10, 'ssk')] and [l[0] for l in free if l[0] != 'yo'] == ['ssk'] and 'a separate loop for each stitch' in fx.fix(dict(name='dropped stitch: one stitch fewer', row=3))
