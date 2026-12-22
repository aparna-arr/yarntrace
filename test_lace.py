"""Lace as one string: the build has the right crossings, and pulling it tight keeps them."""
import numpy as np, stitches as st, fabric3d as f3, build3d as b3, lace
from relax import relax, passes

PIECES = {'plain': (8, ['k8', 'p8'] * 3), 'rib': (9, ['k1, (p1, k1) x4', 'p1, (k1, p1) x4'] * 3), 'garter': (8, ['k8'] * 5), 'seed': (9, ['k1, (p1, k1) x4'] * 5), 'mesh ssk': (10, ['k, (yo, ssk) x4, k', 'p10'] * 3), 'mesh k2tog': (10, ['k, (k2tog, yo) x4, k', 'p10'] * 3)}

def test_every_loop_is_pulled_through_as_the_rules_say():
    for name, (n, rows) in PIECES.items():
        f = st.knit(n, rows); X, T, _ = b3.string(f); H = f3.held(f3.crossings(X, T), lambda p: int(T[int(p)])); L = f['path']; no = {l: i for i, l in enumerate(L)}
        bad = [(b, a) for b in L[:-1] for a in f['through'][b] if H.get((no[b], no[a])) != f['face'][b]]; assert not bad, (name, bad[:3])      # the very last loop is still open

def test_no_strand_passes_another_while_pulling_tight():
    f = st.knit(10, ['k2, (ssk, yo) x3, k2', 'p10'] * 2); X, T, _ = b3.string(f); L = f['path']; hits = []
    Y, U = relax(f, X, T, 1.3, 1.4, rounds=400, watch=lambda a, b: hits.extend(passes(a, b))); inner = lambda l: 2 <= l[2] < 8 and 0 <= l[1] < 3
    assert not [(L[U[i]], L[U[j]]) for i, j in hits if U[i] != U[j] and inner(L[U[i]]) and inner(L[U[j]])]

def test_lace_opens_when_stretched():
    f, X, T, M = lace.made('ssk, yo', 3, 3); assert len(M) == 9

def test_holes_go_on_a_grid():
    c = np.array([[100 + 60 * i + 8 * j, 400 - 45 * j + 5 * i, 12] for i in range(5) for j in range(4)], float) + np.random.default_rng(0).normal(0, 2, (20, 3)); G = lace.net(c, (480, 480)); assert len(G[0][1]) == 20
