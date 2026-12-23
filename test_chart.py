"""Lace from its written rows: laid on holes put where another pull of the same pattern has them, bent and with some missing."""
import numpy as np, chart

ZIG = 5, ['k2, yo, ssk, k', 'p5', 'k3, yo, ssk', 'p5', 'k, k2tog, yo, k2', 'p5', 'k2tog, yo, k3', 'p5']; P = chart.tile(*ZIG, rounds=60); K = {k: v[2] for k, v in P[0].items() if v[2] is not None}

def photo(lose=0, extra=0, bend=0., seed=0):
    rng = np.random.default_rng(seed); H, W = [], []
    for i in range(6):
        for j in range(4):
            for k, m in K.items(): x, y = m + i * P[1][:2] + j * P[2][:2]; H.append([40 + 30 * x + 2 * y + bend * np.sin(y / 5), 760 - 24 * y + .8 * x, 7]); W.append((i, j, *k))
    H = np.array(H) + np.c_[rng.normal(0, 1.5, (len(H), 2)), np.zeros(len(H))]; keep = rng.permutation(len(H))[lose:]; return np.r_[H[keep], np.c_[rng.uniform(0, 900, (extra, 2)), np.full(extra, 3)].reshape(-1, 3)], [W[k] for k in keep]

def right(m, W): d = {tuple(np.subtract(k[:2], W[j][:2])) + (k[2:] == W[j][2:],) for j, k in m[0][2] if j < len(W)}; return len(d) == 1 and next(iter(d))[2]

def test_a_repeat_has_every_stitch_and_its_holes():
    assert len(P[0]) == 40 and len(K) == 4 and abs(P[1][0] - 5) < 1.5 and P[2][1] > 4

def test_every_hole_gets_its_own_stitch_of_the_pattern():
    H, W = photo(lose=15, extra=8, bend=12.); m = chart.match(*P, H, (800, 950)); assert m[0][0] > .4 and len(m[0][2]) > 60 and right(m, W)

def test_the_string_runs_unbroken_row_after_row():
    L, X, T = chart.laid(*P, (0, 2), (0, 1)); assert len(L) == 3 * 5 * 16 and [l[1] for l in L] == sorted(l[1] for l in L) and np.linalg.norm(np.diff(X, axis=0), axis=1).max() < 2.5

def test_another_pattern_places_fewer_holes():
    H, W = photo(); mesh = 5, ['yo, ssk, k3', 'p5'] * 2; assert chart.match(*P, H, (800, 950))[0][0] > 1.4 * max([q[0] for q in chart.match(*chart.tile(*mesh, rounds=40), H, (800, 950))] or [0])

def knitted(without=(), extra=()):
    """A drawn stand-in for a photo: yarn everywhere, ground where the pattern has its holes. without: holes left closed, extra: places of holes the pattern doesn't have."""
    import cv2
    H, W = photo(); H[:, 2] = 9; im = np.random.default_rng(1).integers(150, 190, (800, 950, 3)).astype(np.uint8); keep = [n for n, w in enumerate(W) if w not in without]; H = np.r_[H[keep], np.array([(*e, 9) for e in extra]).reshape(-1, 3)]
    for x, y, r in H: cv2.circle(im, (int(x), int(y)), int(r), (40, 45, 50), -1)
    R = chart.follow_chart(im, None, None, H=H, piece=P); return R and chart.mistakes(im, dict(R, lead=1.), P), dict(zip(W, photo()[0]))

def test_sound_lace_has_no_mistakes(): assert knitted()[0] == []

def test_a_missing_yarn_over_is_found_at_its_stitch():
    k = next(q for q in photo()[1] if q[:2] == (2, 1)); D, at = knitted(without=[k]); assert len(D) == 1 and D[0]['name'].startswith('yarn over missing') and (D[0]['row'], D[0]['stitch']) == (k[2] + 1, k[3] + 1) and np.hypot(*(D[0]['at'] - at[k][:2])) < 15

def test_a_hole_too_many_is_found():
    at = knitted()[1]; k = next(q for q in at if q[:2] == (2, 1)); x = at[k][:2] + [75, 0]; D = knitted(extra=[x])[0]; assert len(D) == 1 and D[0]['name'].startswith('hole where') and np.hypot(*(D[0]['at'] - x)) < 3 and abs(D[0]['row'] - k[2] - 1) <= 2

def test_no_word_on_mistakes_when_the_place_is_not_clear():
    im = np.zeros((800, 950, 3), np.uint8); H, W = photo(); assert chart.mistakes(im, dict(chart.follow_chart(im, None, None, H=H, piece=P), lead=.1), P) is None

def test_a_step_that_repeats_is_learnt():
    """Holes up to a stitch off the build, but the same way in every repeat: yarn that hangs otherwise than the build."""
    H, W = photo(); off = dict(zip(K, np.random.default_rng(4).uniform(-22, 22, (len(K), 2)))); H[:, :2] += [off[k[2:]] for k in W]; m = chart.match(*P, H, (800, 950)); assert len(m[0][2]) > 70 and right(m, W)

def test_rows_may_gain_and_lose_stitches():
    C, dx, dy = chart.tile(3, ['yo, cdd, yo', 'p3', 'kyok, k2', 'p5', 'k1, k3tog, k1', 'p3'], rounds=40); assert [sum(k[0] == r for k in C) for r in range(6)] == [3, 3, 5, 5, 3, 3]; L, X, T = chart.laid(C, dx, dy, (0, 1), (0, 1)); assert len(L) == 2 * 2 * 22 and np.linalg.norm(np.diff(X, axis=0), axis=1).max() < 3.5

DROP = chart.tile(6, ['k, yo, cdd, yo, k2', 'p6', '1| yo, k3, yo, cdd', 'p6'], rounds=60)          # the second decrease takes the first stitch of the next repeat

def test_a_decrease_may_take_a_stitch_of_the_next_repeat():
    C, dx, dy = DROP; assert len(C) == 24 and abs(dx[0] - 6) < 1.5; L, X, T = chart.laid(*DROP, (0, 1), (0, 1)); assert len(L) == 2 * 2 * 24 and np.linalg.norm(np.diff(X, axis=0), axis=1).max() < 3

def test_a_moved_repeat_is_still_one_string():
    import build3d, fabric3d, stitches as st
    f = st.knit(16, [st.parse('k2, k, yo, cdd, yo, k2, k, yo, cdd, yo, k2, k2'), ['p'] * 16, st.parse('k, k2tog, yo, k3, yo, cdd, yo, k3, yo, cdd, yo, k'), ['p'] * 16]); X, T, _ = build3d.string(f, even=True); assert fabric3d.one_strand(X, fabric3d.crossings(X, T))

def test_the_same_fabric_half_a_repeat_over_is_not_another_place():
    T = chart.twins(DROP); assert len(T) == 2 and all((v[0] - k[0]) % 4 == 2 for k, v in T[1].items()) and len(chart.twins(P)) == 1
    a = [(n, (0, 0, *k)) for n, k in enumerate(T[0])]; b = [(n, (0, 0, *T[1][k])) for n, k in enumerate(T[0])]; assert chart.alike(a, b, T) and not chart.alike(a, b, T[:1])

def test_small_gaps_beside_the_holes_are_no_mistakes():
    import cv2
    H, W = photo(); H[:, 2] = 9; at = dict(zip(W, H)); x = [at[k][:2] + [75, 0] for k in W if k[0] in (2, 3) and k[1] == 1][:3]; im = np.random.default_rng(1).integers(150, 190, (800, 950, 3)).astype(np.uint8); H = np.r_[H, [(*e, 5) for e in x]]
    for a, b, r in H: cv2.circle(im, (int(a), int(b)), int(r), (40, 45, 50), -1)
    assert chart.mistakes(im, dict(chart.follow_chart(im, None, None, H=H, piece=P), lead=1.), P) == []

def test_an_even_grid_of_holes_can_be_laid_slanted_and_that_is_another_place():
    T = chart.twins(chart.tile(3, ['yo, k, ssk', 'p3'], rounds=40)); a = [(i * 5 + j, (i, j, 0, 0)) for i in range(5) for j in range(5)]; b = [(n, (i, j + i, 0, 0)) for n, (i, j, *_) in a]; c = [(n, (i + 1, j, 0, 0)) for n, (i, j, *_) in a]
    assert chart.alike(a, c, T) and not chart.alike(a, b, T)
