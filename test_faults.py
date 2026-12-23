"""Counting round a hole, on legs taken from the known 3D build, where the right count is known from the pattern."""
import numpy as np, cv2, stitches as st, build3d as b3, follow, faults

def fit(rows, n=11):
    X, T, S = b3.string(st.knit(n, rows)); L = [p for p, _, k in b3.seen(X, T, S) if k == 'leg']; F = [np.stack([p[:, 0] * 100 + 300, 1500 - p[:, 1] * 100], 1)[[0, len(p) // 2, -1]] for p in L if len(p) > 2]
    R = follow.follow(F, 100., sure=np.ones(len(F))); return dict(R, F=F, strength=np.ones(len(F)), sure=1.), st.knit(n, rows), X, T

def middle(f, X, T, row, col): i = f['path'].index(next(l for l in f['path'] if l[1] == row and l[2] == col)); return X[T == i][:, :2].mean(0) * [100, -100] + [300, 1500 + 60]              # the fault sits at the foot of the stitch, where it meets the row below

PLAIN = ['k11', 'p11'] * 2

def test_sound_knitting_counts_the_same_all_round():
    R, f, X, T = fit(PLAIN * 2 + ['k11']); n, agree, _ = faults.count(R, middle(f, X, T, 4, 5)); assert n == 0 and agree > .9

def test_a_lost_stitch_is_one_fewer_above():
    R, f, X, T = fit(PLAIN + ['k5, k2tog, k4'] + ['p10', 'k10'] * 2); n, agree, _ = faults.count(R, middle(f, X, T, 4, 5)); assert n == -1 and agree > .9

def test_an_accidental_yarn_over_is_one_more_above():
    R, f, X, T = fit(PLAIN + ['k5, yo, k6'] + ['p12', 'k12'] * 2); n, agree, _ = faults.count(R, middle(f, X, T, 4, 5)); assert n == 1 and agree > .9

def test_a_yarn_over_with_its_decrease_leaves_the_count_alone():
    R, f, X, T = fit(PLAIN + ['k4, yo, k2tog, k5'] + ['p11', 'k11'] * 2); n, agree, _ = faults.count(R, middle(f, X, T, 4, 4)); assert n == 0 and agree > .9

def test_a_column_that_ends_is_found_though_no_hole_shows():
    R, f, X, T = fit(PLAIN + ['k5, k2tog, k4'] + ['p10', 'k10'] * 2); D = faults.ends(R); m = middle(f, X, T, 4, 5)
    assert len(D) == 1 and D[0]['count'][0] == -1 and np.hypot(*(D[0]['at'] - m)) < 1.5 * R['P'] and faults.ends(R, [m]) == []          # not named twice

def test_no_column_ends_in_sound_knitting():
    assert all(faults.ends(fit(r)[0]) == [] for r in (PLAIN * 2 + ['k11'], PLAIN + ['k4, yo, k2tog, k5'] + ['p11', 'k11'] * 2, PLAIN + ['k5, yo, k6'] + ['p12', 'k12'] * 2))

def test_no_name_without_a_safe_count():
    assert faults.name(-1, .5, 40, False) is None and faults.name(-1, .95, 3, False) is None and faults.name(-1, .95, 40, False).startswith('dropped') and faults.name(0, .95, 40, False) is None

def test_run_is_a_stack_of_strands():
    bars = [np.array([[100., 100 + 50 * k], [130, 98 + 50 * k], [160, 100 + 50 * k]]) for k in range(4)]; legs = [np.array([[x, 80. + 50 * k], [x + l, 100 + 50 * k], [x + 2 * l, 120 + 50 * k]]) for k in range(4) for x, l in ((20, 8), (75, -8), (185, 8), (240, -8))]
    def fit(b, l): return dict(across=np.array([1., 0]), down=np.array([0, 1.]), P=70., Q=50., F=b + l, strength=np.full(len(b + l), .6), loops=[dict(seen=[len(b) + i, len(b) + i + 1]) for i in range(0, len(l), 2)])
    assert [len(w) for w in faults.ladders(fit(bars, legs))] == [4] and faults.ladders(fit(bars[:2], legs)) == [] and faults.ladders(fit(bars, [f for f in legs if f[0, 0] < 100])) == []          # knitted on one side only: loose yarn

def test_dark_stripe_is_not_a_hole():
    rng = np.random.default_rng(0); im = np.full((600, 600, 3), 180, np.uint8); im[:, 280:320] = 60; a = im + rng.integers(0, 12, im.shape).astype(np.uint8); b = np.full((600, 600, 3), 180, np.uint8); cv2.circle(b, (300, 300), 30, (60, 60, 60), -1)
    assert not [h for h in faults.ground(a, 100) if h[3] < 2.6] and [h[:2] for h in faults.ground(b + rng.integers(0, 12, b.shape).astype(np.uint8), 100) if h[3] < 2.6]

def test_a_light_table_shows_through_too():
    rng = np.random.default_rng(0); b = np.full((600, 600, 3), 90, np.uint8); cv2.circle(b, (300, 300), 35, (230, 230, 230), -1); assert [h for h in faults.ground(b + rng.integers(0, 12, b.shape).astype(np.uint8), 100) if h[2] > faults.HOLE and h[3] < 1]
