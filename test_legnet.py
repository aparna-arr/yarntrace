"""Checks the map geometry without weights: legs written as maps must come back as the same legs."""
import numpy as np, torch, legnet

class Echo:
    """Answers with the maps the legs should give, at the asked size and flip."""
    def __init__(s, legs, w): s.legs, s.w = legs, w
    def __call__(s, x):
        H, W = x.shape[-2:]; k = W / 320; t = legnet.targets([l * k for l in s.legs], H, W, s.w * k)[:6]; p = torch.from_numpy(t)[None].clone(); m = x[0, 0]
        fx, fy = bool(m[:, 0].mean() > m[:, -1].mean()), bool(m[0].mean() > m[-1].mean()); d = [i for i, f in ((3, fx), (2, fy)) if f]; p = p.flip(d) if d else p
        if fx != fy: p[:, 3] *= -1
        p[:, [0, 1, 5]] = torch.logit(p[:, [0, 1, 5]].clamp(1e-4, 1 - 1e-4)); return p

def test_round_trip():
    L = [np.array(l, float) for l in ([[60, 60], [80, 110]], [[130, 60], [110, 110]], [[200, 150], [250, 170]])]
    y, x = np.mgrid[:320, :320]; im = np.repeat(((x + 2 * y) // 4)[..., None], 3, 2).astype(np.uint8)
    F = legnet.find(Echo(L, 16), im, legnet.PITCH)['fragments']; assert len(F) == 3
    for l in L: assert min(min(np.abs(f[[0, 2]] - l[::s]).max() for s in (1, -1)) for f in F) < 6          # one map cell is 4 px

def test_far_pixels_do_not_count():
    t = legnet.targets([np.array([[40., 40], [60, 80]])], 192, 192, 14); assert t[6, 15, 12] == 1 and t[6, 40, 40] == 0

def test_row_is_across_the_legs():
    F = [np.array([[x, y], [x + s * 8, y + 25.]]) for x in range(0, 90, 30) for y in (0, 30) for s in (-1, 1)]
    assert abs(legnet.across(F, (2, 30))[1]) < 3 and list(legnet.across(F, (30, 2))) == [30, 2]

def test_bars_are_told_by_direction():
    L = [np.array([[x, y], [x + s * 8, y + 25.]]) for x in range(0, 90, 30) for y in (0, 30) for s in (-1, 1)]; B = [np.array([[0, 50.], [25, 52]])]
    R = legnet.sort_kinds(dict(fragments=L + B, bars=[]), np.array([30., 0])); assert len(R['bars']) == 1 and len(R['fragments']) == 12
    P = [b[:, ::1] + [0, k * 9] for b in B for k in range(8)]; assert abs(legnet.column([], P)[0][1]) > .99       # purl side: only bars, the column is still upright

def test_stitch_size_where_strands_pass_for_legs():
    """Measured on two ribbing photos: one with stitches about 22 px wide whose yarn shows its strands, one where they don't disturb."""
    (z, *_), known = legnet.judge(np.geomspace(11, 60, 7), [.304, .267, .266, .199, .037, 0, 0]); assert 18 < z < 25 and not known
    Z, known = legnet.judge(np.geomspace(11, 190.9, 12), [.275, .391, .582, .814, 1.092, .46, 0, 0, 0, 0, 0, 0]); assert len(Z) == 1 and 27 < Z[0] < 32 and known
