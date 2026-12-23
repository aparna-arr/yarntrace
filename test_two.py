"""Two textures in one photo: the built marks of a knit part whose purl columns are hidden and of the plain part round it are read back."""
import numpy as np, pytest
import texture as tx, two, fabric3d as f3
from test_texture import shown

@pytest.fixture(autouse=True)
def fewer_windows(monkeypatch): monkeypatch.setattr(two, 'MOST', 30)          # the built pieces are small

def beside(P=30., hidden=1.5, bumps=True):
    """Knit columns `hidden` stitches wide left, plain fabric right, on the same rows."""
    c, a, w, p, H, W = shown(np.zeros((14, 8), int), P, turn=0., seed=1); d, b, v, _, H2, W2 = shown(np.full((14, 11), int(bumps)), P, turn=0., seed=2)
    return np.r_[c * [hidden, 1], d + [W * hidden, 0]], np.r_[np.arctan2(np.sin(a), np.cos(a) * hidden), b], np.r_[w, v], p, max(H, H2), W * hidden + W2, W * hidden

@pytest.mark.parametrize('hidden, bumps, n', [(1.5, True, 2), (1.5, False, 2), (1., True, 1)])
def test_two_parts_make_one_string(hidden, bumps, n):
    c, a, w, p, H, W, seam = beside(hidden=hidden, bumps=bumps); R = two.read(c, a, w, p, H, W); assert R and R['two']['n'] == n and ('k1, p1' in R['name']) == (n == 2) and ('purl bumps' in R['name']) == bumps
    F = R['faces']; left, right = F[4:-4, 2:8], F[4:-4, -5:-2]; assert (right == int(bumps)).mean() > .9 and (left.mean(0) == [0, 1] * 3).all() | (left.mean(0) == [1, 0] * 3).all() if n == 2 else left.mean() < .1
    assert R['two']['traced'] > .7 and len(R['X']) == len(R['inside'])

@pytest.mark.parametrize('face', [0, 1])
def test_one_texture_is_not_two(face): c, a, w, p, H, W = shown(np.full((14, 14), face), turn=2.); assert two.read(c, a, w, p, H, W) is None

def test_wide_ribbing_is_not_two_parts(): c, a, w, p, H, W = shown((np.mgrid[:16, :18][1] // 3 % 2), turn=2.); assert two.read(c, a, w, p, H, W) is None
