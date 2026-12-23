"""Built fabric turned any way: the direction of its columns is found, and places come back to where they were. Nothing is trained on it."""
import cv2, numpy as np, pytest
import texture as tx, turned as tu
from test_texture import shown

R, C = np.mgrid[:20, :14]
@pytest.mark.parametrize('faces', [0 * R, 0 * R + 1, R % 2, C // 2 % 2], ids=['knit', 'purl', 'garter', 'k2p2'])
@pytest.mark.parametrize('turn', [90, 50, -60, 10])
def test_which_way_the_columns_run(faces, turn):
    """shown() turns the fabric to the left, so it has to be turned back by as much."""
    T = tu.ways(*shown(faces, turn=turn)); deg = T[0][0]; want = (90 - turn) % 180 - 90 if abs(turn) > 30 else 0
    assert abs((deg - want + 90) % 180 - 90) <= 15, T

@pytest.mark.parametrize('deg', [90, -90, 45, 30, -60])
def test_places_come_back(deg):
    im = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8), (0, 0), 5); up, home, core = tu.upright(im, deg); assert up[core].shape[:2] == tu.rectangle(200, 300, deg)[::-1]
    y, x = core; q = np.random.default_rng(1).uniform([x.start + 5, y.start + 5], [x.stop - 6, y.stop - 6], (50, 2)).round(); x = home(q); assert (x > -1).all() and (x < [300, 200]).all()
    there = cv2.remap(im, x[:, :1].astype(np.float32), x[:, 1:].astype(np.float32), cv2.INTER_LINEAR)[:, 0].astype(int); assert np.abs(there - up[q[:, 1].astype(int), q[:, 0].astype(int)]).max() < 8
