"""A ladder drawn as plain lines: counting, not a stand-in for photos."""
import numpy as np, dropped

def drawn(n, thick=9, gap=26):
    import cv2
    m = np.zeros((600, 700), np.uint8); cv2.rectangle(m, (60, 380), (640, 560), 1, -1); cv2.rectangle(m, (60, 60), (150, 400), 1, -1); cv2.rectangle(m, (550, 60), (640, 400), 1, -1); cv2.circle(m, (350, 380), 1, 1, -1)
    for k in range(n): cv2.line(m, (150, 340 - gap * k), (550, 340 - gap * k), 1, thick)
    return m > 0

def test_loose_strands_are_counted():
    for n in (2, 3, 4, 6): R = dropped.ladder(np.zeros((600, 700, 3), np.uint8), drawn(n)); assert R and R['rows'] == n, (n, R and R['ways'])

def test_no_loose_strand_no_answer(): assert dropped.ladder(np.zeros((600, 700, 3), np.uint8), drawn(0)) is None

def test_what_the_rows_were():
    R, left = dropped.undone(['ssk, yo', 'p2'], 4, 109); assert [r for r, _ in R] == [109, 108, 107, 106] and left == ['ssk']; assert dropped.undone(['ssk, yo', 'p2'], 3, 109)[1] == ['p', 'p']

def test_views_vote():
    v = lambda n: dict(rows=n); assert dropped.together([v(4), v(4), None, v(5)]) == (4, 2, 3) and dropped.together([v(4), v(5)])[0] is None

def mesh(gone, tail=False):
    """Holes in rows parted by columns and bars; `gone`: rows of one column taken out, their yarn left as single strands."""
    import cv2
    im = np.full((700, 700, 3), 225, np.uint8); red = (40, 40, 200)
    for x in range(60, 660, 64): cv2.line(im, (x, 60), (x, 640), red, 24)
    for y in range(60, 660, 64): cv2.line(im, (48, y), (648, y), red, 16)
    if gone:
        x, y0, y1 = 316, 60 + 8, 60 + 64 * gone + 24; cv2.rectangle(im, (x - 52, y0), (x + 52, y1 - 32), (225,) * 3, -1)
        for k in range(1, gone): cv2.line(im, (x - 60, 60 + 64 * k + 6), (x + 60, 60 + 64 * k - 6), red, 8)
    if tail: cv2.ellipse(im, (560, 50), (70, 34), 0, 180, 360, red, 8)
    return im

def test_a_dropped_column_is_found():
    R = dropped.find(mesh(4)); assert R and abs(R['at'][0] - 316) < 30 and 60 < R['at'][1] < 320, R

def test_sound_mesh_and_a_yarn_tail_are_no_drop(): assert dropped.find(mesh(0)) is None and dropped.find(mesh(0, True)) is None

def test_too_few_holes_no_answer(): assert dropped.find(mesh(4)[:200, :200]) is False
