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
