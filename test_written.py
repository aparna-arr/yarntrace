"""Written knit and purl rows laid on the marks a built fabric would show. Nothing is trained on it."""
import numpy as np
import sheet, stitches as st, texture as tx, written as wr
from test_texture import shown

F = wr.faces(['p2, k4', 'k2, p4', 'k, p2, k3', 'p, k2, p3'], 0); OTHERS = {'steps': F, 'ribs': wr.faces(['k3, p3', 'k3, p3']), 'blocks': wr.faces(['k3, p3', 'k3, p3', 'p3, k3', 'p3, k3']), 'plain': wr.faces(['k', 'p'])}
piece = lambda F, rows=18, cols=16, at=(1, 2): np.array([[F[(r + at[0]) % len(F), (c + at[1]) % F.shape[1]] for c in range(cols)] for r in range(rows)])

def test_faces_are_what_the_front_shows():
    f = st.knit(6, ['p2, k4', 'k2, p4']); look = [[int(f['face'][l] == 'purl') for l in f['path'] if l[1] == r] for r in (0, 1)]; assert wr.faces(['p2, k4', 'k2, p4']).tolist() == [look[0][::-1], look[1]]

def test_a_repeat_and_edge_stitches_line_up():
    """Multiple of 3 plus 1: wrong side rows start at the other end, one stitch into the repeat."""
    rows, n = ['k, p, p', 'k, k, p'], 13; whole = [(st.parse(r) * 5)[:n] for r in rows]; W = np.array([[(s == 'p') != (i == 1) for s in (r if i else r[::-1])] for i, r in enumerate(whole)], int)
    fits = lambda F: any((np.roll(np.tile(F, (1, 6)), k, 1)[:, :n] == W).all() for k in range(3)); assert fits(wr.faces(rows, 1)) and not fits(wr.faces(rows))

def test_the_right_pattern_is_named_and_laid():
    W = piece(F); M = shown(W); O = wr.among([M[:4]], *M[4:], OTHERS); n, _, R = O[0]; assert n == 'steps' and R['named'] and R['sure'] and not R['back'] and wr.mistakes(R, *M[4:]) in (None, [])
    G = sheet.whole(R, *M[4:])['faces'][2:-2, 2:-2]; assert any((G == W[i:i + G.shape[0], j:j + G.shape[1]]).all() for i in range(W.shape[0] - G.shape[0] + 1) for j in range(W.shape[1] - G.shape[1] + 1))

def test_the_other_side_of_the_fabric_is_known():
    W = piece(wr.back(F)); M = shown(W); n, _, R = wr.among([M[:4]], *M[4:], OTHERS)[0]; assert n == 'steps' and R['back'] and R['sure']; assert wr.same(wr.back(wr.back(F)), F) and wr.same(OTHERS['blocks'], wr.back(OTHERS['blocks']))

def test_a_pattern_that_is_not_in_the_photo_is_not_named():
    W = piece(F); M = shown(W); O = wr.among([M[:4]], *M[4:], {k: OTHERS[k] for k in ('blocks', 'plain')}); assert not O or not O[0][2]['named'] and not O[0][2]['sure']

def test_a_purl_for_a_knit_is_found_at_its_stitch():
    W = piece(F); W[9, 8] ^= 1; M = shown(W, lost=0., turn=0.); R = wr.among([M[:4]], *M[4:], {'steps': F})[0][2]; D = wr.mistakes(R, *M[4:]); assert R['sure'] and D and D[0]['row'] == (9 + 1) % 4 + 1 and all(d['row'] in (D[0]['row'], D[0]['row'] % 4 + 1, (D[0]['row'] - 2) % 4 + 1) for d in D)
    col = (8 + 2) % 6; assert D[0]['stitch'] == (col + 1 if (D[0]['row'] - 1) % 2 else 6 - col) and len(D) <= 2

def test_a_plain_side_does_not_pass_for_a_pattern_that_is_mostly_purl():
    G = wr.faces(['p5, k3', 'p3, k5', 'p5, k3', 'p8', 'p, k3, p4', 'k4, p3, k', 'p, k3, p4', 'p8']); M = shown(piece(G, 20, 20)); one = lambda P: wr.among([M[:4]], *M[4:], P); O = one({'plain': OTHERS['plain']}); assert not O or not O[0][2]['named'] and not O[0][2]['sure']; assert one({'weave': G})[0][2]['sure']

def test_two_wrong_stitches_side_by_side_are_one_mistake():
    W = piece(F, 20, 20); W[9, 8:10] ^= 1; M = shown(W, lost=0., turn=0.); D = wr.mistakes(wr.among([M[:4]], *M[4:], {'steps': F})[0][2], *M[4:]); assert D and D[0]['sure'] and D[0]['many'] in (2, 3) and D[0]['row'] == (9 + 1) % 4 + 1

def test_a_row_worked_wrong_is_found_as_a_row():
    W = piece(F, 20, 20); W[9] = 1 - W[9]; M = shown(W); D = wr.mistakes(wr.among([M[:4]], *M[4:], {'steps': F})[0][2], *M[4:]); assert D and D[0]['sure'] and D[0]['name'].startswith('the whole row') and D[0]['row'] == (9 + 1) % 4 + 1
