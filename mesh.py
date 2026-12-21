"""Yarn path of the lace mesh (yo, ssk on the right side; purl back), as loops and what each is pulled through.

Rules come from diagrams, see KNITTING.md "Yarn path rules". Not training data: a checker for traces and a way to
predict what a dropped stitch leaves behind.
Loops: S = ssk, Y = yarn over, P = purl worked into S, Q = purl worked into Y. Columns count from the right, as knitted.
"""

def mesh(cols, pairs):
    """-> (path, through): loops in yarn order, and for each loop the loops it is pulled through (front one first)."""
    path, through = [], {}
    for r in range(0, 2 * pairs, 2):
        for c in range(cols):                                    # right side, worked right to left: ssk, yo
            s, y = ('S', r, c), ('Y', r, c)
            # ssk takes the purled ssk (right, on top) and the purled yarn over to its left (behind)
            through[s] = [('P', r - 1, c), ('Q', r - 1, c)] if r else []
            through[y] = []                                      # wrapped over the needle, through nothing
            path += [s, y]
        for c in reversed(range(cols)):                          # wrong side, worked back the other way
            q, p = ('Q', r + 1, c), ('P', r + 1, c)
            through[q], through[p] = [('Y', r, c)], [('S', r, c)]
            path += [q, p]
    return path, through

def drop(through, loop, rows):
    """Drop a live loop and let it run down. -> (rows that become loose strands, free loops left, yarn overs undone)."""
    held = {}
    for a, bs in through.items():
        for b in bs: held.setdefault(b, set()).add(a)
    gone, free, yo, todo = set(), set(), set(), [loop]
    while todo:
        x = todo.pop()
        if held.get(x, set()) - gone: continue                   # another loop still holds it
        if x[1] <= loop[1] - rows: free.add(x); continue
        gone.add(x)
        if not through[x] and x[0] == 'Y': yo.add(x)
        todo += through[x]
    return sorted({x[1] for x in gone}), sorted(free), sorted(yo)

if __name__ == '__main__':
    path, through = mesh(4, 4)
    top = max(r for _, r, _ in path)
    held = {b for bs in through.values() for b in bs}
    assert len(path) == len(set(path)) == 4 * 4 * 4
    assert all(l in held for l in path if l[1] < top)            # every loop below the needle is held by one above
    assert all(sum(l[1] == r for l in path) == 8 for r in range(top + 1))   # constant width: 2 loops per column
    for n in (1, 2, 3, 4): print(n, 'rows down from a purled ssk:', *drop(through, ('P', top, 1), n))
    print('dropped purled yarn over:', *drop(through, ('Q', top, 1), 4))
