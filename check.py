"""One way in: a photo, and the rows of the pattern if they are known, to the program that reads that kind of fabric. Each prints the mistakes with how to mend them and draws them on the photo."""
import runpy, sys
import stitches as st

def reader(rows):
    """Which program: rows as one repeat, right side row first, parted by '/', 'round: ...' for a piece worked in the round; None: no pattern known"""
    if rows is None: return 'faults'
    from chart import moved
    S = [s for t in rows.removeprefix('round:').split('/') for s in st.parse(moved(t.strip())[1])]
    if rows.startswith('round:') or any(st.cross(s) or s[:2] == 'sl' for s in S): return 'cables'
    return 'written' if all(s in 'kp' for s in S) else 'chart'

if __name__ == '__main__':                                       # python3 check.py weights.pth in.jpg out.jpg ["row 1 / row 2 / ..."]
    if len(sys.argv) not in (4, 5): sys.exit('python3 check.py weights.pth in.jpg out.jpg ["row 1 / row 2 / ..."]')
    n = reader(sys.argv[4] if len(sys.argv) == 5 else None); print({'faults': 'no rows given: read as plain knitting', 'cables': 'read as cables, slipped stitches or a piece in the round', 'chart': 'read as lace', 'written': 'read as knits and purls'}[n]); sys.argv[0] = n + '.py'; runpy.run_module(n, run_name='__main__')
