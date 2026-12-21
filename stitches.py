"""General yarn path model: any flat knitting written as rows of stitches -> loops, and what each is pulled through.

Each stitch is described on its own, so nothing here depends on a particular pattern. Rules come from diagrams and
published stitch descriptions, see KNITTING.md. Not training data: it checks traces and predicts what a drop leaves.

A row is a list of stitches in the order they are worked. Even rows are right side, worked right to left.
Knit and purl are named as worked; `face` says how a loop looks from the right side.
"""
import re

# name: (loops used, loops made, stack). stack = used loops from front to back as seen from the side being worked,
# counted in the order they are worked (0 = first). None = not claimed, no source found.
ST = {'k': (1, 1, (0,)), 'p': (1, 1, (0,)), 'yo': (0, 1, ()), 'sl': (1, 0, (0,)),
      'k2tog': (2, 1, (1, 0)), 'ssk': (2, 1, (0, 1)), 'skp': (2, 1, (0, 1)), 'p2tog': (2, 1, None),
      'k3tog': (3, 1, None), 'sk2p': (3, 1, None), 'ssksp': (3, 1, None), 'cdd': (3, 1, None), 'kfb': (1, 2, (0,))}

def parse(text):
    """'k2, (yo, ssk) x3, c4f' -> list of stitches. cNf / cNb = cable of N stitches, half in front / behind."""
    while m := re.search(r'\(([^()]*)\)\s*x\s*(\d+)', text): text = text[:m.start()] + ', '.join([m[1]] * int(m[2])) + text[m.end():]
    out = []
    for w in filter(None, (t.strip() for t in text.split(','))):
        m = re.fullmatch(r'(k|p|sl)(\d+)', w)
        out += [m[1]] * int(m[2]) if m else [w]
    return out

def knit(cast_on, rows):
    """-> dict(path, through, face, crossed, live). through[loop] = loops it is pulled through, front first if known."""
    live = [('co', -1, i) for i in range(cast_on)]
    path, through, face, crossed = list(live), {l: [] for l in live}, {}, []
    for r, row in enumerate(rows):
        row = parse(row) if isinstance(row, str) else row
        left, right, n = live[::-1] if r else live[:], [], 0     # turn the work; first row starts at the yarn's end
        def make(name, src):
            nonlocal n
            l = (name, r, n); n += 1
            path.append(l); through[l] = src
            face[l] = 'over' if name == 'yo' else 'knit' if (name[0] != 'p') == (r % 2 == 0) else 'purl'
            right.append(l)
        for s in row:
            if m := re.fullmatch(r'c(\d+)([fb])', s):            # cable: swap halves, then knit
                a = int(m[1]); h = a // 2; grp = left[:a]; assert len(grp) == a, f'row {r}: too few stitches for {s}'
                left[:a] = grp[h:] + grp[:h]; crossed.append((r, grp[:h], grp[h:], 'front' if m[2] == 'f' else 'back'))
                for _ in range(a): make('k', [left.pop(0)])
                continue
            use, new, stack = ST[s]
            assert len(left) >= use, f'row {r}: ran out of stitches at {s}'
            got = [left.pop(0) for _ in range(use)]
            if s == 'sl': right += got; continue
            if stack: got = [got[i] for i in stack]
            for _ in range(new): make(s, got)
        assert not left, f'row {r}: {len(left)} stitches not worked'
        live = right
    return dict(path=path, through=through, face=face, crossed=crossed, live=live)

def unheld(f):
    """Loops that nothing holds although they are not on the needle: dropped stitches."""
    held = {b for bs in f['through'].values() for b in bs}
    return [l for l in f['path'] if l not in held and l not in f['live']]

def drop(f, loop, rows):
    """Let a live loop run down. -> loops undone, loops left free at the bottom."""
    held = {}
    for a, bs in f['through'].items():
        for b in bs: held.setdefault(b, set()).add(a)
    gone, free, todo = set(), set(), [loop]
    while todo:
        x = todo.pop()
        if x in gone or held.get(x, set()) - gone: continue
        if x[1] <= loop[1] - rows: free.add(x); continue
        gone.add(x); todo += f['through'][x]
    return gone, free
