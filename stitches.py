"""General yarn path model: any flat knitting written as rows of stitches -> loops, and what each is pulled through.

Each stitch is described on its own, so nothing here depends on a particular pattern. Rules come from diagrams and
published stitch descriptions, see KNITTING.md. Not training data: it checks traces and predicts what a drop leaves.

A row is a list of stitches in the order they are worked. Even rows are right side, worked right to left.
Knit and purl are named as worked; `face` says how a loop looks from the right side.
"""
import re

# name: (loops used, loops made, stack). stack = used loops from front to back as seen from the side being worked,
# counted in the order they are worked (0 = first). On a wrong side row the right side shows the reverse. Sources in KNITTING.md; those marked ? are derived from the needle's path, not seen in a diagram.
ST = {'k': (1, 1, (0,)), 'p': (1, 1, (0,)), 'yo': (0, 1, ()), 'sl': (1, 0, (0,)), 'slf': (1, 0, (0,)), 'slb': (1, 0, (0,)),
      'k2tog': (2, 1, (1, 0)), 'ssk': (2, 1, (0, 1)), 'skp': (2, 1, (0, 1)), 'p2tog': (2, 1, (1, 0)), 'ssp': (2, 1, (0, 1)),
      'p3tog': (3, 1, (2, 1, 0)), 
      'k3tog': (3, 1, (2, 1, 0)), 'sssk': (3, 1, (0, 1, 2)), 'sk2p': (3, 1, (0, 2, 1)), 'ssksp': (3, 1, (2, 0, 1)), 'cdd': (3, 1, (1, 0, 2)),      # ? except the top loop
       'kfb': (1, 2, (0,)),
      'kyok': (1, 3, (0,)), 'm5': (1, 5, (0,)), 'm7': (1, 7, (0,)), 'm9': (1, 9, (0,)),       # k, yo, k, ... all into one loop: the yarn overs between ('wrap') go round the needle only, behind the loop's head
      'ktbl': (1, 1, (0,)), 'm1': (0, 1, ()),                      # ktbl twists the loop it is worked into; m1 (backward loop) is itself twisted
      'drop': (1, 0, (0,))}                                        # mistake: falls off the needle, nothing holds it

for _n in range(4, 12): ST |= {f'k{_n}tog': (_n, 1, tuple(range(_n))[::-1]), f'p{_n}tog': (_n, 1, tuple(range(_n))[::-1]), f'ssk{_n}': (_n, 1, tuple(range(_n)))}          # many at once: nupps, the tops of leaves

OVER = {'k2o': ['k', 'k'], 'k3o': ['k', 'k', 'k'], 'kyoko': ['k', 'yo', 'k'], 'kyoo': ['k', 'yo'], 'yoko': ['yo', 'k']}          # sl1, k2, psso: the slipped loop is lifted over all that was made since, so each of them comes up through it as well as through its own loop
OVER |= {n + 't': s for n, s in OVER.items()}          # ...t: slipped as if to purl, so its legs stay crossed under the stitches; slipped as if to knit it turns round and they lie open
for _n, _s in OVER.items(): ST[_n] = (1 + _s.count('k'), len(_s), tuple(range(1 + _s.count('k'))))

PURLS = {'p', 'p2tog', 'ssp', 'p3tog'} | {f'p{n}tog' for n in range(4, 12)}
MANY = {'kyok', 'm5', 'm7', 'm9'}                                  # worked as a purl

def cross(s):
    """A cable: 'c4f' = 2 loops held in front while the next 2 are knit; '2/1 rpc' = 2 knit stitches pass to the right in front of 1, which is purled; lc, rc, lpc, rpc as in charts; 'c4fp': all of it purled, a cable crossed on a wrong side row. '2/1/2 rc', '2/1/2 lpc': three parts, the middle one stays where it is, behind both others, and is purled in rpc, lpc; '2/1f/2 rc': in front of both. As seen from the side being worked. -> loops taken aside first, loops worked before them, are the first ones in front, stitches made in order, loops that stay in the middle, are those in front; None if it is no cable"""
    if m := re.fullmatch(r'c(\d+)([fb])(p?)', s): a = int(m[1]); return a // 2, a - a // 2, m[2] == 'f', ['p' if m[3] else 'k'] * a, 0, False
    if m := re.fullmatch(r'(\d+)/(\d+) ?([rl])(p?)c', s): f, h = int(m[1]), int(m[2]); under = ['p' if m[4] else 'k'] * h; return (f, h, True, under + ['k'] * f) + (0, False) if m[3] == 'l' else (h, f, False, ['k'] * f + under, 0, False)
    if (m := re.fullmatch(r'(\d+)/(\d+)(f?)/(\d+) ?([rl])(p?)c', s)) and not (m[3] and m[6]): f, n, h = int(m[1]), int(m[2]), int(m[4]); mid = ['p' if m[6] else 'k'] * n; return (f, h, True, ['k'] * h + mid + ['k'] * f, n, bool(m[3])) if m[5] == 'l' else (h, f, False, ['k'] * f + mid + ['k'] * h, n, bool(m[3]))

def uses(s):
    """Loops a stitch or cable takes up"""
    x = cross(s); return x[0] + x[1] + x[4] if x else ST[s][0]

def parse(text):
    """'k2, (yo, ssk) x3, c4f' -> list of stitches. Cables: see cross()."""
    while m := re.search(r'\(([^()]*)\)\s*x\s*(\d+)', text): text = text[:m.start()] + ', '.join([m[1]] * int(m[2])) + text[m.end():]
    for n, s in OVER.items():                                    # sl1 is as if to purl, sl1k as if to knit
        if n[-1] == 't': text = re.sub(r'\bsl ?1(k?), (' + ', '.join(f'(?:{q}|{q}1)' for q in s) + '|' + (f'k{len(s)}' if set(s) == {'k'} else '-') + r'), psso\b', lambda m: n[:-1] if m[1] else n, text)
    out = []
    for w in filter(None, (t.strip() for t in text.split(','))):
        m = re.fullmatch(r'(k|p|sl) ?(\d+)(?: wyi([fb]))?', w)       # sl1 wyif / wyib: the yarn passes in front of / behind the slipped stitch, as the knitter sees it; sl1 alone: on the wrong side of the fabric
        out += [m[1] + (m[3] or '')] * int(m[2]) if m else [w]
    return out

def flat(rounds):
    """One repeat worked in the round, every round from the right side -> the same fabric as rows worked back and forth, twice over if the rounds are odd in number"""
    back = {'k': 'p', 'k2tog': 'p2tog', 'ssk': 'ssp', 'skp': 'ssp', 'k3tog': 'p3tog', 'yo': 'yo'}; back |= {p: k for k, p in back.items() if k != 'skp'}
    turned = lambda s: s + 'p' if re.fullmatch(r'c\d+[fb]', s) else back[s]          # held in front as the worker sees it both times: the group on the other side then ends up behind
    return [', '.join([turned(s) for s in parse(t)[::-1]]) if r % 2 else t for r, t in enumerate(rounds * (1 + len(rounds) % 2))]

def knit(cast_on, rows):
    """A row ending in 'turn' leaves the rest unworked (short row), on purpose or by mistake.
    -> dict(path, through, face, crossed, live, around). through[loop] = loops it is pulled through, front first if known. around[loop]: the loop a 'wrap' lies behind, between two others made from it. inside[loop]: the slipped loop that was lifted over it, see OVER. bent: those of them whose legs are crossed. passed[loop]: the slipped stitches the yarn went past on its way to this loop, [(slipped loop, row, 'front' or 'back')], front as seen from the right side."""
    path = [('co', -1, i) for i in range(cast_on)]
    through, face, crossed, off, around = {l: [] for l in path}, {}, [], [], {}; inside = {}; bent = set(); passed = {}; past = []
    left, right = [], list(path)                                 # needle tips: left[0] and right[-1]
    for r, row in enumerate(rows):
        row = parse(row) if isinstance(row, str) else row
        left, right, n = right[::-1], left[::-1], 0              # turn the work
        def make(name, src, turned=False):
            nonlocal n
            l = (name, r, n); n += 1
            path.append(l); through[l] = src
            if past: passed[l] = past[:]; past.clear()
            face[l] = 'over' if name in ('yo', 'wrap') else 'knit' if ((name not in PURLS) == (r % 2 == 0)) != turned else 'purl'
            right.append(l)
        short = row[-1] == 'turn'
        for s in row[:-1] if short else row:
            if x := cross(s):                                    # the groups change places, then they are worked
                h, mid = x[0], x[4]; a = h + mid + x[1]; grp = left[:a]; assert len(grp) == a, f'row {r}: too few stitches for {s}'
                A, M, B = grp[:h], grp[h:h + mid], grp[h + mid:]; left[:a] = B + M + A; crossed.append((r, A, B, 'front' if x[2] == (r % 2 == 0) else 'back')); crossed += [(r, q, M, 'front' if (r % 2 == 0) != x[5] else 'back') for q in (A, B) if M]          # front as seen from the right side
                for q in x[3]: make(q, [left.pop(0)])
                continue
            use, new, stack = ST[s]
            assert len(left) >= use, f'row {r}: ran out of stitches at {s}'
            got = [left.pop(0) for _ in range(use)]
            if s in ('sl', 'slf', 'slb'): right += got; past.append((got[0], r, 'back' if s == 'sl' or (s == 'slf') != (r % 2 == 0) else 'front')); continue
            if s == 'drop': off += got; continue
            if s in OVER:
                own = iter(got[1:])
                for q in OVER[s]:
                    make(q, [got[0]] if q == 'yo' else [got[0], next(own)]); inside[path[-1]] = got[0]
                if s[-1] == 't': bent.add(got[0])
                continue
            if stack: got = [got[i] for i in stack]
            if s in MANY:
                for q in range(new):
                    make('wrap' if q % 2 else s, [] if q % 2 else got)
                    if q % 2: around[path[-1]] = got[0]
                continue
            for q in range(new): make(s, got, turned=q == 1)               # kfb: its second stitch is worked through the back and shows as a purl bump
        assert short or not left, f'row {r}: {len(left)} stitches not worked'
    return dict(path=path, through=through, face=face, crossed=crossed, live=right + left, off=off, around=around, inside=inside, bent=bent, passed=passed)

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

def column(f, loop):
    """The loops below a live loop, following the front (or only) loop down, and where the column starts."""
    out = [loop]
    while f['through'][out[-1]]: out.append(f['through'][out[-1]][0])
    return out

def signs(made, plan):
    """What a knitter could see: compare the fabric made with the fabric planned."""
    starts = lambda f: sorted(l[0] for l in map(lambda x: column(f, x)[-1], f['live']) if l[0] != 'co')
    new = starts(made)
    for x in starts(plan):
        if x in new: new.remove(x)
    tall = {len(column(made, x)) for x in made['live']}, {len(column(plan, x)) for x in plan['live']}
    drops = [x for x in unheld(made) if x[0] != 'yo']            # a dropped yarn over leaves slack, not a loop
    return dict(count=len(made['live']) - len(plan['live']), free_loops=len(drops), new_columns=new,
                slack=len([x for x in unheld(made) if x[0] == 'yo']), uneven=len(tall[0]) > len(tall[1]),
                crossed=[c[3] for c in made['crossed']] != [c[3] for c in plan['crossed']])

def diagnose(s):
    """Signs -> name of the mistake. The table is TECHknitting's "Hole in my knitting" and cable posts, see KNITTING.md."""
    if s['crossed']: return 'cable crossed the wrong way'
    if s['free_loops'] and 'yo' in s['new_columns'] and s['count'] == 0: return 'dropped stitch with accidental yarn over'
    if s['free_loops'] and s['count'] < 0: return 'dropped stitch'
    if 'yo' in s['new_columns'] and s['count'] > 0: return 'accidental yarn over'
    if s['uneven'] and s['count'] == 0: return 'turned mid-row'
    if s['slack'] and s['count'] == 0: return 'enlarged stitch'
    if s['count'] < 0: return 'missed yarn over or increase'
    return 'nothing found' if not any(s.values()) else 'unknown'
