"""How a knitter mends each mistake the programs name, without ripping back: which stitches come off the needle, how far down they are undone, and how the loose strands go back in.

What has to come off follows from the yarn: whatever stands on a wrong loop has to be undone with it, nothing else (ladder). A mend is good if the piece with the mistake and the piece as the
pattern has it are the same outside the stitches undone, in the same order along the one yarn (same_but), because only then can the loose strands be worked into the right thing where they lie.
How to work them back in is from the pages in KNITTING.md, "Mending"."""
import stitches as st

def ladder(f, held, overs=()):
    """All loops that come undone when the loops worked into the loops held are let go (those stay, live), and the yarn overs overs with what stands on them"""
    out = set(overs); held = set(held)
    for l in f['path']:
        if any(s in held or s in out for s in f['through'][l]): out.add(l)
    return out

def _rest(f, gone, held):
    """What is left: each row along the yarn, loops named by what they are worked into; stretches undone are gaps"""
    name, out = {}, []
    for l in f['path']:
        for s, r, side in f['passed'].get(l, ()): out.append((r, 'gap') if s in gone or s in held else (r, 'past', side))          # no loop there, only the strand that goes past a slipped one
        if l in gone: step = l[1], 'gap'
        else: name[l] = step = (l[1], l[0], *(name.get(s, 'gone') for s in f['through'][l])) if f['through'][l] else (l[1], l[0], l[2] if l[0] == 'co' else 0)
        out.append(step)
    out = [s for i, s in enumerate(out) if not (i and s == out[i - 1] and s[1] == 'gap')]
    on = {s for l, S in f['through'].items() if l not in gone for s in S}; return out + [(r, side) for r, A, B, side in f['crossed'] if on & set(A) and on & set(B)]          # which group is in front is settled only where strands of both are left

def same_but(wrong, right, row, first, n, over=False):
    """Can stitches first to first + n - 1 of the row below row (0 up, counted along the yarn) be undone and worked again so that the wrong piece (stitches.knit) becomes the right one? over: with the yarn overs in or beside them in that row"""
    gone = []
    for f in (wrong, right):
        below = [l for l in f['path'] if l[1] == row - 1]; held = set(below[first:first + n]); L = [l for l in f['path'] if l[1] == row]; Y = []
        if over:                                                 # n = 0: only the strand between two stitches
            for i, l in enumerate(L):
                if l[0] == 'yo': before = sum(len(f['through'][q]) for q in L[:i]); at = len(below) - before; Y += [l] if first <= at <= first + n else []
        gone.append((ladder(f, held, Y), held))
    A, B = _rest(wrong, *gone[0]), _rest(right, *gone[1]); bare = lambda X: [s for s in X if s[1] != 'gap']; return A == B if n else bare(A) == bare(B)          # n = 0: between two stitches there is a strand in every row to work with

def smallest(wrong, right, row, over=False):
    """-> (first, n) of the fewest neighbouring stitches in the row below that will do, or None"""
    w = sum(l[1] == row - 1 for l in right['path']); return next(((i, n) for n in range(0 if over else 1, w + 1) for i in range(w - n + 1) if same_but(wrong, right, row, i, n, over)), None)

BACK = 'work them up again, lowest strand first, one strand a row, knits (seen from the front) pulled through to the front, purls to the back'
def _crossed(d, K, all_, straight=0):
    r = (d['row'] - 1) % len(K['face']); own = next(x for x in K['crossed'] if x[0] == r and x[1] == d['first']); i = [(own[1] + q) % K['face'].shape[1] for q in range(own[2])]; m = int((K['arm'][r, i] == 1).sum()); side = {'r': 'right', 'l': 'left'}[own[3]]
    n, h = (int((K['arm'][r, i] == q).sum()) for q in (2, -2)); lay = f'lay them in front of the other {own[2] - m}' if not n else f'lay them in front of the {own[2] - m - n} that go the other way but behind the {n} in the middle'; middle = f', the {n + h} in the middle straight up, {"in front of" if n else "behind"} both' if n + h else ''
    if all_: return f"take all {own[2]} stitches of the cable off the needle, undo them to below row {all_}, {BACK}: at row {d['row']} the {m} that go to the {side} in front{middle}" + (f", at row {straight} straight across" if straight else '')
    return f"take only the {m} stitch{'es' * (m > 1)} off the needle that {'go' if m > 1 else 'goes'} to the {side} at this crossing, undo them to below row {d['row']}, {lay}, {BACK}; at crossings above, in front or behind as the pattern has it"

COLUMN = 'let the one column above it down to '; STRAND = 'lowest strand first, one strand a row'
KNIT, PURL = 'for a stitch that is a knit seen from the front, keep the strand behind and pull it through to the front', 'for one that is a purl seen from the front, keep the strand in front and pull it through to the back'; HOOK = 'each pulled from behind to the front, or from the front to the back where the stitch should be a purl seen from the front (in garter stitch every other row)'; REST = 'the rows above as the pattern has them'
TIGHT = 'It comes out tight: ease yarn in from the stitches on both sides'
MISSED = f"stretch the fabric there first: if a hole opens it was only drawn shut. If not, let nothing down there: lift the strand of that row between the two stitches onto a hook as an open loop, not twisted, and hook it up through the strands between the same two columns in the rows above, {STRAND}, {HOOK}, then onto the needle. {TIGHT}. If a stitch was made elsewhere to keep the count, let that column down first, the made stitch too"
FREE = f"catch the free loop at the foot of the hole; if a column goes on above the hole, let it down until its yarn over is undone too; then hook the caught loop up through the strands above it, {STRAND}, {HOOK}, then onto the needle"
EXTRA = f'count the stitches. One too many, an accidental yarn over: let that one column down, the yarn over too, and spread the slack over the stitches beside it. The right number or one too few, a dropped stitch: {FREE}'
LACE = 'In lace each strand has to give back all that its row had there: a separate loop for each stitch, side by side; for a decrease through all its loops, the one on top that the pattern has there; for a yarn over leave the strand open, not twisted'
DROPPED = f"{FREE}. {LACE}. Where the stitches beside it have closed up, the strands between them are still there: hook up through those. {TIGHT}. Only if there isn't enough yarn for that: sew the loop to a neighbour from behind and make one stitch near the side; the count is right then, the fabric isn't as written"
WAYS = (('no hole, but a column ends here', DROPPED), ('yarn over missing', MISSED), ('no hole', MISSED), ('hole where the pattern has none', EXTRA), ('a hole the pattern does not have', EXTRA), ('a hole without a yarn over', EXTRA),
        ('dropped stitch', DROPPED), ('accidental yarn over', EXTRA), ('hole with as many stitches', 'pull the stitch beside it: if it is only large, spread its yarn into the neighbours. A free loop at the foot: let the column down to where the hole starts and hook it up from that loop. Neither: a turn in the middle of a row, sew it shut or rip back'),
        ('the whole row', 'rip back to below this row and work the rows again as written; hooking up a whole row takes longer'))

def on_top(name):
    """The loops of a decrease from the front of the fabric to the back, by where they stood: 'left', 'middle', 'right' as seen from the front. Purled ones are worked from the back, where first and last change places too"""
    use, _, S = st.ST[name]; at = [{0: 'right', use - 1: 'left'}.get(i, 'middle' if use == 3 else f'{i + 1}th from the right') for i in range(use)]; return [at[::-1][i] for i in S[::-1]] if name in st.PURLS else [at[i] for i in S]

def fix(d, K=None):
    """The mend for one mistake (its dict from cables.faults, chart.mistakes, lace.faults, written.mistakes, faults.look), K: the chart from cables.chart where there is one. -> text, or None where there is nothing to say"""
    w = d['name']
    if w == 'crossed the wrong way' and K: return _crossed(d, K, 0)
    if w.startswith(('not crossed here', 'crossed two rows')) and K: b = len(K['face']); made = (d['row'] - 1 + (-2 if 'early' in w else 2)) % b + 1; return _crossed(d, K, made if 'early' in w else d['row'], made if w.startswith('crossed') else 0)
    if w == 'worked instead of slipped': front = K is not None and K['slip'][d['row'] - 1, d['column']] == 2; return COLUMN + f"below row {d['row']}, leave the strand of each row it should be slipped in lying {'in front of' if front else 'behind'} it, hook it up from the next strand on, {STRAND}, pulled through to the front (to the back where it should be a purl seen from the front)"
    if w == 'the yarn passes on the other side': front = K is not None and K['slip'][d['row'] - 1, d['column']] == 2; return COLUMN + f"the slipped stitch, bring it {'behind' if front else 'in front of'} the lowest loose strand, that of row {d['row']}, and leave that one unhooked; hook it up from the next strand on, {STRAND}, pulled through to the front (to the back where it should be a purl seen from the front)"
    if w.startswith('decrease leans the wrong way'):
        n = w.split('says ')[-1]; top = on_top(n) if n in st.ST and len(st.ST[n][2]) > 1 else None
        return COLUMN + 'the decrease and undo that too; put its stitches back on the hook with ' + (f'the {top[0]} one on top' + ''.join(f', then the {q} one' for q in top[1:-1]) + (f', the {top[-1]} one at the back' if len(top) > 2 else '') if top else 'the one on top that the pattern has there') + ', pull the strand through all of them from behind, and hook the column up'
    if w.startswith('looks like a '): n = d.get('many', 1); return (COLUMN if n == 1 else f'let each of these {n} columns down, one at a time, to ') + f"below row {d['row']}, so that the wrong stitch is undone too, and hook it up again, {STRAND}: {KNIT if w.endswith('knit') else PURL}; {REST}"
    if w.startswith('knits and purls'): return f"let these {d.get('many', 1)} columns down, one at a time, to below row {d['row']}, so that the wrong stitch is undone too, and hook each up again, {STRAND}, row {d['row']} the other way round, {REST}: {KNIT}, {PURL}"
    if 'a run from a dropped stitch' in w: return DROPPED
    return next((t for k, t in WAYS if w.startswith(k)), None)
