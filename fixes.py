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

BACK = 'work them up again, lowest strand first, one strand a row'
def _crossed(d, K, all_):
    r = (d['row'] - 1) % len(K['face']); own = next(x for x in K['crossed'] if x[0] == r and x[1] == d['first']); i = [(own[1] + q) % K['face'].shape[1] for q in range(own[2])]; m = int((K['arm'][r, i] == 1).sum()); side = {'r': 'right', 'l': 'left'}[own[3]]
    if all_: return f"take all {own[2]} stitches of the cable off the needle, undo them to below row {all_}, {BACK}, the {m} that go to the {side} in front at row {d['row']}"
    return f"take only the {m} stitches off the needle that go to the {side} at this crossing, undo them to below row {d['row']}, lay them in front of the other {own[2] - m}, {BACK}; at crossings above, in front or behind as the pattern has it"

COLUMN = 'let the one column above it down to '
KNIT, PURL = 'for a knit keep the strand behind and pull it through to the front', 'for a purl keep the strand in front and pull it through to the back'
MISSED = 'stretch the fabric there first: if a hole opens it was only drawn shut. If not, let nothing down that is already worked: lift the strand between the two stitches in that row onto a hook and work it up as a new column, one strand a row; then ease yarn into the hole from the stitches beside it. If a stitch was made elsewhere to keep the count, take that one out'
EXTRA = 'if the count is one too many, an accidental yarn over: let that one column down to the hole and spread the slack, or sew the hole shut and work two stitches together. If the count is right or one too few, a dropped stitch: catch the free loop at the foot of the hole first'
DROPPED = 'catch the free loop with a hook before it runs. If the strands above it still lie loose, hook it up through them, one strand a row; if the stitches have closed over it, sew it to a neighbour from behind and make one stitch near the side'
WAYS = (('no hole, but a column ends here', DROPPED), ('yarn over missing', MISSED), ('no hole', MISSED), ('hole where the pattern has none', EXTRA), ('a hole the pattern does not have', EXTRA), ('a hole without a yarn over', EXTRA),
        ('dropped stitch', DROPPED), ('accidental yarn over', EXTRA), ('hole with as many stitches', 'pull the stitch beside it: if it is only large, spread its yarn into the neighbours. A free loop at the foot: let the column down to where the hole starts and hook it up from that loop. Neither: a turn in the middle of a row, sew it shut or rip back'),
        ('the whole row', 'rip back to below this row; hooking up a whole row takes longer'))

def fix(d, K=None):
    """The mend for one mistake (its dict from cables.faults, chart.mistakes, lace.faults, written.mistakes, faults.look), K: the chart from cables.chart where there is one. -> text, or None where there is nothing to say"""
    w = d['name']
    if w == 'crossed the wrong way' and K: return _crossed(d, K, 0)
    if w.startswith(('not crossed here', 'crossed two rows')) and K: b = len(K['face']); return _crossed(d, K, (d['row'] - 3) % b + 1 if 'early' in w else d['row'])
    if w == 'worked instead of slipped': front = K is not None and K['slip'][d['row'] - 1, d['column']] == 2; return COLUMN + f"below row {d['row']}, leave the strand of each row it should be slipped in lying {'in front of' if front else 'behind'} it, hook it up through the next one"
    if w == 'the yarn passes on the other side': front = K is not None and K['slip'][d['row'] - 1, d['column']] == 2; return COLUMN + f"the slipped stitch, bring it {'behind' if front else 'in front of'} the loose strand and hook it up again"
    if w.startswith('decrease leans the wrong way'):
        say = w.split('says ')[-1]; top = 'left' if 'k2tog' in say else 'right' if 'ssk' in say or 'skp' in say else None
        return COLUMN + 'the decrease and undo that too; put its stitches back on the hook with ' + (f'the {top} one on top' if top else 'the one on top that the pattern has there') + ', pull the strand through all of them, and hook the column up'
    if 'the pattern has a ' in w: n = d.get('many', 1); return (COLUMN if n == 1 else f'let each of these {n} columns down, one at a time, to ') + f"row {d['row']} and hook it up the right way round: " + (KNIT if w.endswith('knit') else PURL)
    if w.startswith('knits and purls'): return f"let these {d.get('many', 1)} columns down, one at a time, to row {d['row']} and hook each up the other way round, seen from the front: {KNIT}, {PURL}"
    if 'a run from a dropped stitch' in w: return DROPPED
    return next((t for k, t in WAYS if w.startswith(k)), None)
