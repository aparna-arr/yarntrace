# How knitting works, as the tracer needs to understand it

Checked 2026-12-21. Tags: [S] published source (text), [D] seen in a published diagram, [P] seen in the owner's photos,
[O] confirmed by the owner or stated in the owner's pattern, [R] reasoning only. Real photos only for training.

## One yarn, loops through loops
- Flat knitting is one strand; rows alternate direction. [S1]
- Working yarn comes out of the last stitch worked, on the right needle. [P: 6700-6715]
- A loop has a head, two legs and feet; the feet run into the bars joining it to its neighbours.
- A loop has four crossing zones: two at its head (with the loop above), two at its base (with the loop below). [S1, S2]
- Knit side: new legs in front of the old head, new feet behind the old legs. Four crossings per interlock,
  two per side. [D1, D2; synth.py's formula gives the same]
- Purl is the same interlock seen from the other face: new legs behind the old head, new feet in front. [S1, D2]
- Legs that touch in a photo are usually not neighbours along the yarn. Exception: the two crossed legs of a single decrease are, joined at the bottom. [D, TECHknitting]

## Lace
- Yarn over: yarn wrapped over the needle, through nothing. New stitch and a hole. [S3]
- Single decreases: the stitch on top gives the lean.
  - k2tog: LEFT stitch on top, leans right. [S4, S5]
  - ssk / skp: RIGHT (first) stitch on top, leans left. [S6]
- Double decreases: k3tog leans right, sk2p leans left, s2kp/cdd centred with centre stitch on top. [S7]
- ssksp: ssk, return it to the left needle, pass the next stitch over it. Leans right [O]; so the LEFT stitch of the three
  should end on top [R].
- Double yarn over: next row needs two different stitches (this pattern: knit 1, purl 1 [O]). Both the same gives one long stitch
  and the count goes wrong. [S8]
- Balance: one yarn over per single decrease, two per double. [P: rows 1 and 2 of the chart strip count to 9 and 9]
- Lace bars are longer than stockinette bars by design. A long strand alone does not prove a mistake.

## Yarn path rules (any flat knitting)
- Every stitch is described by three things: how many loops it takes, how many it makes, and which taken loop lies in front.
  `stitches.py` holds that table and turns written rows into the full yarn path. No pattern is built in.
- A yarn over takes no loop: a strand over the gap. The stitch worked into it later is pulled through that strand. [D4, S3]
- A decrease is one loop pulled through all the loops it takes, one behind the other. [D4, D5]
- The loop in front is known from sources for k2tog, ssk and skp, and for cdd (the centre one, order behind it unknown).
  For the others the order is derived from the needle's path (table below).
- Stacked holes: two strands between them if there is a plain row between the lace rows, one if not. [S11]
- Checks: every loop must be held by a later one or be on the needle; stitch counts must match.
- Tested on 12 fabrics in `test_stitches.py`: stockinette, garter, seed, rib, cable, slip stitch and six laces.
- Not covered: working in the round, bobbles, two-colour strands, short rows, how loops sit in space.

- Joining rule for the knit side: neighbouring legs that lean opposite ways are joined at the ends that point away from each other. At the top of a V the yarn passes behind the next row, between two Vs behind the row below. True either way up. [D] Beside a decrease both legs of a stitch can lean the same way, so there the column decides, not the lean. Seen in photo d3866800dad795ce, where the hidden yarn shows between the legs in its own colour.

## Loop geometry (textile science)
- Centre line: x = s + LEAN sin 4πs, y = -(TALL/2) cos 2πs, z = -DEEP cos 4πs. This is Crane's published curve. The constants .205, 1.80, .115 come from
  solving for the loop of least bending at Munden's proportions (row height .76 of the stitch width, yarn per stitch about 3.7 widths). [S, computed]
- Row height over stitch width: .76 for relaxed machine knits (Munden), .56 to .77 in hand knitting. [S]
- Yarn squashes: seen it is .4 to .5 of a stitch wide, its hard core .13 to .24. [S]
- Legs lean 20 to 27 degrees off the column. Rows tilted against columns by up to 10 degrees are common, over 30 is rare. [S]
- Purl = the same loop mirrored front to back, but the mirror belongs to the crossing between two rows, not to the whole loop. [S]

## What the slip knot test does and does not prove
- Ravels from the working end = could be knitting. Holds with the needle in = no loose loop. A dropped stitch ravels but does not hold. [S, computed]
- Of 16 ways a loop can cross another, 2 are pulled through (knit, purl), 4 lie loose, 10 are impossible to knit. A single misread crossing is nearly
  always impossible, so it is noticed, but not located. [computed]
- Knit and dropped differ only at the head of the lower loop: is anything in front of it? The legs look the same.
- It checks the built string, not the photo. How well the string matches the photo is a separate number (follow.match).

## Decreases, front to back as the knitter sees them (0 = first worked)
- cdd 1,0,2 [S]; k2tog 1,0; ssk 0,1 [S]. Derived, not seen: k3tog 2,1,0; sssk 0,1,2; sk2p 0,2,1; ssksp 2,0,1; p2tog 1,0; ssp 0,1.
- Worked on the wrong side, the right side shows the reverse order.
- kfb: the second stitch hangs on the far leg inside the first, with the opposite face, which is the little bar.
- ktbl twists the loop it is worked into, not the loop it makes.
- sl1, k2, psso (also over k1, yo, k1 or k3): the slipped loop is lifted over all that was made since and off the needle. It ends up round the foot of every one of them: each comes up through its own loop and through the slipped one. The needle count drops by one. It shows as one strand lying across them, from low on the right to high on the left. Slipped as if to purl its legs stay crossed, as if to knit they lie open. Derived from the needle's path, checked against two photos (NOTES.md).
- sl1 (not passed over): no new loop. The slipped loop spans the rows until it is worked; the row's yarn passes behind it, or in front as a bar (linen stitch). As the knitter sees it: yarn in front on a wrong side row lies behind the fabric.
- What a stitch did shows on the loops of the row BELOW it. Matching a chart to a photo is off by one row otherwise.

## Dropped stitches and repair
- A dropped stitch leaves one loose strand per undone row and a free loop below them.
- Pick up the LOWEST strand first, then upwards. Pinning strands out in order keeps them sorted. [S9]
- A yarn over dropped before it is worked leaves just a loose strand and NO free loop: nothing is below it. [R; S10 agrees]
- Laddering through a decrease frees every loop it held. Loops that started at a yarn over come undone and stop there;
  the others carry on down their own columns. So the width depends on the pattern. [R, computed by stitches.py]
- A missed yarn over is fixed by lifting the bar between the stitches; it comes out a little tight. [S9, S10]
- In lace each strand must be reworked as the chart says for that row, or rip back to the lifeline.

## Mistakes: what each one leaves in the yarn path
Rows marked * are checked in stitches.py (`signs`, `diagnose`). Count is stitches compared with the plan.

| Mistake | Yarn path | Looks like | Count |
|---|---|---|---|
| Dropped stitch * [T1] | one loop has nothing through it; its neighbours close over the gap | triangular hole, loop visible at the base; can run | -1 |
| Accidental yarn over * [T1] | the strand between two stitches went over the needle and was worked | roundish hole, wider at the top, new column above | +1 |
| Dropped stitch, then yarn over above it * [T1] | free loop below, new column above | large hole, loop at the base | 0 |
| Turned mid-row * [T1] | every loop held; one side has two more rows | tall hole | 0 |
| Enlarged stitch * [T1] | every loop held; one has too much yarn, e.g. a yarn over dropped on the next row | one big stitch | 0 |
| Missed yarn over * [T2] | strand between stitches never became a loop | no hole where one is due | -1 |
| Decrease or increase in the wrong place [T3] | loops held, but stacked in the wrong column | lean or hole shifted | 0 |
| Cable crossed the wrong way * [T5] | loops held; the other arm is in front | rope turns the wrong way | 0 |
| Twisted loop, or a planned one left open [T7] | feet of the loop cross, or fail to | crossed base, or a hole | 0 |
| Run at the side edge [T6] | edge rows come out as large loops, two rows each | tangle, not a ladder | minus the columns lost |

- Hole shape alone is not enough: look for a free loop, then a new column, then compare rows on each side.
- A dropped accidental yarn over runs only as far as the yarn over. *
- Garter and seed runs: one strand per row; each loop is drawn through from the side its neighbours show. [T4]
- Seeing count, new columns or a wrong cross needs the plan or enough clean fabric around the spot.

## Mending: what comes off the needle, and how it goes back
What has to come off is worked out in fixes.py from the yarn path; every mend was carried out on the 3D string by two independent checkers (NOTES.md, 2026-12-24). Knit and purl here: as seen from the front. How it is worked up again is from the pages named.

| Mistake | Comes off | Then |
|---|---|---|
| Cable crossed the wrong way [T5] | only the half that should lie in front, to below the crossing | lay it in front, work it up with its own strands, lowest first. The half behind would do too, but is worked blind |
| Cable not crossed, or in the wrong row | both halves, to below the lower of the two rows | the yarn reaches the halves in the other order, so one half alone can't be put right |
| Knit for purl [M1] | that column, that stitch too | knit: strand behind, hook from the front; purl: strand in front, hook from behind |
| k2tog for ssk [S9] | the one column above it and the decrease | other loop on top, strand through both. Three loops, front to back: cdd middle, right, left; k3tog left, middle, right; sssk right, middle, left |
| Worked instead of slipped, or the yarn on the other side | that column | leave the strand of that row alone lying in front or behind, hook up from the next one on |
| Missed yarn over [T2, S9] | nothing | lift the strand open, not twisted, work it up as a new column through the strands above, ease yarn in |
| Extra yarn over [T1] | that column with the yarn over | spread the slack |
| Dropped stitch [T1] | nothing; with a yarn over above it, that column | hook the free loop up through the strands above it, also where the neighbours closed up (tight). Sewing it down only sets the count right |

- Ladder over several stitches at once: on two thin double-pointed needles, strands kept in order. [T5, S9, M2]
- M1 dummies.com, "How to fix an incorrect stitch" (only one row down is described there). M2 ktslowcloset.com/2017/03/09/hot-tip-if-it-aint-broke-dont-rip-it
- Wide lace: a stitch let down takes with it every decrease that stands on it; many rows down, ripping back is less work.

## The sample project (test only: nothing here is a general rule)
- Chart strip, bottom to top: mesh of O and \ pairs. The OO + double-decrease group moves TWO squares to the right per
  charted row and replaces one O\ pair each time, leaving plain squares behind it. (Earlier note said one stitch: wrong.)
- Symbols: `\` = ssk, `/` = k2tog, long "/" with stem and short leg = ssksp, its mirror = sk2p, purple square = bead. [O]
- The chart shows right-side rows only. Wrong-side rows are purled across, except knit 1, purl 1 into double yarn overs. [O]
- So most columns gain two rows per charted row, one of them plain. [O]
- The strip in the photos is rows 99 to 109; the row on the needles is the top visible one, 109. [O; matched to the pattern]
- Position in 6702: six loops on the right needle after the marker. That is the six stitches before the first ssksp of
  row 109, if the marker sits at the start of a repeat. So the trouble is probably under that ssksp. [R]
- Photo order: 6700-6703 before; 6704-6708 column let down; 6709-6710 free loop caught on a thin tool, four loose strands
  above it; 6711-6712 partly worked back up; 6713-6715 with a crochet hook. [R]
- 6709: one dropped column, four loose strands, so four rows down. [O: "I think so", treat as likely, not certain]
- 6699 is a screenshot of an earlier AI annotation. Not ground truth.

## Still only reasoning
- A dropped, unworked yarn over leaves no free loop. ssksp has its left stitch on top.

## Data rule (owner, 2026-12-21)
Real photos only. synth.py, gendata.py and synthetic training are retired; adding lace to the generator is cancelled.

## Sources
- Fuller research notes with sources for the sections on geometry, slip knot and decreases are in the owner's project library (reference/yarn-path-research). Main ones:
  Crane, cs.cmu.edu/~kmcrane/Projects/Other/YarnCurve.pdf; Singal et al., arXiv 2302.13467; Poincloux et al., arXiv 1801.08355; Kuzbary et al., arXiv 2510.08384;
  Markande & Matsumoto, arXiv 2002.01497; Shimamoto et al., arXiv 2506.22369; Hofmann et al., KnitPicking, par.nsf.gov/servlets/purl/10191362.
- S1 TopoKnit, ar5iv.labs.arxiv.org/html/2101.04560
- S2 NPTEL, archive.nptel.ac.in, "Plain or single jersey" ("four binding zones, two around needle loop, two around the base")
- S3 ysolda.com/blogs/journal/learn-to-knit-yarn-over
- S4 techknitting.blogspot.com/2007/09/right-decreases-good-twin-part-1-of.html
- S5 knitty.com/ISSUEss25/FEATss25WK.php
- S6 techknitting.blogspot.com/2007/09/left-decreases-evil-twin-part-2-of.html
- S7 knittingunlimited.com/2025/06/double-decreases.html
- S8 lovecrafts.com/blogs/articles/the-dreaded-double-yarnover
- S9 ysolda.com/blogs/journal/identifying-and-fixing-mistakes-in-lace-knitting
- S10 simply-yarn.com, "fixing missed, dropped yarn overs, dropped decreases"
- D1 TopoKnit figures 1, 7 and 8 (same address as S1): loop over loop, knit face
- D2 Wikimedia Commons, "Knitting knit and purl stitches.png": yarn laid out as one knit and one purl
- D3 Wikimedia Commons, "Knitting red courses stockinette garter.png": viewed, one course picked out in red
- Not viewed (rate-limited): Knit-schematic.png, Knitting wales slip stitch.png, Slipped stitch mistake.jpg
- D4 TopoKnit figure 17: hole made by moving loops sideways, with the simulated yarn. D5 same paper, figure 4: two loops held together
- S11 tkga.org/article/yarn-overs-in-creating-lace-by-debbie-west
- T1-T7 are TECHknitting posts, https://techknitting.blogspot.com/ plus: T1 2021/04/hole-in-my-knitting-help.html; T2 2021/03/missed-yarn-over-help.html; T3 2007/06/correcting-errors-in-rows-below-part-1.html (also -2, -3); T4 2012/01/fixing-run-in-garter-or-seed-stitch.html; T5 2022/10/fixing-miscrossed-cables-unlatching-and.html; T6 2007/10/fixing-errors-at-sides-edges-of-your.html; T7 2021/03/knitted-increases-based-on-twisted-tail.html. Copyrighted: link only.
