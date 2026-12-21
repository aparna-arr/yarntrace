# How knitting works, as the tracer needs to understand it

Checked 2026-12-21. Tags: [S] published source (text), [D] seen in a published diagram, [P] seen in the owner's photos,
[O] confirmed by the owner or stated in the owner's pattern, [R] reasoning only. **No training until the owner says go.**

## One yarn, loops through loops
- Flat knitting is one strand; rows alternate direction. [S1]
- Working yarn comes out of the last stitch worked, on the right needle. [P: 6700-6715]
- A loop has a head, two legs and feet; the feet run into the bars joining it to its neighbours.
- A loop has four crossing zones: two at its head (with the loop above), two at its base (with the loop below). [S1, S2]
- Knit side: new legs in front of the old head, new feet behind the old legs. Four crossings per interlock,
  two per side. [D1, D2; synth.py's formula gives the same]
- Purl is the same interlock seen from the other face: new legs behind the old head, new feet in front. [S1, D2]
- Legs that touch in a photo are usually not neighbours along the yarn.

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

## Yarn path rules for the mesh (yo, ssk; purl back)
- Eyelet: the strand over the gap runs straight from one stitch's foot to the next and is pulled through nothing. The two
  columns beside it lean away, each holding a second loop. [D4]
- A stitch worked through two loops passes through both; seen from the front, one lies behind the other. [D4, D5]
- Between two stacked holes there are two strands, because of the plain purl row. [S11]
- Path, right side, right to left: up through both loops as one ssk, down, across the gap as the yarn over, next ssk.
- Path, purl row, left to right: purl through the yarn over, purl through the ssk, on to the next yarn over.
- The purl worked into a yarn over is pulled sideways to the column on its right and sits BEHIND that column's purl,
  because ssk puts the right stitch on top. [R from S6 and the chart]
- So up a column the loops alternate: ssk, purl, ssk, purl. Bars meet the column at the base of each ssk.
- `mesh.py` holds these rules, checks that every loop is held, and works out what a dropped stitch leaves.
- Photo 6714 fits: bars meet every second V, the Vs between lean left, and a darker strand shows behind them on the left. [P]

## Dropped stitches and repair
- A dropped stitch leaves one loose strand per undone row and a free loop below them.
- Pick up the LOWEST strand first, then upwards. Pinning strands out in order keeps them sorted. [S9]
- A yarn over dropped before it is worked leaves just a loose strand and NO free loop: nothing is below it. [R; S10 agrees]
- Laddering through a decrease frees every loop it held. In plain mesh the second one is the purl worked into a yarn over,
  which comes undone and stops there, so the ladder stays one column wide. [R, computed by mesh.py]
- A missed yarn over is fixed by lifting the bar between the stitches; it comes out a little tight. [S9, S10]
- In lace each strand must be reworked as the chart says for that row, or rip back to the lifeline.

## The sample project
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
