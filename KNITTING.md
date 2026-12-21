# How knitting works, as the tracer needs to understand it

Checked 2026-12-21. Tags: [S] matches a published source (text read; the diagram images themselves are not viewed yet),
[P] seen in the owner's photos, [R] reasoning only, [?] waiting for the owner. **No training until the owner confirms.**

## One yarn, loops through loops
- Flat knitting is one strand; rows alternate direction. [S1]
- Working yarn comes out of the last stitch worked, on the right needle. [P: 6700-6715]
- A loop has a head, two legs and feet; the feet run into the bars joining it to its neighbours.
- A loop has four crossing zones: two at its head (with the loop above), two at its base (with the loop below). [S1, S2]
- Knit side: new legs in front of the old head, new feet behind the old legs. Four crossings per interlock,
  two per side. [R; synth.py's formula gives exactly this when its crossings are computed]
- Purl is the same interlock seen from the other face. [S1]
- Legs that touch in a photo are usually not neighbours along the yarn.

## Lace
- Yarn over: yarn wrapped over the needle, through nothing. New stitch and a hole. [S3]
- Single decreases: the stitch on top gives the lean.
  - k2tog: LEFT stitch on top, leans right. [S4, S5]
  - ssk / skp: RIGHT (first) stitch on top, leans left. [S6]
- Double decreases: k3tog leans right, sk2p leans left, s2kp/cdd centred with centre stitch on top. [S7]
- Double yarn over: next row needs two different stitches (e.g. purl 1, knit 1). Both the same gives one long stitch
  and the count goes wrong. [S8]
- Balance: one yarn over per single decrease, two per double. [P: rows 1 and 2 of the chart strip count to 9 and 9]
- Lace bars are longer than stockinette bars by design. A long strand alone does not prove a mistake.

## Dropped stitches and repair
- A dropped stitch leaves one loose strand per undone row and a free loop below them.
- Pick up the LOWEST strand first, then upwards. Pinning strands out in order keeps them sorted. [S9]
- A yarn over dropped before it is worked leaves just a loose strand and NO free loop: nothing is below it. [R; S10 agrees]
- Laddering down through a decrease frees two (or three) loops, so one ladder becomes several. [R]
- A missed yarn over is fixed by lifting the bar between the stitches; it comes out a little tight. [S9, S10]
- In lace each strand must be reworked as the chart says for that row, or rip back to the lifeline.

## The sample project
- Chart strip, bottom to top: mesh of O and \ pairs. The OO + double-decrease group moves TWO squares to the right per
  charted row and replaces one O\ pair each time, leaving plain squares behind it. (Earlier note said one stitch: wrong.)
- The double-decrease symbol is a long "/" with a stem and a short right leg. That shape usually means k3tog,
  not sk2p or s2kp as guessed before. [?]
- Photo order: 6700-6703 before; 6704-6708 column let down; 6709-6710 free loop caught on a thin tool, four loose strands
  above it; 6711-6712 partly worked back up; 6713-6715 with a crochet hook. [?]
- 6699 is a screenshot of an earlier AI annotation. Not ground truth.

## Questions for the owner
1. Is the double-decrease symbol k3tog, and is \ ssk?
2. Are wrong-side rows left off the chart and purled? Is the row on the needles the top one showing under the sticky note?
3. Photo 6709: one dropped column, four strands, so four rows down?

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
