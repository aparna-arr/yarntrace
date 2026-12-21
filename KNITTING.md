# How knitting works, as the tracer needs to understand it

Status: written from general knowledge and web search summaries. NOT yet checked against diagrams,
and not yet confirmed by a knitter. No model is to be trained until both checks are done.

## One yarn, loops through loops
- Flat knitting is one continuous strand. A row is worked stitch by stitch, then the work turns, so the
  path snakes: right to left, then left to right (seen from one face). It turns at the edges.
- The yarn still attached to the ball comes out of the last stitch worked, on the right needle.
- A loop has a head (top), two legs, and feet that run into the strand joining it to the next loop
  (sinker loop, seen as a horizontal bar).
- Each new loop is pulled through the head of the loop below. Columns of loops hang on each other;
  the live loops on the needle are what stop them unravelling.
- Knit side: new legs lie in front of the old head, so you see Vs. The new feet and the new head lie
  behind. A purl is the same interlock seen from the other face (bumps).
- Two loops join at each interlock, with two crossings on each side. Over/under there is fixed by
  whether the stitch was knit or purled, so a crossing of the "wrong" sign is itself a clue to a mistake.
- Legs that touch in a photo are usually not neighbours along the yarn.

## Lace
- Yarn over (O): yarn laid over the needle, not pulled through anything. Makes a new stitch and a hole.
- Right-leaning decrease (/, k2tog), left-leaning (\, ssk): two loops become one; one loop passes over.
- Double decrease (three into one): sk2p or centred s2kp. They look different (which loop is on top).
- A double yarn over needs two different stitches worked into it on the next row (usually knit one,
  purl one), or one of the two is lost.
- In a section that keeps a constant width, yarn overs and decreases balance: one decrease per single
  yarn over; two yarn overs pair with one double decrease.
- Lace bars are longer than stockinette bars by design. A long strand on its own does not prove a
  mistake. It has to be compared with what the chart says belongs there.

## Dropped stitches and repair
- A loop off the needle unravels down its own column, leaving a ladder of loose strands (rungs), one
  per row undone, and a free loop at the bottom.
- Repair: put the free loop on a hook and pull the LOWEST rung through, then the next, in order, from
  the face that makes that row's stitch correct.
- In lace a column may include yarn overs and decreases, so plain laddering up can give a wrong result.
  Each rung has to be worked as the chart says, or the rows ripped back to the lifeline and re-knit.

## The sample project (photos from a single shawl-like lace piece)
- Openwork of chained columns joined by bars, with a white lifeline and a marker.
- The chart strip shows O and \ pairs repeated, and OO next to a double-decrease symbol, shifting by one
  stitch per row shown. The chart key and which rows are shown are unknown.
- Several photos appear to show a stitch being recovered: a free loop on a fine needle or hook below the
  level of the needles, with loose strands above it.

## Questions for the knitter
1. What do \ and the three-line symbol mean in the chart key? Are wrong-side rows purled and left off?
2. Which way up is the chart read, and which row is on the needles in the photos?
3. In the loose-strand photos, is that one dropped column, and how many rows deep?

## What the first synthetic generator got wrong or left out
- Has: knit, purl, rib, garter, seed, crude twisted and dropped loops.
- Missing: yarn overs, all decreases, holes, ladders, free loops, turns at the fabric edge, loose working
  yarn, hooks and crossed needles. It cannot represent this project at all.
