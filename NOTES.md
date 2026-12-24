# Lab notes

Running log: what was tried, what was seen, what was decided. Newest at the bottom.

## 2026-12-21: setup and research
- No published method found that traces yarn from ordinary photos of knitting. Nearest:
  - CT2Yarn (arxiv.org/abs/2609.06950): crochet from CT; skeleton fragments + graph repair + human help.
  - Reverse knitting (arxiv.org/abs/2504.14007), Neural Inverse Knitting (deepknitting.csail.mit.edu):
    photo -> stitch labels, no yarn path.
  - HANDLOOM (CoRL 2023): cable tracing through crossings, ~30k simulated + 568 real images.
    Closest template, hence synthetic training first.
  (Read from search summaries, not the full papers.)
- Image source: Open Images. Labels available: Knitting, Crochet, Stitch, Wool, Needlework, Woolen.
- Not reachable from this environment: Wikimedia, Flickr, Hugging Face, download.pytorch.org.
  PyTorch comes from PyPI instead.
- CPU only (4 cores), so the network and image tiles must stay small.
- Photos are not committed; only their IDs, source URLs and licences will be.

## 2026-12-21: photos
- Open Images "Knitting": 222 validation/test photos plus 205 training photos (labels Knitting or Stitch). The other
  689 training photos 404 on the S3 copy; they exist only on Flickr, which is blocked here.
- Mostly finished garments shot from too far away. 26 photos have strands that can be resolved.
  Few show work on the needles, and in those the needle loops are only a few pixels wide.
- Split by photo before any model existed: 6 test, 20 train (real_split.json).

## 2026-12-21: synthetic generator
- First version had vertical stockinette legs. Loop lean `a` must exceed 0.125 to form the V. Now 0.13-0.27.

## 2026-12-21: ground truth on real photos (made before any model ran)
- In stockinette the legs that touch are NOT joined. Yarn runs behind to the far leg. So "looks connected" is the wrong cue,
  and joins need their own prediction (the network outputs a jump vector at each point where yarn dives).
- t131 (yellow stripes): V direction is certain, because specks of yellow show above and below. 14 legs, 12 joins.
- v143 (turquoise bands): legs marked, V direction not determinable. Joins only scored on staying in the correct row.
- v0, v126, t117, t98: too ambiguous to annotate honestly. Looked at by eye only.
- Weak point: 2 photos is a small real test set, annotated by one annotator (Claude), not by a knitter.

## 2026-12-21: owner's lace photos; training stopped
- 20 photos of one lace project received (not committed). Much clearer than the web photos.
- Owner: do not run a big model until yarn and knitting are understood; look at diagrams. Stopped at step 500.
- Wrote KNITTING.md (unverified) and HANDOFF.md. Diagram downloads were rate-limited; none viewed yet.

## 2026-12-21: knitting notes checked (project thread)
- KNITTING.md checked against 10 published sources, text only. Image hosts are blocked here, so no diagram viewed yet.
- Corrected: chart group shifts two squares per row, not one; double-decrease symbol looks like k3tog.
- Added: which stitch lies on top per decrease, dropped yarn over vs dropped stitch, ladders splitting at decreases.
- Owner's rule: real photos only. Synthetic pipeline retired; PLAN.md steps 2 and 5 and HANDOFF.md steps 3-5 are superseded.
- Nothing trained. Owner's photos not committed (public repo, and three show a published chart).
- Dropped v59 (7299f6784cfac0cd) from real_split.json: viewed it, a computer-made knit texture. 19 train photos left.

## 2026-12-21: diagrams viewed, owner answered
- Viewed 2 diagram sources and 1 photo diagram. Knit and purl crossing order in KNITTING.md is right.
- Owner: double decrease is ssksp (my k3tog guess was wrong), `\\` is ssk, wrong-side rows purled, top visible row is on the needles.
- Read the owner's pattern (not committed, copyrighted). Needles are at row 109.
- Still no training. Next: a real-photo plan, starting from hand-marked yarn paths the owner corrects.

## 2026-12-21: mesh path worked out from diagrams, first trace
- Owner: learn the yarn path from diagrams online, not from the owner. Traces are checked against diagrams, not sent for correction.
- TopoKnit figures 4 and 17 give the eyelet and two-loops-together paths. No diagram found yet of a yo/ssk mesh itself; that is composed from them.
- mesh.py: path and holding rules, self-check passes. trace_6714.json: 12 loops, 10 bars on a 2-column patch.
- Every traced point lies on yarn by colour; two hole areas used as a control read 0% and 2% yarn.
- Weak: hidden joins are inferred. The purl worked into the yarn over is the least certain strand.

## 2026-12-21: general rules instead of one mesh
- Owner: do not over-fit to the shawl. mesh.py removed; stitches.py describes single stitches and builds any flat pattern.
- 12 fabrics pass. Also tested: a lost loop is reported, a wrong count is refused, and drops through plain columns, yarn overs and decreases.
- photo_sets.json: one learn and one test photo per fabric, no overlap with real_split.json. The shawl is test only.
- The 6714 trace is kept as a worked example in examples/; it shaped no rule in stitches.py. The table came from diagrams and stitch descriptions.
- These tests check yarn connections only. Reading strands from photos is still untested.

## 2026-12-21: mistakes, from online troubleshooting
- Owner: use online troubleshooting examples (TECHknitting), don't ask the owner for answers.
- KNITTING.md has a mistakes table. stitches.py knits mistakes and names them from count, free loops, new columns and uneven rows.
- Tested: five hole types in stockinette, garter and reverse stockinette, plus a missed yarn over in lace and a wrong cable cross. All told apart, no false alarm on correct fabric.
- Limit: the rules and the tests come from the same posts, and they compare known stitches. They do not read photos.
- examples/mistakes.json: 10 strands on three of the post's photos. All points are on yarn by colour, hole points are not. Being on yarn does not prove which strand it is.
- Least certain: the yarn over and the stitch above it in picture 5. Not traced: picture 6 (enlarged stitch), its big strand could not be followed with confidence.
- Not modelled: misplaced decreases, twisted loop faults, edge runs.

## 2026-12-21: strand finder without training
- strands.py: photo -> visible strands. A strand is a bright ridge one yarn wide, cut where a dark dip shows the yarn diving. No network, no training.
- legs.py scores against hand-marked legs and against luck (the same strands mirrored and turned). "Own strand" = one strand covers 60% of the leg and is under 1.6x its length.
- Developed on 28 legs marked on two TECHknitting photos (examples/legs.json). Cutting at dips raised own strand from 13 to 23 of 28 while tuning. Final settings with automatic width: 21 of 28, luck 4.
- Held-out photos, 53 legs, automatic width: own strand 36 (t131 4/14, v143 32/39), luck 9.6. Width given: 28, luck 6.3. eval_strands.py repeats this.
- Caveat: the strand settings never saw the held-out photos, but the width method was changed twice after it failed on them. Fresh photos are needed for a clean width test.
- Width: the strongest ridge is often a rib or colour stripe, so the finest clear peak is used, and the lower quartile of nine patches on a whole photo. On 16 photos with width measured by eye, one patch each: 15 within 0.6-1.6x. The miss is two-colour, 3122f. Automatic widths on t131 and v143 are 8 and 4 px, marked 12 and 8.
- Tried and dropped: cutting at bends (worse), removing yarn colour before measuring width (worse).
- Weak: colour borders (t131). Extra strands that are not yarn are not counted yet. Garter, rib, cable, lace were only looked at, not scored.
- Next: join strands across hidden parts, using stitches.py for which joins are possible. Without joins no mistake can be named.

## 2026-12-21: joins across hidden yarn, and the stitch grid
- joins.py: the joining rule. With the legs marked by hand it gets 43 of 47 joins right, 2 wrong. 33 of the 47 were marked by the same rule, so the real check is the 14 where the hidden yarn is seen: 10 right, 2 wrong, 2 missed.
- legfind.py: legs as whole short pieces, using light and colour. grid.py: finds the stitch repeat by comparing the photo with shifted copies, then favours legs with a partner half a stitch away.
- Stitch width and row direction came out right on all 8 photos tried (h2, h4, t131, v143, 3122f, 031c9, d3866, 8c599), with no input. The two held-out ones were run twice; the change between was made on the other six.
- Legs and joins, all automatic (eval_joins.py): 3122f 14/14 legs, 12/12 joins. 031c9 24/30, 12/21 with 2 wrong, but luck gives 20 legs and 5 joins there. Held out: d3866 4/13, 1/8. 8c599 6/7, 2/6 with 2 wrong. Together held out 10/20 legs, 3/14 joins, 2 wrong.
- 031c9 began as a test photo and was moved to dev after a first run failed on it.
- Not good enough to name a mistake: one wrong join looks like a mistake. Many extra legs are drawn that are not yarn, still uncounted.
- Why it stalls: light, ply and shadow make leg-like shapes, and yarn thickness against stitch width varies (0.22 to 0.45). Hand-set filters don't tell these apart.
- Photos: Open Images, https://s3.amazonaws.com/open-images-dataset/test/8c59972f6bd4e792.jpg (CC BY 2.0, medea_material); others are in real_split.json.
- strands.photo_width is superseded by grid.py on whole fabric; strands.py is still the one for close-ups with few stitches.
- Next: a small learned leg detector on real photos needs the owner's go. Until then: mark legs on more photos.

## 2026-12-22: small learned leg finder (owner approved training on real photos)
- legnet.py: ResNet-18 (ImageNet start) with maps for leg centre, direction and length. Input scaled by grid.py's stitch width, read at three sizes (1, 1.3, 1.7). train_legs.py trains on the CPU in about 12 minutes.
- Training marks: examples/legs_train.json, 476 legs on 14 Open Images photos (CC BY 2.0), plus 8 crops that are not knitting. No synthetic images, no blog pictures, no owner's photos. Round 1: 251 legs marked by eye on 7 photos. Round 2: round 1 proposed legs on about 310 other photos, legs on 7 were kept by eye.
- Unmarked yarn near a marked leg counts as background, further away it is ignored, since marking is partial.
- Validation (never trained on): legs.json, two TECHknitting close-ups. Round 1 at one size 15/28, three sizes 24/28, round 2 27/28 (stitch width taken as 3.3 yarn widths).
- Four photos kept out of training, 73 legs, 26 marked joins, all automatic (eval_legs.py):
  - hand-written rules (grid.py): 38 legs, luck 19.7; joins 3 right, 2 wrong; 596 legs drawn.
  - round 1, one size: 50 legs, luck 6.3; joins 6 right, 1 wrong; 159 drawn.
  - round 2, three sizes: 63 legs, luck 10.0; joins 12 right, 0 wrong; 310 drawn.
- Caveats: the held-out photos were scored three times in all (once on a 100-step trial). Round 1 found nothing on d3866, and the three sizes came after seeing that, though they were chosen on the validation photos. Joins are only checked between marked legs. Wrong joins elsewhere, on v143 (joins unmarked) and among extra legs are not counted.
- Owner's shawl, looked at only: it finds many legs in the lace, misses some, and takes bars and the lifeline for legs. Joins there are mostly wrong or missing.
- grid.py took the column for the row on one shawl crop, since lace repeats as strongly both ways. legnet.across turns the step when the mean leg axis disagrees (a V leans equally both ways). Test scores unchanged. A second crop, with a diagonal step, is still wrong.
- Weights are not in git: library, knitting-helpers/yarn-tracer-model/legnet.pth. Run: python3 legnet.py legnet.pth in.jpg out.jpg.
- Next: mark open fabric (lace, dropped stitches, bars between columns) in training photos as its own class, and mark joins on more photos. Joins are now the weak part.

## 2026-12-22: lace, bars, and the stitch size
- New photos: 336 more from Open Images found by title, and lace close-ups from Wikimedia Commons (its servers allow about one download a minute). Pages, authors and licences are in the marks files. 7299f6784cfac0cd (computer-made) turned up again and was left out again.
- Marks: legs_train.json now 645 legs, 74 bars and 46 places that are not yarn, on 32 photos. A bar is yarn along the row: ladder rung, strand under a yarn over, purl bump. legs_check.json: 6 photos, 84 legs, 22 bars. legs_fresh.json: 3 photos, 48 legs, 7 bars.
- Round 3 (bars as a sixth map) on legs_check, first and only blind run: 49/84 legs, 0/22 bars. The round 2 network got 50/84. So round 2's 63/73 on the first four photos did not carry over.
- Cause: grid.py's stitch size was 3 to 4 times too big on lace and on one plain photo. Holes repeat more strongly than stitches. The network finds nothing at the wrong size.
- Fix: legnet.stitch scans sizes and takes the peak in how many sure marks the network makes per stitch. Within about 35% of the marked size on 15 of 17 training and validation crops, grid.py on 10. If there is no peak, grid.py's size is used.
- Bars were found but called legs. column() takes the column from all marks (V legs lean equally to both sides, bars lie across), and sort_kinds relabels by direction when the marks agree. This works on ribbing, garter and ladders, not on lace.
- After both fixes, round 4 network: legs_check 69/84 legs, 5/22 bars (no longer blind, the fixes were chosen on it). First four photos 65/73 legs, 13/26 joins right, 1 wrong.
- Blind run on legs_fresh, once: 40/48 legs, 0/7 bars. Round 2 network with the same code 36/48. Hand-written rules 40/48. Both plain photos are good (25/28 and 15/15). The lace photo fails: 0/5 legs, 0/7 bars.
- So on clear plain knitting the network is no better than the rules at finding legs, but draws fewer (577 against 661 marks). It is better on small or blurry stitches.
- Owner's shawl, looked at only: the Vs in the columns are now mostly found and many are joined right. Bars are found but called legs, and joins from bars to legs are wrong. The lifeline is still taken for legs.
- Lace marks are few: 2 Commons photos and 1 Open Images photo. That is the likely limit.
- No joins were marked this round.
- Next: many more bars and lace legs from different yarns; let the network's own bar map decide in lace; keep bars out of the leg joining rule there; mark a new blind set.

## 2026-12-22: the yarn as one string, fitted from how knitting is built
- Owner's direction: follow the path as one unbroken string, start from how knitting works in 3D, "essentially one very complex slip knot". Detection only supports the fit.
- fabric3d.py: the known build of plain fabric as one 3D string, and ravel()/held(), the slip knot test. test_fabric3d.py: plain, rib, garter, lace and kfb ravel; every flipped crossing in plain fabric is caught.
- follow.py: fits that string to a photo. legnet's legs pin it down; order, front/behind and hidden yarn come from the build. Plain knit side only.
- Research (four parallel searches: how knitters read fabric, loop geometry, topology, earlier work) found no published system that follows yarn in a hand-knit photo. It corrected the loop
  constants, wrong-side decreases, stack orders and kfb. It also found why blurry photos failed: the right row direction was never tried, and the score could not tell a fabric from a coarser one inside it.
- Now: steps proposed from the photo's own repeat (grid.shifts) and from legs, with halves and doubles; one pool of legs for all sizes; a likelihood that charges for legs left over and for legs missing;
  row height expected near .72 of the width; "sure" = nats per leg, below .3 the answer is "can't tell".
- eval_follow.py: 66 steps along marked rows on 7 crops of 6 photos kept out of training. These were looked at many times while building this, and .3 was picked with them in view, so they are not a blind test.
  - first version: 42 right, 0 wrong, 24 not followed. Now all readings: 51 right, 1 wrong, 14 not followed. Only where it says it is sure (4 of 7 crops): 45 right, 0 wrong, 6 not followed.
- On training photos: plain knitting sure .3 to 1.3; lace .06 and a slanted fuzzy one .14 come out as "can't tell".

## 2026-12-22: lace as one string
- build3d.py: any piece written in stitches.py as one 3D string. Ribbing, garter, seed and the yarn over meshes come out with every crossing as the rules say (test_lace.py). Double decreases still have one wrong crossing each.
- relax.py: pulls that string tight on a frame (fixed yarn length, thickness, stiffness). Decrease columns close up and yarn overs open, which nobody drew in. Strands can't pass through each other; passes() counts slips: none between different loops inside the piece,
  one to three at the outermost edge or within a single loop.
- lace.py: finds the holes (patches without yarn texture), puts them on a grid, lays the string over it, and lets the legs seen decide which way the decreases lean.
- Owner's shawl, looked at only, 10 crops: the holes land on the grid and the string runs along the columns and the strands between them. It is sure on 4 crops and says ssk on all 4; the owner's chart says ssk. On 6 it says "can't tell".
  The rule for sure (12 holes, lead of 3, fit above -12) was set after seeing these crops, and one crop moved from 4 to 1 with a small change of leg size, so this is a weak result. There is no marked true path for lace yet.
- Limits: only patterns with one hole to a repeat; the ground behind must be plain (holes over patterned cloth are missed, seen on the training lace photos); the photo must be upright; double yarn overs and the ssksp motif are not in it.
- Tried and dropped: choosing among 12 stitch patterns by legs alone. The scores were too close (24 against 20) to tell them apart. So ribbing, garter and purl can be built but are not yet read from photos.
- Next: mark the true path on a few lace photos; places where a hole or column is not where the pattern says (dropped stitches); purl and ribbing from bumps.
- test_stitches.py called a 1x1 rib "seed" (the wrong side row must swap knit and purl); corrected.

## The lace build was knotted, and why (2026-12-22)
- `fabric3d.one_strand` tests the string with the Alexander polynomial: no search for moves, so decreases don't stop it. False = certainly knotted. Catches trefoil, figure 8 and about 9 in 10 single flipped crossings in lace (all in plain, rib, garter).
- It found real faults in `build3d`: the end tail came before the last loop; a decrease's foot came to the front before it was inside all its loops (`RISE`); two loops held together swapped sides lower down (`HEAD, START`). A loop's sequence of crossings can look right while one of them is swapped, so `held` alone is not enough.
- False alarms came from strands drawn exactly behind each other. `crossings` now looks from a hair off straight (`TILT`).
- All builds in test_lace.py and all pulled meshes are now one unknotted strand. Photo results did not move.

## Naming what went wrong at a hole (faults.py, 2026-12-22)
- The count below (`walk`) has been replaced, see "Counting columns past a hole".
- Knowledge used: TECHknitting's "Hole in my knitting" tells mistakes apart by counting stitches above and below and rows left and right of the hole. A closed walk through sound knitting returns to its starting stitch, so the count doesn't depend on stretch or on the exact path.
- `walk`: numbers a patch below (or above) the hole on its own, grows the numbering round one side only (nothing is concluded across a cut from the hole to the edge), compares at the cut. Four walks a spot, five spots a hole. One stitch short above = dropped, one long = accidental yarn over, rows differ = short row, no difference = enlarged stitch or dropped plus yarn over (told apart by hole size only, weak).
- First tries failed because the whole-photo fit had already forced the fault away; the starting patch must be numbered from scratch. Legs beside a hole need their lean judged against their neighbours.
- `ground`: dark patch of another colour, not one of many like it nearby (that is dark yarn). `ladders`: three or more strands lying across, a row apart. A purl column looks the same and the message says so.
- Results on the post's pictures (seen while tuning, NOT blind). Close-ups: 4 of 5 named, all right; dropped plus yarn over: no answer. The same five faults in the small overview (27 px stitches): 3 named, all right. Mirrored, shrunk, tilted, shifted close-ups: 25 tries, 13 right, 12 no answer, 0 wrong.
- Short row: the count comes out 1 row, the post says 2. Side is right; the number is not reported.
- Runs: all three in one photo and all three in another marked, each in pieces; one purl-like column also marked. In the photo with runs one sound spot was called a mistake (dark purple yarn).
- Sound knitting: 17 crops of 15 training photos plus 3 blog photos. No mistake named on the 14 that are followed surely enough to judge; 6 declined.
- Shawl: 4 crops at the loose strands, all "can't tell". follow.py reads plain knitting only, so the count needs a lace version first.
- Correction: the Wikimedia file Szemlefutas (CC BY-SA 4.0) is a diagram of a run, not a photo. It shows the strands lying straight across, as KNITTING.md says. No use as a blind test.

## First blind test of faults.py, and faster tracing (2026-12-22)
- Photos: 10 crops with a stated dropped stitch or run, 6 of sound knitting, from posts not used before. Links only, nothing copied: closeknitportland 2010/07 (drop-it), knitterspride 2019/04 (fixing-3-common-mistakes), dianne-jones 2012/10 (how-to-pick-up), handmadebystefanie (fix live mistakes, dropped), TECHknitting posts 42 and 43. Crops picked before running.
- Untuned (25a6ba6): 2 of 10 found, both runs in one striped fabric. 7 nothing or can't tell, 1 false (a ball of yarn and purl edge called runs). Sound: 0 of 6 false, 1 can't tell.
- Causes: strands of a run counted only above strength .3; no check that knitting stands on both sides; `ground` wants ground darker than the yarn; a dropped loop that closes up leaves no hole to look at.
- `ladders` rewritten: evidence adds up over the stack (strength times length, less legs seen in the same place) and both neighbouring columns must be knitted.
- Same photos after the rewrite, NOT blind any more: runs in 3 of 7 run photos; 1 false (foam mat with a printed grid under the knitting). In the earlier photos all 6 run columns still found, no sound photo marked.
- Tried and dropped: counting round every spot where the build doesn't match, to catch loops with no hole. 0 found, 2 false.
- Speed: matching done piece by piece, neighbours looked up by tree. 243 s -> 70 s on a 444x410 crop. eval_follow unchanged: 45 right, 0 wrong, 6 not followed.

## Lace on light ground, and holes in brick order (2026-12-22)
- Photos: seven mesh swatches with the pattern written out, jolieaelder 2015/08 (symmetrical-yarn-over-net-pattern). Link only. First run with the old code: 0 of 4 read, holes were found in the yarn instead of the light ground.
- `by_colour`: two colours fitted to the photo, the rarer is the ground. Nearly every hole in 6 swatches found. The better grid of `holes` and `by_colour` is used.
- `net`: grows surest step first, each step judged by the holes placed round about. Swatch 1: 68 of 68 holes on one grid (was 35).
- `tiled`: a big piece pulled at once crumpled. Now one repeat from the middle of a small pulled piece is laid side by side.
- New patterns: yo/k2tog and yo/ssk with holes in brick order (every second hole row moved over).
- Pulling the brick mesh tight put its holes .3 and .7 over, not half. The swatch shows .34 and .70. Nobody put that in. It tells which hole row is which; without it the string sat a third of a stitch off and the wrong lean won.
- Swatch 1 (stated yo, k2tog): read as k2tog, sure, lead 5.6. One photo, seen while building. The 5 swatches with patterns not in KNOWN and the machine knit: all "can't tell", as they should.
- Shawl, looked at only: 4 of 10 crops sure, all ssk (chart says ssk). Best leads 12.3 and 8.9, were at most about 4. Mirrored and shrunk copies of these: 9 sure answers, 9 right (mirrored photo turns ssk into k2tog). Tilted 7 degrees: "not sure" or "can't tell" every time.
- The chart rows must be numbered from the first repeat; over many rows the columns lean and rounding slipped a stitch.

## Departures from the lace grid (lace.faults, 2026-12-22)
- Works on the grid of holes alone, so the pattern need not be known. Missing hole = missed or closed yarn over; a hole in between = accidental yarn over or dropped stitch. Six (eight for an extra) of the eight places round about must be as they should be, the grid there must be regular, and the spot must have the yarn's colour.
- Six sound swatches (no fault stated): 0 marks. The same swatches with one hole covered by yarn copied from beside it (an edited photo, a check only, not training): 22 of 29 found, 1 false mark.
- Extra holes: tested on a drawing only. No real lace photo with a stated missed yarn over was found on hosts open to us.
- Shawl: no marks on 4 crops, "can't tell" on 6. The dropped column is not found: beside it the grid is too crooked. A count round the spot like faults.walk, on the lace grid, is the next step.
- Tried and dropped: letting `net` itself allow rows that take turns. It helped a drawing and gave one wrong sure answer on the shawl.
- No true yarn paths marked on openly licensed lace yet: the ones at hand are patterns the tracer can't build, so marks would test nothing. First add the double yarn over and double decrease meshes; the swatches above have both.

## Double yarn overs, double decreases, and how far lace is stretched (2026-12-22)
- Added to KNOWN from the written patterns of swatches 2 to 4 (jolieaelder 2015/08): centred double decrease with double yarn over; k2tog, ssk pair with double yarn over; the same pair as ssk, k2tog. Second yarn over of a pair is worked k then p on the way back.
- A repeat must start where the decreases don't straddle it. First version of the pair worked k2tog into the k2tog and ssk column below; in the real pattern each decrease takes one decrease and one yarn over. Fixing that alone moved the score of the right pattern from -65 to +16.
- relax.py: big pieces crumpled because the stretch was put on the frame only and took too long to reach the middle. Now the whole piece is stretched step by step.
- relax.py: early in the pull strands slipped through each other in the pair patterns (3 to 4 places in the middle). Now every slip is found and taken back: 0 left, both pair pieces come out as one unknotted strand. The cdd piece is miscrossed at its slanting edges only; its middle is right and only the middle is used.
- Stretch was too strong (1.3 x 1.4, 2.6 of yarn per yarn over). 1.0 x 1.2 with 1.4 or 1.8 fits every swatch and most shawl crops better. Chosen on these photos. Both lengths are tried, the better one counts.
- The same holes can be a mesh of small or big stitches. legnet.stitch tells the size; patterns more than a third off are left out.
- No other lean to compare with: never sure. (A sideways shawl crop had been wrongly sure.)
- Pulled repeats are kept in examples/lace_tiles.json: `python3 lace.py tiles` after a change to KNOWN, build3d.py or relax.py.
- Results, swatches seen while building: 1 k2tog lead 17, 2 cdd lead 91, 3 k2tog, ssk lead 8: sure and right. 4 (ssk, k2tog): can't tell, the wrong order leads by 2.8, just under the limit of 3. 5 and 6 (3 into 2 decrease, not in KNOWN): not claimed. Shawl 4 of 10 sure, all ssk. Mirrored, shrunk, tilted, cut copies: 20 sure, 20 right. The order inside a pair is the weak spot.
- Real strands: 38 marked by eye before looking at the string (examples/lace_paths.json, eval_lace.py). The string, placed by the holes alone, runs along 32 (15 of 18, 17 of 20); laid elsewhere at random 17. Misses: the purl bumps above the holes sit about a quarter stitch higher in the photo, and single legs beside the holes.
- Not blind. Next: lace photos with stated patterns from another source, untouched code.

## Shawl's dropped column
- Counting round it can't work: the drop runs up to the needle, so there is no knitting above to count. Free stitches on the needle would have to be counted instead.
- Tried and dropped: "a patch much bigger than the holes round about". Marks the gap in 5 of 9 views, but also background beside the needle, swatch 1, and wrong places in 6 of 16 plain knitting photos.

## Open: the shawl's string is wrong between the columns (2026-12-22)
- Seen on the overlay after c006e74: the lean of the decreases and the columns are right, but a slanting leg is drawn across the open holes. It is a leg of the purl worked into the yarn over. In the photo no strand leaves the middle of the bar: that loop sits against the next column and the bar looks like one or two strands side by side.
- "Sure" on the shawl therefore means the lean only, not the whole path.
- Tried with ssk/k2tog meshes on 7 crops, scored by the legs seen: stretch 1 to 1.6 wide, 1 to 1.5 tall; yarn over 1.4 to 2.4; purl into it 2.4 to 6.0. None beat what is in place (ssk, yo 2.7 for 1.0 x 1.2, 1.4), and the slant stays. A longer purl moves it only part of the way.
- Next: ends of a crop pulled as real blocking does it, with yarn free to slip from loop to loop (equal tension) in place of a fixed length per loop; then strands marked on openly licensed yarn over mesh with purl rows, since the swatches here have none of this kind.
- Tried next, none helped (legs and yarn/ground silhouette, same 7 crops): yarn slipping between loops to even out tension; pulling the lace upright in 3D instead of only skewing the result; moving the string bodily (best shift .1 to .2 stitch, silhouette .70 -> .70 to .74). So the holes are matched to the right places; the shape between them is what differs.
- Reading of the enlarged photo: each bar is the yarn over and a leg of the purl into it lying together, rising a little to the right. In the model the yarn over lies level and the leg rises on its own. Yarn that clings to yarn is not in the model. Not pursued further.

## First blind test on lace, and staggered rows (2026-12-22)
- 14 photos from posts not used before, link only, crops picked before running: knitca 2013/04 (5 lace stitches), suanknits 2008/02 (big net), makedoandmendnovice 2018/03 (lace mesh), 2019/08 (trellis), 2022/04 (Turkish rib), stitchbibliotheka front page (ladders, bird's eye, cat's eye). Only one, the knitca mesh (yo, k2tog moved over), is a pattern in KNOWN.
- Untuned (1736ca0): 0 wrong sure answers in 14; the known one "can't tell". lace.faults marked 2 sound photos (8 and 11 marks).
- Causes: gaps between strands were put on the grid as holes; rows that take turns (a third over and back) don't lie on one steady grid, so half of them were left out.
- `big`: where holes come in two clear sizes, the big ones alone are tried too. `taking_turns`, `rows_of`: finds the second set of rows and counts it along steady steps. `trace` fits on every grid found and lets the legs decide.
- Which of a pair (k2tog, ssk or ssk, k2tog) comes first is no longer claimed: small changes to a photo turn it round. "Sure" now needs a lead of 5, was 3: at 3 a tilted shawl crop was surely wrong.
- Same photos after the fix, NOT blind any more: knitca mesh k2tog, sure, lead 9.4; the other 13 not claimed; 0 false marks.
- Swatches 1 to 4 all sure and right (3 and 4 as "a pair"). Altered copies: 21 sure, 21 right. Shawl: 1 of 10 crops sure (ssk), 4.4 and 4.2 on two more, also ssk.
- Covered holes: 24 of 29 found (was 22), 1 false mark.
- Strands: 15 of 18, 16 of 20, and 20 of 20 on the knitca mesh (6 by luck there; those were marked after the string had been seen, so weaker proof).
- Weak spot: k3, yo, cdd, yo (knitca) fits ssk, yo well (19.5), only the lead of .6 keeps it from being claimed. More patterns in KNOWN would settle such cases.

## Three more lace patterns (2026-12-22)
- Added: k3, yo, cdd, yo with rows taking turns (two holes to a repeat, `holes_each`); ssk, yo twice, k2tog ladder; yo, k2tog with yo, p2tog on the way back. Written from the stated patterns, nothing tuned to the photos.
- knitca photos, first try: cdd with 3 between reads right, sure, lead 74 (before: ssk, yo at 19.5, not sure). Ladder reads right, sure, lead 99. On the enlarged overlays the columns, the decreases and the twisted bars of the ladder lie on the yarn.
- Turkish rib and the second ladder photo (stitchbibliotheka): can't tell. Few of their holes are found.
- The other photos (swatches, blind set, shawl) give the same answers as before. 45 tests pass.
- Patterns with four and more stitches count as different when their width or rows differ, not only their decreases.
- Next: purl and rib from photos.

## Purl, ribbing and garter from photos (2026-12-22)
- `texture.py`: a stitch grid is laid over the marks the network finds; each stitch is read as knit (two legs) or purl (two arcs across the row, half a stitch apart). What each shows, and where, comes from build3d. Nothing is trained. Then the repeat is found, the piece is built as one string and laid on the photo.
- The network was never taught purl well, but it marks purl bumps as pieces lying across the row. Its own leg/bar label is not used.
- Knit and purl differ only where a loop comes through the one below. So a lone knit row between purl rows shows short legs half a row away from where plain knitting has them. Leaving that out made stretched garter come out as k2, p1 rows.
- Purl columns between knit ones can sink in and show nothing. They are found when they repeat (TECHknitting's scarf, every fourth column: k3, p1, right), otherwise the answer says they would not show.
- Knit columns look the same upside down, half a stitch over. Purls beside them give it away, so both ways up are tried. The scarf photo is upside down: 435 against 336 nats.
- Blind, once (examples/texture_blind.json, 25 photos, truth by eye): 9 claims, 5 right, 2 wrong, 2 not settled by eye; 16 can't tell. Wrong: a see-through mesh called purl, a rib with sunk purls called plain. A 26th picture was the computer-made v59, left out.
- Changed after that, so no longer blind: a hole grid scoring .5 (was .6) with 12 holes goes to lace.py, a limit that the mesh only just meets; the wording on sunk purls; purl side or garter is only decided when rows are clearly low (under .64) or high (over .95); narrow rows down to .45 allowed. Now 9 of 25 claimed, none known to be wrong, 1 not settled.
- 23 lace photos and crops: no claims.
- The stretched garter photo (cb60c9b49f6cb49d) was among the finder's training photos (23 marks); the ribbing photos were not.
- Weak: small stitches (under about 20 px), turned photos (over about 30 degrees), basketweave from the library (20 px stitches) and tight garter: can't tell. A reversed single stitch shows up in the built test but sound stitches in photos do too (at the limit used, 9 nats, 3 or so in 3000), so `odd` is a hint, not a finding. Slow: about 10 to 60 s per crop.
- Wikimedia Commons has labelled purl, rib and garter photos but refused downloads (429, thumbnails on a host not allowed here).

## Ribbing again, and mistakes in it (2026-12-22, later)
- Second blind set, 30 photos (examples/texture_blind2.json): 6 claims, 3 right, 2 wrong (knit turned 40 degrees called purl; turned ribbing called plain), 1 unsettled. No ribbing recognised at all.
- Cause: the grid had all columns equally wide. In ribbing the purl columns lie partly BEHIND the knit ones. Making them narrower instead (squeezed) was tried first: k2, p2 swatches still came out as k2, p1. Cutting them off fits far better (k2, p2 swatch: 312 nats against 252; close-up 213 against 169). About 1.2 to 1.3 stitches of each purl group are out of sight when the ribbing is relaxed, half on each side.
- `ribs` finds the best row of columns from left to right (knit columns whole, purl side cut anywhere); `ruler` maps column numbers to places and back; the string goes in behind the knit column and comes out again.
- What is out of sight can't be counted: the answer is then "p2 to 3". Don't guess.
- Swatches whose stitch the source states (Modern Daily Knitting, 14 crops), blind for the squeezed version: 12 claims, 5 right, 1 partly (k1, p1), 6 wrong. After the change, not blind: 8 claims, 7 fit what is stated (3 of those are "knit only, sunk purls would not show" or "purl side or garter"), 1 wrong (broken rib called k1, p2). Seed, moss, k1 p2 and k6 p2: can't tell.
- `share`: nats per mark. Wrong claims had under .25, right ones over .4; a claim now needs .4. Between readings the clearest patch decides (lead over 5): over the whole photo small stitches always find something to explain.
- All photos so far, not blind: 93 crops, 26 claims. Known wrong or doubtful: broken rib; turned ribbing (0039fc4c35f3205e) still called plain.
- Wrong stitch (`odd`): a purl in a k2, p2 knit rib gets 8.1 nats, in the right place; no other inner stitch in 11 sharp photos (1700 stitches) got over 4.1. Limit 6, only on photos with share over .9. None reported in the 92 other crops. One real example only. Before, stitches in knit ribs were never reported at all (a flag for sunk columns was set on them).
- Not done: ribbing one stitch out of step from some row on (Cockleshell cuff, 780 px): can't tell, the grid slides over instead. Runs in ribbing: no photo found yet.
- faults.py, blind on three new mistake photos in plain knitting: 0 found. Only dark ground counted as a hole; these lie on white. Now light too: both holes (dropped stitch knitted past, accidental yarn over) are placed, but the count round them isn't safe, so no cause. The held-up run: can't tell. 11 sound photos: 9 quiet; printed digits on one give 5 false holes, one names strands that may be a purl column.
- Time per crop: 30 to 90 s.

## Counting columns past a hole (2026-12-22, evening)
- Why `walk` was weak: it numbered single legs and compared them at one cut beside the hole, where legs are pulled out of place. A few badly placed legs decided. On the two holes on a white table: 32% and 51% agreement, both wrong or unsafe. On an unseen run it named two "short rows".
- Knowledge used now: a column of knitting goes on from the bottom to the top. So count whole columns between one on the left and one on the right of the hole, well below it and well above it, and never number anything at the hole.
- `strip`: reads left leg, right leg, left leg ... across at one height, best order by dynamic programming, after taking out the local tilt of the columns (`tilt`). `count`: follows each column up half a row at a time on both sides of the hole; every pair of columns and every pair of heights votes.
- TECHknitting's five causes (seen before, but this count was run on them unchanged): dropped -1, yarn over +1, both 0, short row 0, enlarged 0, all right, all votes agreeing. Mirrored, halved, tilted, shifted: 25 tries, 21 right, 4 not countable, 0 wrong (`walk`: 13 right, 12 no answer). The holes it was designed on, two on a white table: -1 (100%), +1 (67%).
- Sound knitting: 7 photos, 48 random places plus dark spots: no count other than 0.
- Still wrong: a printed digit on one sound photo is reported as a hole (four possible causes); the orange marker photo gets the same list twice beside its run.
- Given up: counting rows left and right. A short row is now one of four causes listed for "as many above as below". An enlarged stitch under .3 stitches in radius is no longer reported: printed digits and dark yarn look the same.
- Unseen, run once (examples/texture_blind3.json): a run of a dropped stitch found (9 strands, right place); a twisted and a split stitch with light shining through all over: no hole named, right. No unseen photo of a dropped stitch knitted past or a yarn over in plain knitting could be downloaded, so naming those two is NOT blind tested.
- Ribbing, unseen, run once with 843fc22 (same file): 10 crops, 3 claims, 3 right; 7 of 8 ribbings can't tell.
- One cause of "can't tell": the network marks the strands of thick yarn as stitches, so the size comes out half. Tried and taken back: reading again at twice the size when the first reading isn't sure. On the 55 blind photos it added 4 claims, 2 of them wrong (plain knitting as k2, p1 ribbing and as purl side): at twice the size small stitches run together. The size has to be settled from the photo first.
- Tried and taken back: letting ribbing with a grid of dark gaps past the lace check. A ladder lace (ssk, yo twice, k2tog) then came out as k2, p1 ribbing.
- Next: ribbing out of step from some row on; turned photos (over 30 degrees); a run whose strands hang in arcs (Atherley's marker photo) isn't seen as a run.
- `name` crashed on a 2 by 2 repeat only partly in the photo: fixed.

## Stitch size in thick yarn (2026-12-22, night)
- The size was taken where the network's marks are densest. In thick or loosely spun yarn the strands inside the yarn look like legs when the photo is shown too large, which adds marks at small sizes: k1, p1 with stitches of 22 px came out at 11, k3, p2 with 63 at 44.
- Shown too small, nothing looks like a leg. So the size at which the marks are down to half doesn't depend on the yarn. On photos read surely it is 1.3 to 1.55 times the densest size (22 of 26). `legnet.judge`: that size / 1.45 is used where it is more than 1.2 times the densest.
- Result on the 25 of about 90 photos where it is off by 1.1 or more: no wrong claims; the unseen k1, p1 in thick yarn (`pq`) now reads k1, p1 to 2, lead 275 nats, but .31 nats per mark is under the .4 needed, so still "can't tell"; one plain knitting photo more is read; k3, p2 comes out as k3, p1, not sure. Not blind: these photos showed the fault.
- Limit 1.2 instead of 1.1: at 1.1 one right answer was lost. Picked on the same photos.
- Lace and shawl, 23 crops, 8 with another size: sure answers unchanged. Two known patterns now come first (cdd, 3 between; ladder), not sure.
- follow.py tries both sizes: a picture with close-ups set into an overview holds two, and the larger alone lost the overview. Marked rows: 45 steps right, 0 wrong where sure, as before. 15 photos with a changed size: no mistake named.

## Twist of the yarn (2026-12-22, late)
- Why ribbing in thick yarn read weakly: close up, the network marks the strands (plies) of the yarn, not the yarn. Knitting yarn is as a rule plied so that its strands slant like a backslash along an upright yarn. Every mark is then turned the same way against the yarn's path: left legs look too flat, right legs almost upright, purl bumps slant up to the right. The grid expected both legs to lean equally, so it fitted neither.
- `TWIST`: when the first reading isn't sure, the marks are turned back by 20 degrees and read again; kept if sure and better. Trial with 0, 15, 30 and -20 degrees on 6 swatches: nats of the clearest patch k3, p2 57 to 78, k1, p1 52 to 117, k3, p2 29 to 47; k2, p2 without visible strands best at 0. Turning the other way fits worse on all six, as the ply says it should.
- `name`: purls may also be hidden when all columns fit as equally wide, so there too a range is given (k3, p2 now reads "k3, p1 to 2").
- Earlier photos, not blind: about 90 read both ways. 4 new answers: k3, p2 (right), k1, p1 as "knit only, sunk purls would not show" (fits), a turned plain knitting photo that the reading before called purl side, unsure (right), and a close-up with three knit columns (right by eye). None wrong, none lost, since sure first readings are kept.
- Crash fixed: a start whose stitches come out so small that no marks are left round it.
- Unseen, 4 crops of 2 swatches in plied yarn, run once: 2 claims, both right (knit; k3, p2 as "k3, p1 to 2"); k2, p2 and purl side can't tell. k3, p2 in `f3x2` reads right but stays unsure.
- Slower when unsure: up to twice the time.
- Not handled: yarn plied the other way; mirrored photos.

## Purl side in thick yarn, and which size to read at (2026-12-22, night)
- Purl bumps of plied yarn were read at too small a size: right at 75 to 95 px a stitch, not at 50 to 60. The network marks strands at the small end of its range and stitches at the large end.
- `legnet.span`: the texture is read first at the largest size at which the marks are still dense (80% of the most), then at the likely size. Without twist first, then with. The first sure reading counts; .55 nats per mark are asked at the large size, .4 at the likely one.
- On 57 earlier photos where the size changes: nats per mark mostly up (k2, p1 swatch 1.84 to 2.14, plain 1.24 to 2.07). Newly right: k1, p2 swatch, purl side in green plied yarn, two plain ones.
- A repeat must be seen one and a half times. Three columns of a close-up had been called k2, p1.
- Unseen, stitch stated by the source, run once: 7 crops, 4 answers, all right (purl side twice as "purl side or garter", garter twice). The other 3 (knit twice, purl side) were passed to lace: dark gaps between stitches lay on a grid. Now plain fabric that fits all over (over .9 nats per mark, all knit or all purl) isn't taken for lace: these 3 read right (not blind). Ribbing isn't let through, a ladder lace fits it too well (1.4). Lace crops never got past .42 with a sure all-knit reading.
- 116 photos and crops with the final search, not blind. It turned up two wrong answers, both "knit stitches only": a lace mesh turned 35 degrees and k2, p2 in plied yarn. Since then: columns may lean 30 degrees at most; at the large size .55 nats per mark are asked, and a weaker sure reading there blocks another answer from the smaller size. Both are "can't tell" now, and so are two that were right (a garter close-up from the unseen set, a plain one leaning 34 degrees).
- Left standing, doubtful: open-work with knit columns (training photo) as "knit stitches only"; broken rib as k1, p2.
- Slower: up to four readings a photo when unsure, 1 to 3 minutes.
- Still can't tell: k2, p2 in plied yarn with columns that bend; purl side in a strip of under 4 rows.
- Next: ribbing out of step from some row on; photos turned over 30 degrees; fabric with two textures in one photo.

## Ribbing out of step from some row on: step.py (2026-12-22, late)
- What happens: a row is begun with the wrong stitch, or on the wrong side, and from there on every knit column goes on as a purl column. The columns themselves can't move: each loop comes through the one below. So knit columns standing over the gaps of those below mean swapped knit and purl, and also show that there are purl columns in the gaps, even where none is in sight.
- Why it wasn't found: one grid over the whole patch. It slid over, or saw plain knitting. Bands of 3 stitch sizes that lie wholly on one side fit k1, p1 with 40 to 50 nats, bands across the row 8 to 25.
- `find`: ribbing fitted to bands in up to 6 strips across the photo; two bands above each other with the same repeat, offset .3 to .5 of a repeat, bands between them worse. The strips (at least 2, and half of them) have to agree about height and offset; together 50 nats. `height`: the row where the marks go over from one ribbing to the other. `read`: grid below, the grid above started from it, each knit column on its purl column; one string right through. Columns whose halves miss each other by .6 stitch sideways are marked as not inside.
- Known cuff (Cockleshell): right row, k1, p1, 67 nats (tight crop), 93 (loose crop).
- Unseen, once: 1 step, missed; 6 without a step, none reported. Cause of the miss: the likely stitch size was too large (52 px; at 24 to 42 px the step gets 69 to 150 nats). Now every size from legnet.sizes is tried, and .85 of it: found, 122 nats. Not blind any more.
- Same run, not about steps: the sound cuff is called "k6, p2 to 3" (wrong, share .57; it is k1, p1), and ribbing joined to plain knitting is called "knit stitches only". Both open.
- False alarms on earlier photos (none has a step): 117 with the first version: 0, next best 44 nats (garter, no longer tried). The 63 of them on which the finished program looks for a step, with all sizes: 0, not even below the limit.
- Built fabric: 8 of 8 steps found, within one row (the cast-on edge counts as a row). No step claimed in ribbing, plain, garter, seed.
- Marks of 10 real ribbing photos with the upper half moved over by half a repeat: 4 found (k1, p1; k2, p2 twice; one more ribbing only just, 51 nats), 0 false before the move. Missed: photos with under 6 stitches in height or 5 across, and k3, p3 (a strip holds under two repeats).
- Limits: only half a repeat (k2, p2 one stitch over isn't looked for); a step that starts in the middle of a row; the string over the far right of the cuff.
- Not a mistake but looks alike: stitches picked up and knitted the other way sit half a STITCH over, a quarter of a k1, p1 repeat, under the limit.

## k1, p1 cuff called "k6, p2 to 3" (2026-12-23)
- Cause: two textures in one photo, not the stitch size as guessed before. The Cockleshell cuff is a wedge of k1, p1 with purl fabric round it. On the wedge's slanted edges a column is knit below and purl above. Added up along the column neither fits, and "neither" is how a sunk purl column looks.
- `mixed`: a sunk column shows nothing much all the way up. If most of the columns called sunk show knit stitches over a stretch (over 4 nats, longest run), it is no ribbing. Of 56 sure answers on earlier photos only this wrong one goes.
- Rows or columns each for themselves (no repeat) are never sure now: they fit two textures just as well ("k12, p6" on this cuff; "k1, p3" on a garter swatch before).
- `patch_of_other`: in plain fabric, the block of stitches that speaks most for the other face. Over 8 nats: the answer says so and where. It is 12 and 15 on the two photos of the cuff, 42 and 21 on two earlier ones (a crumpled fold; a turned-up edge), at most 5 on 38 others of plain fabric.
- The cuff now: "knit stitches only; purl columns sunk between them would not show; another texture about ...". True, but not yet k1, p1 with purl round it. The string is still laid as if all of it were knit columns.

## Two textures in one photo: two.py (2026-12-23)
- Knowledge used: one sheet of one yarn. Rows run on from one part into the other, so both parts must show the same row height. A knit column 1.3 to 2.1 times as wide as a stitch of the plain part then has a purl column hidden behind it (k1, p1). Where the seam runs across the columns, counting them says the same. That settles "purl columns sunk between them would not show" when plain fabric is in the picture.
- `windows`: up to 70 small windows (5 stitch sizes wide), each read for itself as all knit or all purl. `choose`: the largest groups of neighbouring windows alike in face, width and row height; the two groups must agree on row height (15%) and lie apart, not strewn (75% of neighbours in the same part).
- `read`: each part gets its own grid. Then one net of stitches over the photo, two columns to a knit column: the steps between stitches come from the part they lie in, knit columns are tied to their places, and stitches of the other part settle on the nearest place a stitch is seen, slowly. Laid through as one string.
- Cockleshell cuff (seen while building): 29 px a purl stitch, 45 px a knit column, rows 7% apart. Both photos: k1, p1, wedge of the right shape, one knit column more on each side every two rows; the string follows both parts.
- Unseen, run once: TECHknitting's half and half fabric (figure 14, k1, p1 beside plain knit): right, seam in the right place, string follows.
- False answers: 52 earlier photos and crops, 0. Before the limits on row height and strewn windows there were 2: a dark blurred cuff, and k1, p1 ribbing seen as knit here and purl there (that one wouldn't have been asked).
- Slower: about a minute more of computing for photos that aren't clear.
- Not covered: ribbing with purl columns in sight beside plain fabric (four photos of ribbing joined to plain knitting still read "knit stitches only"); k2, p2 beside plain; seed or garter as the second part; stitches under 12 px.
- Next: photos turned over 30 degrees.

## Ribbing with plain knitting above or below it: seam.py (2026-12-23)
- Knowledge used: every loop is pulled through one below it, so columns run straight on through the seam and none is lost. A repeat of the ribbing is then a whole number of plain columns wide (drawn in a little, never wider), its knit columns stand on plain ones, and the plain side says how many purl columns are hidden.
- `bands`: bands three rows high, each read as plain and as ribbing. Known photos: the plain side fits plain by 50 to 160 nats more, the k1, p1 side fits ribbing by 5 to 30 more. `split`: the height where one gives way to the other, if 70% of the bands agree on the repeat and it passes the counting above. `find`: at least half of the strips of the photo must agree.
- `read`: the plain part's columns give each repeat of the ribbing its place at the seam; the repeats may lean each its own way from there. One string through both parts.
- texture.py asks it only when a sure reading fits one end of the photo much worse than the other (`uneven`: under .6 of the nats per stitch). Such an answer may pass the lace check (the gaps between drawn-in columns look like holes), as its columns are counted on plain knitting.
- Seen while building (Modern Daily Knitting, 4 photos): k1, p1 below plain, and k1, p1 above plain twice: right, string follows; a few stretches at the seam of the first are not followed. k3, p2 below plain: still "knit stitches only".
- Unseen, run once, 5 crops (examples/texture_blind3.json): 0 seams found, 0 wrong seams. Two say "knit stitches only; purl columns sunk between them would not show" (only 2 to 3 rows of each part in view), two can't tell (wide ribbing; stitches of about 10 px), one stopped after 13 minutes without an answer (dark, small stitches: step.py tries too many strips there; open).
- False answers: `find` on 93 earlier photos and crops (27 of them lace or not read at all), both twists, without the `uneven` limit: 0.
- Built pieces: k1, p1 below and above plain read right. k2, p2 isn't found: a stretched plain grid fits it as well. No seam claimed in plain, ribbing, purl, or plain below purl.
- Limits: needs about 4 rows of each part; k1, p1 only in practice. A strip 11 stitches wide instead of 7 doesn't find k3, p2 either: the columns bend too much for one grid.

## Wider ribbing below plain knitting: the plain columns are counted (seam.py `counted`, 2026-12-23)
- Knowledge used: the columns of the plain part go on into the ribbing, one for one, with the same yarn. So stitch width, rows, slant of the strands and place of every column are given; only the repeat, and which column it starts on, are left to find. The knit columns of a repeat spread and hide the purl ones, but stay centred on their own plain columns.
- `onward`: from the clearer end (must read as plain, 60 nats) one row at a time. At each row line `fits` asks which goes on for the next 3 rows: plain, purl, garter, or one of 10 ribbings (k1, p1 to k6, p2) at every start. First line where a ribbing leads by 5 nats = seam, if the 3 rows before it are plain by 20 nats over all else. Which ribbing: 3 and 6 rows together, 10 nats ahead of the next one, else no answer.
- Repeats are alike (same sight, narrowing, row line); each unlike one costs. They may each lean their own way.
- `follow`: the string goes down each rib by itself, two rows at a time. One grid can't follow ribs that spread apart: the string had jumped a column at the seam.
- A slip found on the way: the knit columns were spread to one side instead of about their middle. The best fit then jumped .75 stitch sideways at the seam in both k3, p2 photos. Put right, the jump is under .15 and the lead over plain doubled.
- Known photos: 3 with k1, p1 and 2 with k3, p2 (lyons-march-rib-7 was called "wide ribbing" before; it is k3, p2) right, string on the right columns.
- Unseen, run once (examples/texture_blind3.json, "seam 2"): k3, p2 below plain right, string follows. k1, p1 below plain in thick yarn missed: "knit stitches only; purl columns sunk between them would not show"; stitch size read as 107 px, it is about 67, because the k1 ribs are wide. At the right size it is found. Two without plain knitting: no seam claimed.
- False answers: 106 earlier photos and crops, 0. Trying the less clear end of the photo as well took one garter and one k2, p2 swatch for a seam: taken back.
- Built pieces: k1, p1, k2, p2 and k3, p2 below plain read right, columns in the right places. k2, p2 above plain: no answer (3 nats, 5 asked). No real photo of k2, p2 joined to plain found yet.
- Limits: string can run a row past the cast-on edge; repeats up to 6 stitches and k6, p2.

## The photo that took 13 minutes (2026-12-23)
- 960 x 600 px with about 1000 stitches of 29 px. Causes: `follow.pool` compared 4400 marks pair by pair in Python (now arrays: 59 to 11 seconds); `begin` tried 11340 grids one at a time (`scores` does 36 together); all on one core (`several` spreads searches over the cores; YARN_CORES=1 turns it off); marks made again for each question (kept now). The first two give the same numbers as before to 1e-12.
- step.find stops when too few strips are left to agree.
- Now 6 minutes on 4 cores, answer: can't tell. Most of what is left: step.py and two.py, 1.5 minutes each.
- The finished program first called lyons-march-rib-7 "k1, p1, out of step": step.py made ribbing fit the plain part too. So the plain columns are asked first now, before a step.
- Seen on the way, not new: a wide crop of the Cockleshell cuff is called "k1, p2, out of step"; it is k1, p1 (the tight crop is read right).

## Stitch size when k1, p1 ribs are wide (seam.py `narrower`, 2026-12-23)
- The miss: in drawn-in k1, p1 the knit columns alone pass for plain knitting with stitches 1.6 times too wide. The ribs filled most of the photo, so they set the size: 107 to 115 px. Read end by end, at every size tried, the top gives 67 px and the bottom 110.
- Rule: one yarn, so if the other end reads as plain with stitches 1.35 to 2.2 times narrower, those are the stitches. The search starts from them. "Knit stitches only" is now always asked, also when the reading fits all over.
- At most 1.5 purl stitches can hide in one gap (as in texture.py). That was missing in `drawn`: k3, p3 with all its purls hidden copied k1, p1. Lead over the next repeat on the k1, p1 photos: 0 to 40 nats before, 29 to 55 now.
- The rows before the seam need 12 nats now (20 before), and both sides together a quarter of what they explain (`SPLIT`): .28 or more in photos with a seam, .15 in the k1, p1 swatch that was taken for one without this.
- The missed photo (lyons-march-1x1rib-1) reads k1, p1 at 6 of 6 combinations of size and marks; string on the ribs. Not blind any more. The other known photos: same answers.
- False answers: 118 earlier photos run (12 too small to be asked), 0 with SPLIT.
- TECHknitting transition swatches (4 small crops, 2 to 3 rows of each part): no seam found, 3 "knit stitches only", 1 can't tell. Under 6 stitch widths in height it isn't asked.
- No new photo of ribbing joined to plain knitting left on the hosts in reach, so no blind test of this.
- Next: photos turned over 30 degrees.

## Photos turned any way: turned.py (2026-12-23)
- The fault: a sure wrong answer. The legs of plain knitting lie about 22 degrees either side of the column, so on its side it looks like purl. Swatches turned 90 degrees: plain called purl side, purl side and garter called knit, ribbing can't tell.
- `ways`: every direction in steps of 15 degrees is tried on the three clearest patches, as plain fabric and as ribbing, and the nats are compared. No direction is assumed. When others come within 1.5 times the best, up to three are read over the whole photo; the best has to lead by .15 nats a mark, or it isn't sure.
- `upright`: the whole photo is turned; its corners are filled with the mirror image and marks there are dropped. Cutting the corners off instead left so few stitches that k2, p2 was called purl side once and k1, p1, k1, p2 once.
- The string is laid back over the photo as it was. `about`: degrees it had to be turned.
- Results, 14 swatch pictures turned by me (45 to 90 degrees; NOT blind): 13 named right. The other, k1, p1 above plain knitting turned 60 degrees, is called "knit stitches only; purl columns sunk between them would not show": the ribbed part is missed (turned 90 degrees it is found). Before: 2 right, 4 wrong and sure, 8 can't tell.
- 11 more, run once: 2 right, 2 wrong, 7 can't tell. After keeping the corners (not blind any more): 4 right, 0 wrong, 7 can't tell. A twelfth wasn't run: picture not found.
- Really turned photos (small, 13 to 26 px a stitch): direction right on 8 of 11; the other 3 have too small stitches. Names: mostly still can't tell, but the closest answer is now the right one (knit) where it was purl.
- Earlier photos: of 118, 32 are asked more than one way or turned. None lost a right answer (final version run on the 12 that changed or were doubtful, the version before it on the others).
- False answers this brought up, with causes:
  - Plain striped knitting called k4, p1: the gap between two knit columns (.12 stitch) taken for purl. `drawn_in`: at least .3 of a stitch of purl must be in sight, and the repeat must fit the columns that were found.
  - Slanting mesh (Turkish stitch) called plain: its columns lean 45 degrees, so it looks like plain knitting that was turned. Its holes tell: turned plain knitting is let through only if they fit a grid by less than .4 (mesh .5, plain .34 at most).
  - two.py called a plain hat and a dark plain and ribbed photo two textures. If nothing but the width of knit columns says so, each part needs 8 windows, and at most a tenth may be in between.
- Slower: up to three readings for photos that aren't clear.
- Open: 288 (ribbing above plain knitting, 16 px a stitch, dark) isn't recognised as such. A slanting mesh with small holes might still pass for plain.
- Next: k2, p2, seed or garter beside plain knitting.

## 2026-12-23 (later): stretched lace as yarn pulled tight (taut.py), the dropped column (dropped.py), garter and seed next to plain (areas.py)

### Stretched lace
- Cause of the string crossing open holes on the shawl: every loop had a fixed length. In stretched lace the yarn slides through its neighbours until it is evenly tight.
- `taut.repeat` / `taut.pull`: one repeat, going on for ever in all directions, crossings from build3d.py, spacing and slant from the holes in the photo, thickness given. Strands shorten until even; no strand passes another (test_taut.py). A bar across a yarn over mesh comes out as two strands side by side: the yarn over, and the strand of the purl row.
- Where as many strands pull up as down, the pull alone does not say which loop ends up long. The loops worked together in a decrease were stretched on the needle, the new one was not: decreases pull 1.4 times as hard. 2.5 looks wrong.
- `taut.yarn`: yarn and ground told apart near the grid's holes only (ground is known in a hole). `settle`: bends the string onto the yarn, crossings kept. `astray`: share of the string over ground, share of the yarn with no string.
- lace.trace: the pattern is named BEFORE the string is moved. Moved first, a wrong pattern fits nearly as well (seen on one swatch: lead 17 fell to -1). The loop model (own length, or pulled tight at 3.4 or 4.2 yarn widths a stitch) is chosen by `astray`: lace with plain rows between is not pulled tight, there the old loops win.
- `lace.trace(net, im, pattern)`: pattern given, only the path is looked for. `lace.together(net, ims)`: nats of several photos of one piece added up.
- Shawl, 10 crops: over open holes 2 to 8% (17% before moving on the first crop), yarn uncovered 4 to 7% on the first 6, 6 to 19% on the other 4 (blurred, or another part of the pattern). Name by single crop: 2 sure and right, the rest too close to call. All 10 together: ssk, yo ahead of the other three by 30 nats, as the pattern says.
- Swatches with marked strands: 46 of 58 (before 48; the pulled string sits 2 strands worse on one unstretched swatch). 7 other swatches: no name changed. NOT blind.
- Pulled tight alone names one known swatch wrong (yo, ssk moved over for yo, k2tog moved over, 17 nats), so it only backs up the first name, never replaces it.

### Dropped column
- Every row undone leaves one loose strand from column to column. `dropped.ladder` counts the strands on many straight ways from fabric out to open ground. 10 views of the shawl's column: seven answer (the others have no loose strand long enough), 4 in four of them, 5 in two, 3 in one. `dropped.together` takes the vote: 4.
- It doesn't find dropped columns: of 380 other photos and drawings 28 give a number (yarn tails, needles). Use it when a column is known to be undone.
- Parity check: in this mesh an undone right side row leaves two loops (the ssk lets both go), an undone wrong side row leaves the ssk below. One free loop is seen, so an even number is undone when a right side row is on the needle: `dropped.undone(['ssk, yo', 'p2'], 4, 109)`: rows 109, 108, 107, 106; free loop: ssk of row 105.
- Repair: corrected on 2026-12-24 after two runs on the 3D string, see the end of this file.

### Garter and seed next to plain
- areas.py: small windows are weighed against the measured look of knit, purl, garter and seed (textures.npz: mark positions and slants from real swatches, no pictures), joined to areas on one net, then read stitch by stitch and laid as one string. Used when it beats a seam by .15 nats a mark.
- `alone`: the same for a whole photo. Purl is never sure: turned on its side it fits small knit columns.
- 12 photos with two or more textures, or one that is not plain (link only, not blind): 7 named right, 3 can't tell, 2 wrong before and still (k2, p2 below plain in tiny pictures called knit only). A first run on 7 unseen crops had 0 right, 2 wrong, 5 can't tell; causes fixed since.
- Earlier photos: no right answer lost. 288 is no longer called plain for sure.
- Open: k2, p2 below plain in tiny pictures; dropped stitches without a hole.

## 2026-12-23 (evening): a dropped column in lace found by itself (dropped.find), "knit stitches only" needs two legs a stitch

- What sets it apart: in a sound mesh two holes are parted by a column or by a bar one hole wide. Where a column is gone, a single strand runs from the column on one side to the column on the other, over two holes and the place of the column, beside an opening as big as several holes. A yarn tail parts nothing; loops on the needle lie at the outside.
- Every point of the yarn goes to the nearest opening; where two openings meet runs the middle of the strand between them. Asked for: single thickness, ends at least 2.4 hole widths apart, one opening beside it 3 to 12 holes big. Hole size and thickness come from the photo.
- Judged only with 12 or more holes, 65% of them about one size, yarn whose colour stands out from the ground. Undyed yarn: can't tell.
- `dropped.look(photos)` finds, then counts the rows at that place, then takes the vote. `python3 dropped.py photo.jpg ...`
- Shawl, 16 photos: 15 judged, found in 7, all at the right place, 4 rows by vote (4, 4, 4, 2, three no count). Missed: strands lying on each other (05, 06, 07, 14), photo from far away (01, 02, 04). The limits were chosen on these photos.
- Without a drop: 1,719 other pictures, 73 judged (doubles among them): one false (dark ribbed scarf, twice in the pile), one of our own drawings, and one real ladder in a TECHknitting drawing. Most knitting photos are not lace and get no answer.
- Not tested on an unseen dropped column in lace: no such photo found on hosts that can be opened. Pages that have some (ysolda.com, lavisch.com) keep them on blocked hosts.
- k2, p2 below plain in tiny pictures was surely called "knit stitches only". Cause: the network found 1.1 and 1.5 pieces of yarn for each stitch there; a knit stitch shows two legs. `texture.legs`: under 1.7 a stitch the answer isn't sure. Right ones have 1.8 to 7 (20 photos: 10 read again, 10 from saved readings).

## 2026-12-23 (night): the 5 of 12 photos with garter, seed or k2, p2 beside plain that say "can't tell"; nothing changed in the code

- Two (light blue and dark blue garter beside plain): the size guessed is small for the plain part. At 1.17 to 1.35 times that size both are read right.
- Tried and taken back: reading at 3 or 4 sizes and keeping the one with the most nats a mark. It gains those two, but calls the garter edge of a third photo, right before, purl; and at larger sizes a plain photo gets a seed area it doesn't have. The same marks weighed at several sizes: gains none, and one gets a seed area that is garter. What the bumps are called changes with the size, so more sizes mean more wrong names.
- Two (k2, p2 below plain, 420 x 200 px): too few pieces of yarn are found at any size from 45 to 68 px.
- One: about 3 by 5 stitches, too few to tell a pattern.
- Left at "can't tell". What would help: larger photos of k2, p2 below plain, and garter marks for the leg finder that don't change with the size.

## 2026-12-23 (night): dropped loops that leave no hole (faults.ends)

- Knitting: a column can't stop by itself. Where a loop was dropped and closed up, or two stitches were worked together, there is one column fewer above than below. So `count` (whole columns followed past a place on both sides) is asked round every stitch, not only at holes; at places that say one fewer, every half stitch. At least 5 places next to each other, 90% of the pairs agreeing, 400 pairs in all. An earlier try at this failed because it followed single stitches.
- The count can't tell a dropped loop from a decrease, so the answer names both. Not asked where a run was found: its loose strands upset the count.
- Known drops without a hole: 2 photos, link only. The one mid fabric is found (1,266 pairs). The one just under the needle is missed (96 pairs): too few rows above it.
- Without one: about 60 photos and crops, 0 false. The highest wrong one had 198 pairs (slanted knitting), so the missed drop can't be let in. The limit was chosen on these photos.
- Unseen, run once: 6 single decreases in plain knitting (moderndailyknitting.com, "fully fashioned part 2": k2tog, skp, ssk, k2tog-tbl; "skill builder: decreases": skp and ssk in one photo). 4 found, 956 to 1,462 pairs. Missed: an ssk in a photo 5 stitches wide (55 pairs) and one at the photo's edge. k3tog: nothing said (two columns end; only one is asked for). In 3 photos the decrease is on the needle: nothing said, right, as there is nothing above to count. A triangle with decreases along its edges: nothing said. Used up.
- The mark sits up to 1.2 stitches beside the decrease, to the left each time. Counted on the mirrored photo it stays on the same side, so the counting itself does not lean; cause open. The circle is drawn 1.5 stitches wide for that.
- No unseen photo of a dropped loop that closed up was found on hosts in reach, so for the mistake itself there is no blind result.
- Not covered: one column more above (an increase without a hole). It came out false in 3 photos (blurred knitting, lace, coloured stripes).

## 2026-12-23 (night): second blind test on lace

- 16 crops of 13 photos, 6 blogs, posts not used before (examples/lace_blind2.json: sources, crops, stated pattern, first answers; link only). Pattern and right answer written down before running, run once with untouched code. Used up.
- 3 crops (one fabric: yo, k2tog, purl back) show a pattern in KNOWN: 0 named. Two came down to a k2tog against ssk tie (lead .4 and 2.7), one had no grid. The yarn is a ribbon of two threads with a bar between, seen on dark knitting: the network finds no single strand to follow.
- 13 crops show patterns not in KNOWN, so "can't tell" is right: 12 did, 1 was surely wrong (bud lace, called yo, k2tog every row).
- Cause: the holes of bud lace lie on a grid 6 stitches wide. The two-stitch mesh was stretched over it, with loops many stitches long, and a third of the yarn had no string on it (.34; right answers .03 to .21). The fabric is one strand, so the string has to cover all the yarn there is. `pull` now asks for less than .25 uncovered. Bud lace: can't tell. 7 known photos: same answers as before, 6 right and sure, swatch 2 can't tell as before. Not blind any more.
- What the search showed: nearly all lace that people knit has plain stitches between the holes (vandyke, zigzag, horseshoe, leaves). A list of small meshes doesn't reach it. No grid is found in 7 of the 13.
- Next: follow lace from its written pattern or chart: build the string from the rows as given, find where its yarn overs come out, and lay it by matching those holes to the holes in the photo. Vandyke, zigzag, candelabra (yearofswatches 2011/05) and horseshoe have their rows stated and clear photos.

## 2026-12-23 (night): lace followed from its written rows (chart.py)

- You know what you knit, so the pattern is given and the photo only says where. `python3 chart.py weights in.jpg out.jpg "row 1 / row 2 / ..."`. Any pattern with yarn overs, also with plain knitting between them.
- `tile`: one repeat built as one string and pulled into shape (about a minute, once). It gives the place of every hole. `match`: three neighbouring holes in the photo are taken for three of the pattern; the map that puts most holes in place wins, then each hole is expected where the ones round about say. `nestle`: moves the string onto the legs seen, at most about half a stitch, only bending it.
- Four swatches (yearofswatches 2011/05: vandyke, zigzag, candelabra; texturedknits 2013/02: horseshoe; rows and photos there, not here), seen while building: 47 of 51, 28 of 51, 36 of 103, 62 of 67 found patches laid. What is left over is mostly small dark gaps between stitches. In enlarged overlays of vandyke, zigzag and candelabra the V's, decreases and yarn overs lie on the yarn; horseshoe is too small to say.
- `which`: the legs have no say in the laying, so they can judge it. Among these four patterns they pick the right one on 4 of 4 photos (25 to 98 nats ahead; candelabra had no rival left). By holes alone vandyke beats horseshoe on the horseshoe photo.
- A slip of mine in the zigzag's rows (one half shifted by four stitches) showed at once: .41 of the holes explained, .76 with the right rows.
- `sure`: at least .4 of the holes explained and .2 ahead of laying it on other stitches of the pattern. The 4 right ones pass, but so do vandyke on the zigzag and on the horseshoe photo: "sure" says the place is clear, not that the pattern is right.
- Unseen, run once, 8 patterns to choose from: eyelet chevron (texturedknits 2013/08), mini horseshoe (makedoandmendnovice 2024/05), periwinkle (undeniableglitter 2014/04, photo turned upright, both ways tried): right pattern first 3 of 3, but for periwinkle no other pattern came close enough to be weighed. Place "not sure" 3 of 3. Used up. Fishtail: photo on a blocked host.
- Owner's shawl, looked at only, chart not in this repo: rows 97 to 105 build as one string. On 4 of 5 crops the holes fit equally well in several places (.0 to .07 ahead), on the fifth too few are found. The part in view is a plain mesh, gathered on the needles, without the double yarn overs that would tell where it is. The owner's word: use pictures online, don't ask for new photos.
- Not yet: patterns where a decrease crosses the edge of the repeat in some row and can't be moved off it (cascading leaves), rows that change the number of stitches, stitches made several from one (kyok, m5).

## 2026-12-23 (night): mistakes in lace, checked against the written rows (chart.mistakes)

- The string says which stitch of which row each spot is. Three checks: a yarn over opens a hole, plain stitches don't, a decrease leans the way of the loop on top (ssk left, k2tog right). Answers give row and stitch of the repeat, counted as worked.
- Share of ground in a disc of .6 stitch: pattern holes .08 and up, plain stitches mostly 0, at most .2. "Yarn over missing" below .03; "hole where the pattern has none" above .25, .75 stitch from any pattern hole, and not the smaller part of a hole parted by its own strand. A yarn over too many and a dropped stitch look the same to it: both are named.
- Lean: from the legs seen just under the decrease, at three heights, the one that suits the pattern best counts. Marked only beyond -.3.
- "Can't tell": place not sure, under 8 holes, or under 80% of the pattern's holes open (horseshoe: 22 of 80 closed).
- Sound lace (vandyke, zigzag, candelabra; 111 holes laid, 80 decreases judged): 0 marks. Not blind: the limits were set on these three.
- False mark on the way: zigzag, last decrease at the left edge. Outside the outermost holes nothing holds the string, it lay almost a stitch off. Decreases more than half a stitch outside them are no longer judged. A missing yarn over or extra hole was already judged only inside.
- Real photos, one row of the pattern changed so that it disagrees with the knitting at a known place (string built and laid anew each time):

| changed | named |
|---|---|
| vandyke row 5, one yarn over out | extra hole, row 5: 6 of 6 |
| vandyke row 1, two yarn overs in | missing, right row and stitch: 6 |
| vandyke row 7, decreases swapped | wrong lean, row 7: 4 of 8 |
| zigzag row 3, plain | extra hole, row 3: 3 of 4 |
| zigzag row 5, other half's stitches | missing, right row and stitch: 2 of 2 |
| candelabra row 7, one yarn over out | can't tell (place not sure, lead .16) |

  No mark at a wrong place in any of them.
- All 80 decreases asked the wrong way round: 50 marked. So a wrong lean is missed about 4 times in 10; no mark doesn't prove the decrease right.
- This is a stand-in: the knitting is sound and the pattern is wrong. No photo of a real lace mistake with its pattern stated was found on hosts in reach (drawings, a video, blocked pictures), so there is no result on real mistakes.
- The command line prints the mistakes and circles them.

## 2026-12-23 (night): patterns whose stitch count changes

- Several stitches from one loop (kyok, m5, m7, m9: k, yo, k, ... into it). Knitting: each knit stitch comes through the loop, each yarn over between goes round the needle only, so it lies behind the loop's head ('wrap'). All of them come out of the loop together. stitches.py, fabric3d.cross_table, build3d.
- Nupps: the same, then all taken together in the next row (p5tog, p7tog; k4tog to k11tog and ssk4 to ssk11 also new).
- `build3d.string(even=True)`: every row evenly spaced, a row with more stitches no wider than the others; every loop steps sideways to the stitch it is held by at one height, so neighbours can't cross. The springs of `layout()` pushed neighbours over each other where counts change much. chart.tile always builds this way.
- An old fault it showed: horseshoe (yo, k3, cdd, k3, yo) came out of the old build knotted by `one_strand`; now one string. The other 20 patterns tried were sound in both builds.
- Second fault: three loops held together where one of them is a purl seen from the front (double yo, then ssksp) knotted. They now turn to one face before they come together. Owner's shawl, rows 97 to 105 with real kyok: one string (chart not in this repo).
- `chart.tile`: rows of the repeat may leave different numbers of stitches; the last must leave what the first starts with.
- `lace.middle`: two yarn overs, one above the other, no longer share one hole.
- `lace.grounds`: by_colour fitted two colours. On a light ground with dark shadows between the stitches it took the shadows for the holes. Now also three colours, and the way that fits the pattern best is kept. Candelabra .63 to .86 of its holes explained, horseshoe .42 to .52.
- `chart.yielding`, `period`: where the build is not quite this yarn's shape, each hole may lie off its place, by the same step in every repeat. Starts also from the photo's own repeat (where the picture looks like itself again). Only tried where the holes explain under .4.
- `chart.lays`: several places in the pattern often fit the holes; the legs, which had no say, choose. `sure` now also if one place leads by 100 nats. Limit set on 9 photos: chevron 126 and bulb vine 103 (both right by eye), mini horseshoe 54, zigzag 41, periwinkle 9.
- Test photo, link only: bulb vine lace, makedoandmendnovice 2024/06 (rows stated there): 7, 9, 11, then 5 stitches between purl ribs, nine taken together. First run: failed (shadows taken for holes). After the three changes above, so not blind: right pattern first of 8, 96 nats ahead; 48 of 66 holes laid; rows on the photo as counted by eye along one vine (7, 9, 11, 13, 15, 1, 3); the tops of the leaves lie where nine loops are gathered. The left and lower edges of the view are not covered. Mistakes: can't tell, too many of its holes are closed.
- Lace mistakes checked again with the new build: 3 sound swatches still 0 marks; all 6 changed patterns now named at the right row (candelabra's was "can't tell"), swapped decreases 6 of 8. Two limits moved for it: a hole counts as parted by its own strand only within 1.25 stitches (was 1.6), and a hole up to .3 stitch outside the laid ones is judged.
- Looked for more photos with rows stated and changing counts: clamshell and clove (closed fabric, no holes to lay by), St. John's wort (slipped stitch passed over two; not in stitches.py, no holes). Nupp photos: turned or no rows stated. So nupps and kyok are tested as strings, not yet on a photo.
- Not yet: a slipped stitch passed over several, decreases crossing the edge of the repeat, patterns without holes.

## 2026-12-23 (night): decreases that cross the edge of the repeat

- Written as `1| ...`: the row's repeat starts 1 stitch later, its last decrease takes 1 stitch of the next repeat (`-1|`: 1 earlier). `chart.moved`, `chart.tile`; plain stitches at the edges make up for it. The rows must come back in step: a repeat whose stitches drift sideways builds leaning fabric (seen with a wrong test pattern).
- Blind, code untouched, 10 patterns to choose from, run once; links only, both used up now:

| photo | right pattern | holes laid | place |
|---|---|---|---|
| garland lace, makedoandmendnovice 2021/12 | first, only one past the holes' cut | 131 of 144 | sure |
| cascading leaves, makedoandmendnovice 2024/04 | first, 159 nats against -393 for the next | 98 of 141 | "not sure" |

- Cascading leaves "not sure": its two halves are the same fabric, 8 rows and 5 stitches apart, so two places are equally right. `chart.twins` finds such patterns (also periwinkle); lays that differ only so count as one. After that it still says "not sure": the best other place is 41 nats behind (needs 100), so no word on mistakes there. Rows can be counted from either half; the command line says so.
- `chart.mistakes` on more sound photos (periwinkle, two crops of one photo; garland): 8 gaps beside decreases were called holes too many. They are half as wide as the pattern's holes. Limit is now the size of the smallest twentieth of the laid holes (was half the median). Chevron gave 35 marks on 134 holes, laid with only 31% of the holes explained: more than one mark per five holes now means "can't tell".
- After both, not blind: vandyke, zigzag, candelabra, garland, periwinkle right: 0 marks. Periwinkle left: 1 false "leans the wrong way" (stitches 21 pixels wide), left as it is. Horseshoe, mini horseshoe, chevron, bulb vine, cascading leaves: can't tell. The 6 changed patterns are still named at the right row.
- Not yet: a slipped stitch passed over several, patterns without holes.

## 2026-12-23 (night): a slipped stitch passed over several (sl1, k2, psso)

- `stitches.OVER`; written as in patterns: `sl1, k2, psso`, `sl1, k3, psso`, `sl1, k1, yo, k1, psso`. `sl1` is slipped as if to purl, `sl1k` as if to knit. Path: KNITTING.md. The slipped loop is one ring round the foot of all it was lifted over (`inside`), its legs crossed or not (`bent`). 6 pieces, both ways: one string, 3D and table agree on every crossing, all ravel.
- Photos, rows stated on the pages, links only, all used up now: wrapped openwork columns (makedoandmendnovice 2021/03, 4 photos of 2 yarns), eyelet mock cable (texturedknits.blogspot.com 2015/03). In both the lifted loop can be seen lying across two stitches the way the string has it. Photos w2 and w3 were turned level by hand first.
- First run, code untouched, against meshes with the same holes (yo with k2tog, ssk, cdd, sk2p, and k in every place):

| photo | first run | after the fixes, not blind |
|---|---|---|
| columns, sock yarn, w3 | first, by 24 nats | first, 40 against 25; place sure |
| columns, sock yarn, w2 | third, 25 nats behind | first, 134 against 29; place sure |
| mock cable | not laid | first, -49 against -74; place right by eye, "not sure" |

- Causes. (1) The build had the slipped loop's legs open; the page says slipped as if to purl. Crossed, it is 130 nats better on w2: the photo tells which way it was slipped (on w3 only 5). (2) Yarn of many colours: one of three colours took yarn in with the ground. `lace.grounds(many=True)`: six colours, asked only when under .6 of the holes are explained; always asked, it took small gaps for holes (3 false marks on periwinkle). (3) One hole per repeat in an even grid can be laid with the rows slanting; `alike` called that the same place, so the legs were never asked. (4) Mock cable: stitch size read twice too large (purls sunk between the knits); `which` now also tries 1.8 times smaller and larger where the holes don't fit. Places that explain under three quarters of the best one's holes are no longer offered to the legs.
- Then one run on the page's other two photos (thick purple yarn, taken steeply from the side): wrong, a k2tog mesh first by 11 and 8 nats. On one the stitch size came out at 267 pixels, twice too large, 9 holes laid. So: a lead of less than 30 nats between patterns names nothing (`which`: `named`). By that rule w2 is named, w3 and the mock cable are not, the two wrong ones neither.
- Vandyke, zigzag, horseshoe, candelabra, garland, periwinkle, cascading leaves: same as before.

## 2026-12-23 (night): patterns without holes: knits and purls from their written rows (written.py)

- `python3 written.py weights.pth in.jpg out.jpg "row 1 / row 2 / ..."`: one repeat, right side row first. The rows say which face every stitch shows from the front (`faces`; `edge` for "multiple of 14 plus 8"), so the photo only has to say where the pattern lies. texture.py reads the stitches one by one, but has to guess the repeat and stops at 8.
- Way: texture's grid, read without the pattern, says roughly where each stitch is. The repeat is laid at every place on it (`offsets`). Then the grid is followed over the photo again from the place that fits best, each patch now asked how well it explains the marks as the stitches the pattern has there (`by`, `lay`). A grid that slipped a stitch on the way is put right by this: zigzag went from 25 nats against to 505 for.
- Both sides of the fabric are tried (`back`). `fits`: 100 nats over leaving every stitch open, and better than the grid read without the pattern. `named`: fits and 30 nats ahead of the next pattern. `sure`: fits and 30 ahead of any other place.
- Photos, link only, rows stated on their pages (paraphrased by the page reader), all used up now. MDN = makedoandmendnovice, TK = texturedknits (both blogspot):

| photo | patterns to choose from | first run | now |
|---|---|---|---|
| vertical zigzag, MDN 2025/04 | 11 | first | first, sure |
| wide basket weave, MDN 2024/04 | 11 | first as 5 + 5 rows | the 6 + 4 rows the page states, seen from the back, 248 nats ahead of 5 + 5 |
| basket weave, MDN 2015/07 | 11 | first, weak | the picture shows k3, p5; the rows on the page are k3, p7. With k3, p5: 157 nats against 12 |
| basketweave, TK 2014/01 | 14 | first, sure (blind) | |
| Van Dyke check, TK 2017/02 | 14 | first (blind) | first, sure |
| Irish moss diamond, MDN 2021/03 | 14 | first (blind) | first, sure |
| diagonal zigzag, MDN 2021/12 | 14 | not sure, right one not among the first five (blind) | the photo shows the back of the fabric: with both sides tried first, sure |

  Right patterns got 157 to 623 nats, wrong ones up to 45, with one exception: the purl side of plain fabric got 522 on TK's basketweave, which is mostly purl, and would have passed as sure if asked about alone. So a pattern must also explain the photo better than the grid read without any pattern (right ones 1.04 to 1.4 times as well, that one .6). 5 + 5 rows for 6 + 4 still pass alone: a pattern that is nearly right does. The limits were set on these photos.
- By eye: zigzag, wide basket weave and diagonal zigzag lie stitch on stitch. Irish moss diamond: one diamond at the lower left was not covered.
- Check on six of these photos with the final version: the right pattern sure on all six; two wrong ones asked about alone (plain, 5 by 6 checks) on each photo: none passed.
- `mistakes`: a knit where the rows have a purl or the other way round. Only where the grid fits very closely (.9 nats per mark, as in texture.py): wide basket weave at .63 gave 7 false marks in rows at the edge of a block. No photo of a real mistake with its rows was looked for yet; tested on built fabric only. Vertical zigzag, uncropped: 0 marks at .91, "can't tell" at .87.
- Not yet: double basket weave (curved on the needle: too few stitches read), cables and slipped stitches without holes, photos turned by more than about 30 degrees.

## 2026-12-24: cables (cables.py)

- `python3 cables.py weights.pth in.jpg out.jpg "row 1 / row 2 / ..."`: one repeat, right side row first; knits, purls and crosses: `c4f`, `c6b`, `2/1 rpc`, `2/2 lc` (`stitches.cross`), `2| ...` for a repeat that starts later (as in chart.py).
- Knitting: a cable is only loops taken out of turn, one group passing before the other. `build3d.string` puts the front group in front and the other behind where they pass. Without that c6 was knotted. Now `one_strand` and `ravel` hold for c2 to c8, both ways, 2/1 and 1/1 over purl, staghorn, hugs and kisses, lattice.
- What to expect in a photo (`layout`, `looks`): columns don't jump, they slant over about 4 rows, the stitches turn with them, the group behind is hidden, and the fabric draws in (measured on one photo: 8 stitches take the room of 6). Tried and dropped: springs between neighbours (the groups fell onto each other).
- Lay: the marks folded into one repeat, against the table of the repeat, all places at once (FFT); then followed over the photo with texture.cover. `crossings`: at each crossing, the same grid once as written and once with the other group in front. Under 5 nats: too close to call.
- Photos, link only, rows on their pages; all used up. TK = texturedknits, MDN = makedoandmendnovice, TKN = TECHknitting (all blogspot).

| photo | right pattern among those tried | crossings that look as written |
|---|---|---|
| six-stitch cable, TK 2013/10 (tuned on) | first of 11, 200 against 188 | 10 of 10 |
| staghorn, TK 2015/05 | first of 11, 674 against 475 | 39 of 40 |
| hugs and kisses, TK 2016/05 | first of 11, 322 against 267 | 20 of 21 |
| rope, MDN 2015/08 | behind the same cable with a narrower gap, 118 against 133 | 3 of 3 |
| lattice, MDN 2021/03 (first run) | first of 12, 359 against 152 | 57 of 66, the others within 3 nats |

- Blind run, nothing changed after it but the `fit` rule below:

| photo | result |
|---|---|
| rope with one wrong crossing, TKN 2022/10 "unlatching" | direction right, sure; the wrong crossing found, no other marked |
| the same fabric in the before-picture | the same |
| the same after mending | sure, nothing marked |
| rope with two wrong crossings, TKN 2022/10 "I-cord" | direction right, sure; one found, the other .4 nats: too close to call |
| crossed arrow, knitting2008 2009/02 | "not sure"; reads the crossings the other way round than the page's rows, and by eye the photo does show them so |
| twisted-stitch lattice, TK 2013/03 | first, "not sure"; 1 over 1 crossings are too small to tell (77 of 136) |
| woven lattice, kakascrazyblog 2014/08 (blurred, many colours) | first by 13, "not sure" |
| spine stitch, TK 2016/02 (391 pixels wide) | not told: under 100 nats |

  So 2 of 3 different wrong crossings found, 0 false. For the ropes the purl stitches beside the cable were counted to fit the crop.
- Wrong patterns asked about alone passed as "sure" at first (six-stitch rows on staghorn and the like). Now the marks must also fit nearly as well as the build itself would give (`FIT`) and do so in nine tenths of the photo (`COVER`). Checked on 17 pairs of photo and pattern: the 8 right ones pass, the 9 wrong ones don't. Set on these photos, not tested on new ones.
- The drawing always shows the cable as written; a red ring marks where the photo has it the other way.
- Not yet: 1 over 1 crossings from small photos. Cables together with lace: last section.

## 2026-12-24: slipped stitches without holes (also cables.py)

- Notation: `sl1 wyif` / `sl1 wyib` as the knitter sees it, on either side of the work; `sl1` alone: yarn on the wrong side of the fabric.
- Knitting: a slipped stitch is not worked. Its loop reaches on up to the row where it is worked, and the yarn goes past it, behind or in front. `stitches.knit` keeps where the yarn passes (`passed`), `build3d.string` leads it clear of the loop on that side. Before, the strand was not led past at all, and a stitch slipped over three rows came out knotted. Heel stitch, half linen, linen and a stitch slipped over four rows: one strand, ravels, 95% or more of the loop pairs as in the table.
- In a photo (`shown`): the two legs of the slipped loop span all its rows; yarn in front shows as a bar. Rows come out lower the more is slipped (`SQUASH`); knit rows between purl ridges fall back (`SINK`): in brick stitch 3 of 6 rows take about a fifth of the height, measured on the photo.
- `slipped`: every slipped stitch, once as written, once worked, once with the yarn on the other side. The sign is right for 88 to 100% of them on the right pattern, about half on a wrong one. But one stitch weighs only 2 to 5 nats, so a single forgotten slip is mostly too close to call; 5 nats are asked before a stitch is marked. No photo of a real one was looked for.
- Photos, link only, rows on their pages; all used up. TK = texturedknits, KSK = knitslipknit, PP = patriciaspatchwork (all blogspot). 10 to 18 patterns to choose from.

| photo | result |
|---|---|
| half linen, TK 2014/03 (worked on) | first, 673 against 402, sure |
| linen (woven) stitch, theyarnmonkey 2011/03 (worked on) | first, 617 against 375, sure; at first half linen won with rows a third of a stitch high, now not allowed (`SHAPE`) |
| two-colour brick, TK 2015/04 (worked on) | first, 310 against 272 for the same with the yarn in front, sure |
| tweed stitch (half linen), PP 2015/01, close-up (blind) | first, 285 against 152, sure |
| the same swatch from further away (blind) | first, 514 against 324, sure |
| linen stitch, theyarnmonkey, second photo (blind) | first by 12, "not sure" |
| half linen, KSK, 400 pixels wide (blind) | second, "not sure" |
| honeycomb, KSK, 400 pixels wide (blind) | not among the first, "not sure" |
| heel stitch and slipped ribs, KSK (blind) | within 3 nats of other patterns, "not sure" |
| linen stitch scarf, olivemermaids 2010/02, from the side, many colours (blind) | wrong one first, "not sure" |

  So 2 of 8 unseen photos named (one fabric), 0 surely wrong.
- After the blind run: a pattern with slipped stitches must beat plain fabric and its purl side by 30 nats (`PLAIN`); honeycomb had passed as sure on the tweed photo when asked about alone. Still open: relatives with their slipped stitches in the same places pass alone (honeycomb and dots on half linen), though never ahead of the right one. Give more than one pattern when in doubt.
- Tried and taken back: reading at smaller stitch sizes too (marks on the strands of the yarn made plain fabric win), counting less of the worked columns in heel stitch (no gain).
- Overlay looked at for half linen and brick: the slipped loops lie on the red columns, the garter rows on the bricks.
- Not yet: slipped stitches together with lace, a real photo of a forgotten slip.

## 2026-12-24: a wrong knit or purl on real photos (sheet.py, written.py)

- Why `mistakes` never judged real photos: the pattern was carried on patch by patch and a patch that fits badly ended it. So it stopped at the mistake. But columns and rows go on there: each loop is pulled through the one below.
- `sheet.py`: the whole photo as one bent sheet, a smooth map from the photo to columns and rows (cubic splines, 2 by 1.5 stitches apart). All marks pull on it at once, moved by gradient (`lay`), about 3 seconds a photo. A stitch may show the other face at a price (`ODDS`), so the sheet holds at a mistake. Garter rows rest closer than plain ones (`HIGH`).
- Placing (`written.lay`) now uses the tables of cables.py: the whole repeat asked for in every place at once. The old way needed a reading without the pattern first and had none where ribs draw together. Right pattern first and sure on all six old photos and a waffle cloth: 1.38 to 2.6 times what is expected of such fabric (`FIT`), wrong ones up to 1.2, but for a check on a much like basket weave (1.42, passes if asked about alone).
- Trap: in cables.py a column's number is its middle, here its left edge. Half a stitch aside the sheet still settled, one stitch off in places, and gave false wrong rows on 3 of 6 sound photos.
- `against`, `wrong`: nats of each stitch for the other face, stitches side by side taken together. Over six in one place, or a doubtful surrounding: "the fabric is not what the rows say here" (a border).
- `rows`: a whole row worked another way. The sheet is laid again with that row changed and again unchanged; 15 nats to report, 20 to call it sure.
- Sound photos (the six of written.py, limits set on them): nothing surely wrong inside the patterns, 4 marked "not sure"; on diagonal zigzag the garter border is reported, rightly.
- Rows changed on purpose, photo as it is: a whole row found 18 of 18; three stitches side by side 49% (surely 33%), two 44% (24%), one 26% (10%). A single stitch leaves about 3 marks, often too few.
- Real mistakes, link only, both used up now:
  - waffle dishcloth, projectsbyjane.blogspot.com 2013/01: the page says knits and purls were swapped, not where; no rows there, read off the photo: k1, p2 / k2, p1 / k / p. Old version: no answer. New: 1105 stitches laid, one row near the top named as not as written, 44 nats, sure. By eye that is right: there the ribs show a purl bump and the valleys are smooth. Developed on this photo, so not blind. Two single marks at the lower right edge called sure look false: the sheet is up to half a stitch off there.
  - garter block on plain knitting with two purls missing, handmadebystefanie 2018/10, before and after mending, 25 pixels a stitch, an arrow across it: the right two stitches come first, by 4 nats; the mended photo gives up to 5 for sound ones. Too close to call. The block itself isn't placed surely either: 4 ridges, but one ridge up or down is within 10 nats.
- Looked for more real ones on blogspot and moderndailyknitting: none in a stitch pattern of knits and purls with usable size.
- Not yet: the sheet for lace, cables and slipped stitches; ribbing drawn together (texture.py finds a wrong purl there).

## 2026-12-24: cables together with lace (cables.py)

- `chart` takes yarn overs with as many decreases in the same row; each decrease keeps which loop lies in front. Mixed patterns build as one string without a knot.
- `stitches.flat`: a pattern worked in the round, turned into rows; `round: ...` on the command line. `c6fp`: a cable crossed on a wrong side row, all of it purled.
- Error found that way: on wrong side rows front and back of a crossing were swapped, in `stitches.knit` and in `chart`. No pattern used so far crossed there.
- Heights (`LOOKS`): a crossing or decrease leans the loops of the row BELOW, for they are moved before they are worked; the hole of a yarn over lies half a row under the middle of its own open loop. Both read off the build. Before, the lean was drawn 1.5 rows too high next to the rest. With cables alone nothing showed it, beside holes it did. Corrected, the right pattern gained on 8 of 8 old cable photos (200 to 264, 655 to 720, 354 to 399 nats) and all stay sure. Where nothing leans and nothing is open the old places stay: sheet.py counts its rows by them (the new ones gave 3 false wrong rows on sound knit and purl photos, and brick stitch was no longer sure).
- Holes are evidence too (`holey`, `gaps`): a hole should lie at a yarn over, a yarn over should show a hole. Found by colour (`lace.by_colour`). All holes may lie off to one side together (`hangs`), as yarn overs hang differently. A yarn over is a loop too and leaves weak marks (`OPEN`). Marks inside a hole belong to what is seen through it (hair, once) and are dropped.
- `onto`: each pattern also starts from where the best ones lie, so none leads only by a luckier start.
- Photos, link only, rows on their pages; all used up:

| photo | result |
|---|---|
| hat, jlyarnworks.blogspot.com 2008/07, front (worked on) | right one first: 9 nats before eyelets slanting the other way (too close to call), 30 before no eyelets, 84 before the reversed crossing; crossings 5 of 5 |
| the same hat from the side, turned upright by eye (blind) | reversed crossing 108 nats behind, crossings 5 of 5; the eyelets not settled ("no eyelets" 33 nats ahead), "not sure": shadows taken for holes |
| cable and ladder, sacrosetam.blogspot.com 2013/11 (blind) | first, 509 against 390 of 14 patterns, sure; crossings 15 of 15, front and back ones mixed |
| cable over lace, same page (blind) | first, 470 against 419 of 14 patterns, "not sure" (fits only .7 of what is expected); crossings 15 of 15 |
| cable and hole scarf, olivemermaids 2010/02 (mohair); cable scarf, knitpurladdict 2010/10 (480 pixels); waistcoat, dianne-jones 2013/04 (7 pixels a stitch) | can't tell |

- Crossings count as right when the nats speak for the way that is written; no wrong crossing was in these photos.
- By eye the drawn string has its decreases between the holes and its crossings on the ropes.
- `eyelets`: yarn overs without a hole, holes without a yarn over. Only where the pattern surely lies and the four nearest holes are in place. Sure photo (cable and ladder, limits set on it): 0 false; its holes taken away one at a time, 22 of 27 found, nothing marked elsewhere; a hole added at a random spot, 12 of 60 (most spots are too near a yarn over or outside the lace). On the photos not surely laid it would mark 1 or 2 falsely each, so it says nothing there. No photo of a real one.
- Not yet: holes in shadowed photos; wrong leans in the lace part of such a pattern (chart.py does lace alone).

## 2026-12-24: the whole photo as one sheet for cables, holes and slipped stitches (sheet.cloth, cables.faults)

- `sheet.Cloth`: the bent sheet of sheet.py with the tables of cables.py, so crossings, holes and slipped stitches hold it too. It gives every mark its own grid (`grids`); `crossings`, `slipped`, `eyelets`, `misplaced` read that instead of the patches. About a second a photo.
- Against the patches, on the 11 photos with a known pattern (8 cables, 3 cables with lace): more nats on every one (1 to 26% for marks). Crossings cut by the edge are left out, they say little.
- Real wrong crossings (TKN 2022/10, both ropes, no longer blind): 3 of 3, 18 to 23 nats; before, one was too close to call. No sound crossing is marked on the 11 photos, limit 8 nats (`MISPLACED`), sound ones reached 6.6.
- `misplaced`: a crossing forgotten, or made two rows early or late (crossings fall on right side rows). Only where the columns about it are all knit or all purl and no other crossing is in the way; not in the lattice.
- Trap: a repeat without its crossing doesn't draw in, so its table is wider; compared unscaled, forgotten crossings looked clearer than they are. Sound crossings still lean up to 9 nats to "forgotten" (cable and ladder), so 12 are asked (`FORGOTTEN`).
- Changed on purpose, one written crossing at a time, the sheet kept where the sound pattern had laid it (so easier than laying it anew): early or late 136 of 166, forgotten 18 of 22, reversed 92 of 190 (lattice of 2 over 2: 20 of 72; the rest 72 of 118).
- Laying a doubled repeat with one change anew is no test: the changed crossing slides out of the picture, and the fit is perfect.
- Holes: limit for a missing one now 1.1 stitches (`OFF`); sure photo 0 false, 18 of 27 closed ones found. Giving each hole to one yarn over only was worse: ladder holes in shadow then left false gaps. (22 of 27 in the last section: on patches, limit 1.)
- Slipped stitches: the same as on the patches (right sign 84 to 100%), 0 false on 5 photos; one forgotten slip stays too close to call.
- No real photo of a forgotten, early or late crossing was looked for.

## 2026-12-24: blind test on real wrong crossings

- Photo pair, link only, used up: paknitwit.blogspot.com 2007/04 "Inside the Sweater ER". A swatch with two plaits and the same wrong crossing in both; then with one of them mended, the page doesn't say which. No rows there: a plait of 6 stitches was seen by eye, the program chose stitches between, ground and rows between crossings from 24 ways (5 garter stitches, 8 rows).
- Run once, code untouched, laid as one sheet:

| photo | wrong crossings | sound ones | named |
|---|---|---|---|
| before | 2 of 2 lean wrong (5 and 7 nats) | 17 of 18 as written, the 18th is cut by the edge | nothing: "not sure" |
| after | the one left leans wrong (6 nats), the mended one as written (11): the left plait was mended, as seen by eye | 16 of 17 inside as written; one 9 nats wrong; one more at the edge, 1 nat | nothing: "not sure" |

- So the place of a wrong crossing is pointed to, but it can't be told surely from a sound one here.
- Why the fit is poor (.77 and .92, `FIT` asks 1.2): the cable columns are explained as well as they should be, the fluffy garter ground isn't, its marks lie nearly at random. Tried: hiding the knit rows between purl rows (`texture.MARKS[2]`): no gain, second photo worse. Fit measured on the whole sheet, or on the cable columns only: right patterns 1.1 to 2.3, wrong ones up to 1.5; no limit parts them. Taken back, the limit stays.
- New: `doubtful`: where the pattern isn't sure, crossings leaning the wrong way by more than `LOOK` (4, set on these two photos) are listed as worth a look, not as mistakes: 3 real ones and 1 sound one here.
- Other pages looked at, not usable: ineedorange 2006/06 (photo host blocked), lawsofgravity 2025/04 (small crossing right under the needle, no rows), fayknits 2015/04 (missed yarn over, blurred, no pattern), jeanmiles 2015/03 (no photo), ablessedday 2017/01, annisknittingblog 2016/08 (no photo of it).

## 2026-12-24: every cable has to be seen; the lean of a single decrease can't be told

- One wrong pattern asked for alone passed as sure (two 6-stitch cables on the photo of one): the cable that lies well carried the one that isn't there. Now `ropes` asks each cable of the pattern by itself, 1 = as well as the build itself would fit; under `THERE` (1) nothing is named, and it says which cable isn't seen. On the known photos: right patterns 1.1 to 2.3, the cable that isn't there -.1. The 7 right patterns that were sure stay sure, the 3 known wrong crossings are still found. It doesn't replace `FIT`: 11 of 25 wrong pairs pass it, the older checks stop those.
- A cable knitted plain all the way up (every crossing forgotten) passes `ropes`, it is still six knit columns; the crossings have to tell.
- Lean of single decreases (k2tog or ssk) beside cables: each one compared as written and with the other loop in front, 131 decreases on the 3 known photos: read as written 80, 54 and 56 in 100. In the second photo one place of the repeat summed to -21 nats over 16 repeats, so repeats don't save it either.
- Why: a yarn over beside it holds the decrease in the same column whichever loop is in front. In the build the two differ in one strand seen a quarter stitch longer or shorter; that is worth 1 to 2 nats a decrease (give or take 2), and `MISPLACED` asks 8. At 45 to 58 pixels a stitch it can't be seen by eye either. Taken back, not named. What shows a wrong decrease next to a yarn over is the hole in the wrong column, and that is looked for.

## 2026-12-24: the mend for each mistake (fixes.py)

- cables.py, chart.py, written.py and faults.py now print how to mend each mistake they name: which stitches come off, how far down, how the strands go back. Sources: KNITTING.md, "Mending".
- What comes off isn't looked up but follows from the one string: all that stands on a wrong loop. Checked by building the piece with the mistake and the right one: undone as told, the rest of both is the same, in the same order along the yarn, and with fewer stitches it isn't. Done for: wrong crossing, crossing forgotten, crossing two rows early, purl for knit, ssk for k2tog, knit for slipped, yarn on the other side of a slipped stitch, missed yarn over.
- A cable crossed the wrong way needs one half undone, one not crossed at all needs both: found by the check, and it is why TECHknitting's way with one half is only for the first.
- Run on the two known photos of wrong crossings: 3 of 3 named with the mend, "the 3 that go to the left" for the front cross, "to the right" for the back cross.
- Not known from the photo: how many rows there are up to the needle. Not said for a mistake that isn't sure, or where the fabric just isn't what the rows say.
- check.py: one command for all fabrics, `python3 check.py weights.pth in.jpg out.jpg "row 1 / row 2 / ..."`: cables, slipped stitches and rounds go to cables.py, lace to chart.py, knits and purls to written.py; without rows faults.py reads it as plain knitting. Run on three known photos (waffle cloth with a wrong row, garland lace, rope with a wrong crossing): the known mistakes named with their mend, none in the lace; the cloth also shows its 2 known false marks at the edge.

## 2026-12-24: holes and yarn overs counted one by one

- Cause of the missed holes "in shadow" (18 of 27): not the shadow, `lace.by_colour` finds them. The bent sheet lay wrong: in the right half of the sure photo it had ten yarn overs in a ladder where nine holes can be counted by eye. Row by row the marks can't tell that, over 18 rows the sheet slips by two.
- Now: a hole weighs three marks (`SURE`; there is one to a yarn over). And `Cloth.threaded`: from the place where holes and yarn overs meet best, hole by hole to the neighbours, each step short, so none is counted twice or left out. Across a cable a step can come out right between two yarn overs (0 or 2 rows): both are laid. `cables.spread` keeps the sheet with the fewest yarn overs without a hole and holes without a yarn over, one of them against 30 nats of marks. Sure photo: 537 nats before, 631 with both changes (hole weight included, so not quite the same scale), ladders counted right, a crossing that one way across had called two rows early is sound.
- `eyelets`: one hole to one yarn over (that failed before only because the sheet lay wrong), three of the four neighbours have to be in place, not all four, place corrected by how the neighbours lie. With the photo: a gap as dark as 1 place in 10 of the fabric means drawn shut or in shadow, 'closed', not a mistake.
- Holes covered with fabric from elsewhere in the same photo, one at a time (limits set on these photos, not blind):

| photo | found | called drawn shut | before |
|---|---|---|---|
| cable and ladder (sure) | 24 of 27 | 2 | 18 |
| ropes and mesh (not sure) | 66 of 82 | 6 | 59 |
| hat (not sure) | 9 of 10 | 0 | 5 |

- The sure photo now has one mark of its own, (1061, 499): by eye there is no hole either, between two holes twice as far apart as the rest; whether missed or drawn shut can't be seen. The mend says to stretch the fabric there first. Not sure photos would have 3 and 1 false marks at the edges, but there nothing is said.
- Other known photos unchanged: 8 right cable patterns, the 3 real wrong crossings, nothing false.

## 2026-12-24: small crossings

- Why a reversed 2 over 2 crossing is mostly missed (lattice 20 of 72): from the table itself one is worth 2 to 6 nats at 2 marks a stitch (3 over 3: 8 to 15), and that is what is seen; `MISPLACED` asks 8. Nothing is lost on the way, one small crossing just shows no more.
- So: the same crossing of the repeat is added up over the photo. At least 3 in sight, 7 in 10 leaning wrong, more than 12 nats together: each one that leans wrong is named. Written the other way round in every repeat, on 9 known photos, 27 crossings of the patterns: all 23 that are in sight 3 times or more named, at 173 of 182 places, 0 elsewhere; as written: 0. Not blind, and with the sheet kept where the sound pattern lay.
- One alone between 4 and 8 nats is printed as worth a look also where the pattern is sure: reversed one at a time 49 of 190 more (92 named), sound ones 1 of 190.

## 2026-12-24: the mends carried out on the 3D string, twice

- Asked for by the owner: are the mending steps right? Two checkers, each with its own simulator, neither seeing the other nor fixes.py, got a wrong piece, the right piece and the text. They carried the text out literally on the wrong piece's one string (loops off, loops undone, strands hooked up; no strand may pass through another, nothing cut), then compared every crossing with the right piece. Cases: `examples/mends.json`, small made-up pieces.

| | right | right in one reading only | wrong or can't be done |
|---|---|---|---|
| texts as they were, 29 cases, run 1 | 15 | 11 | 3 |
| the same, run 2 | 21 | 4 | 4 |
| corrected texts, 35 cases (6 new), run 1 | 35 | 0 | 0 |
| the same, run 2 | 35 | 0 | 0 |

- Steps made wrong on purpose (other side, wrong half, a row short, strands swapped): none passed, 82 and 89 of them in the last round.
- The runs agreed on 22 of 29 at first. The other 7: "down to row 3" (is its own stitch undone?) 4 times, which strand changes sides at a slipped stitch twice, a dropped stitch that closed up once.
- Really wrong: missed yarn over (its name holds "the pattern has a", so it got the text for a wrong purl); dropped stitch with a yarn over above it (stopped at catching the loop); dropped stitch that closed up (sewing it down only sets the count right; the strands between its neighbours are still there to hook up through, tight). Unclear: the order of three loops in a double decrease (now `on_top`).
- After the second round only wording was added, both checkers had taken it so: knit and purl are meant as seen from the front (in garter stitch it goes wrong otherwise), which way the strand is pulled, "work the rows again".
- Flaw in the 3D build that both found: the back half of a cable lay wholly behind the row above, not held by it, and `one_strand` can't see that (nothing held is no knot either). `BAND` was too long: .2 now, all crossings of 36 cable pieces held as the rows say. And a stitch made above a dropped loop seemed to be pulled through it; the dropped loop shrinks back now. cables.py reads photos with its own tables, not with this; only its drawing changes.
- Not covered: whether there is yarn enough, tension, sewing; if a stitch was made elsewhere to keep the count, nothing in the count shows it.

## 2026-12-24: blind test, cables with lace

- Six swatches with charts on silvana-tim.blogspot.com, unseen; rows read from the charts before any result (not kept here: published patterns). Left out: 2016/02 (three-part cross), 2017/03 (stitches 14 pixels wide), 2016/01 (less than one repeat in sight). Run once each, now used up: 2015/12 (cables with ladders), 2015/02 (openwork plait), 2016/07 ("ADN").
- Blind: right pattern first on 3 of 3, before the same with crossings reversed or left out (by 29, 123, 168 nats), 45 of 48 crossings read the right way; but "not sure" on all three, so no mistakes named.
- Causes, fixed (so no longer blind): `lead` was judged on the patches, where neighbours can slip by whole stitches; on the whole sheet the right place leads by 141, 275 and 60 nats, not -36, 106 and 11. White paper round a swatch was taken for the ground, 2 holes seen instead of 108: where fewer than half the yarn overs show a hole (`SEEN`), three colours are tried; that pattern then leads by 91 nats, not 29.
- Now 1 of 3 sure. The other two fit too poorly (1.08 and .75, `FIT` asks 1.2): small or blurred stitches.
- The sure one showed 4 false hole mistakes: its cables pull 38 in 100 yarn overs shut. So a single one without a hole is only a mistake where at most a quarter of the others lack theirs (`SHUT`), an extra hole only where at most 1 in 10 lies off (`LOOSE`). Sound photos: .04 to .17 and 0 to .04. Limits set on these photos.
- Known photos: the 9 right patterns that were sure stay so, no wrong one new, the 3 real wrong crossings found, nothing false in the 3 new ones. (One wrong pattern still passes `among`, stopped by `ropes`, as before.)

## 2026-12-24: cables of three parts

- '2/1/2 rc' (also lc, rpc, lpc, any sizes): the outer groups change places, the middle stays, behind both; '2/1f/2 rc': the middle in front of both. In the string, the photo tables and the check for a wrong crossing (the outer groups swapped, the middle as it is). A purled middle in front is not known: the build drew it wrong.
- `BAND` is (.17, .2) now, so that a purled middle is held too; the 36 two-part pieces still are.
- The swatch left out of the blind test for this (silvana-tim.blogspot.com 2016/02, #368, fluffy yarn, about 28 pixels a stitch), run once, used up: "not sure", nothing named, and rightly so: fit .69, the wrong version with the middle behind leads the right one by 29 nats. The crossings lie on the right columns and lean the right way at 13 of 15. The two holes seen of about 40 yarn overs: the ground is as light as the yarn.
- Slipped-stitch photos (11) against 21 patterns after judging the place on the sheet: no pattern newly passes as sure, the known ones stay.
- Mend for one crossed the wrong way: the group in front alone, as with two parts; with the middle in front it goes behind the middle. All 12 cases right in both 3D runs, see below.

## 2026-12-24: three-part cables and the shawl's repair on the 3D string, two runs

- Same two checkers, neither seeing the other, extended to three layers. Three-part cables: crossed the wrong way (8), not crossed (2), two rows early, two rows late: 12 of 12 mends right in both runs. Wrong steps: 45 and 44 tried, none passed.
- The repair of the shawl's dropped column (four steps given on 2026-12-23) on a mesh of ssk, yo with purled wrong side rows, column let down four rows: both runs the same answer. Steps 2 and 3 right. Step 1 unclear: "pull it again through the yarn over" has to be a second loop of the same strand beside the first; the first loop pulled on through the yarn over leaves nothing to ssk. Step 4 wrong if the last row's yarn over is still on the needle: another one is a stitch too many.
- The note above ("from behind") means where the strand lies: the hook goes in from the front, the strand lies behind.
- Five strands cross the gap, not four: the lowest is the yarn over of row 105, starting at the free loop. `dropped.ladder` counted 4 in four of seven views, 5 in two, 3 in one. The single free loop says an even number of rows (`undone`), so four rows means one strand was missed in the four views; two rows would mean 3 strands. Four stays the likelier, also the owner's own count, but the photos alone don't settle it.
- New sentence in the mend for a dropped stitch, for lace: each strand gives back all that its row had there. The sentence itself wasn't given to the checkers; the moves it describes are the ones they found right.
- Corrected steps, both runs right: hook in from the front, strand behind, loops not twisted. (106) one loop through the free loop, a second one from the same strand through the yarn over of row 105 on its left; (107) that row's strand through both, right loop on top, slack on its left left open; (108) as 106, through the new loop and the open slack; (109) as 107, new loop onto the needle, then the slack over the needle, right end in front, but only if that yarn over isn't on the needle already.
