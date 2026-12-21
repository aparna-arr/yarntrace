# Handoff: knitting yarn tracer (written 2026-12-21, UTC)

For the knit helpers project, which takes over from the original conversation.

**Update, same day: work moved to the project. See the end of NOTES.md. Synthetic data is ruled out, so steps 3-5 below no longer apply.**

## Goal
Trace the yarn path through the stitches in a photo of knitting. Later: find mistakes and explain how to fix them.
Tracing has to be good first. Personal use only.

## How the owner wants it done
- Research first, then plan, then execute.
- Take notes in parallel (NOTES.md is the running log).
- Do not run a big model until you are sure you understand how yarn and knitting work.
- Look at diagrams online.
- Train and test with images of knitting in progress.

## Where things stand
**No accuracy results exist.** Nothing has been shown to trace yarn on any photo yet.

Done:
- PLAN.md (original approach), NOTES.md, KNITTING.md (structure, lace, repair; UNVERIFIED).
- synth.py: synthetic photos with exact yarn paths. No lace: no yarn overs, decreases, ladders or free loops.
- net.py, train.py, yarn.py (tracer), score.py, eval_synth.py, eval_real.py. The scorer returns 1.0 on perfect
  input. The tracer and both eval scripts have never been run on a trained model.
- real_split.json: 26 Open Images photos (20 train, 6 test). real_truth.json: hand marks on 2 test photos,
  made before any model output, by Claude and not by a knitter.

Stopped:
- Training was stopped at step 500 of 2600, when the owner asked for understanding first.

## Next steps, in order
1. Look at structure diagrams and check KNITTING.md against them. The English Wikipedia "Knitting" article
   uses: Knit-schematic.png, "Knitting knit and purl stitches.png", "Knitting red courses stockinette
   garter.png", "Knitting wales slip stitch.png", "Slipped stitch mistake.jpg". None has been viewed yet:
   the image server rate-limited every attempt.
2. Ask the owner the three questions at the end of KNITTING.md (chart key, chart row, dropped column).
3. Check synth.py's loop interlocking against the diagrams. Its crossing order has only been judged by eye.
4. Add lace to the generator from the owner's chart: yarn overs, single and double decreases, double yarn
   overs, ladders, free loops, crossed needles, hook, lifeline, plain backgrounds.
5. Only then train. Score on synthetic, then on the owner's photos.

## The owner's photos
20 images were shared in the original conversation: one lace project with needles, a crochet hook, a white
lifeline, loose strands during a repair, two shots of the chart, and one screenshot of an earlier annotation
(it suspects a long strand and a lost yarn over; unverified, and long bars are normal in this lace).
They are NOT in this repo and will not survive the original session. Attach them again in the project.
They are sharper and more useful than anything found online. Keep the whole project as one group when
splitting train and test, since the shots are near-duplicates.

## Environment notes
- CPU only, 4 cores. PyTorch installs from PyPI. Training step took about 0.9 s (batch 8, 256 px).
- A cloud environment named "yarntrace" was created allowing en.wikipedia.org, commons.wikimedia.org and
  upload.wikimedia.org. Pick it when starting a session. Wikimedia rate-limits this shared address, so
  space requests well apart.
- Not allowed there: Flickr, Hugging Face. 689 candidate training photos are only on Flickr.
- ResNet-18 ImageNet weights: github.com/huggingface/pytorch-image-models, release v0.1-rsb-weights,
  resnet18_a1_0-d63eafa0.pth. Old format; convert with convert_weights.py.
- Not saved in the repo: photos, generated data (regenerate with `python3 gendata.py data/syn 6000 100000`,
  a few minutes), model checkpoints.

## Prior work (from search summaries, papers not read in full)
No method found for tracing yarn from ordinary photos. Closest: CT2Yarn (crochet from CT), Neural Inverse
Knitting and "reverse knitting" (photo to stitch labels), HANDLOOM (cable tracing through crossings).
