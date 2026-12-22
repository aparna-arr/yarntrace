# Yarn tracer pilot: plan

Goal now: photo of knitting -> ordered yarn path(s) through the stitches, with over/under.
Goal later: find mistakes by reading the path (dropped, twisted, split, extra loops) and explain the fix.

## Now (2026-12-22)
The yarn is followed as one string, built from known knitting and fitted to the photo; the network only says where legs are.
- Plain knitting: follow.py, checked by eval_follow.py. Yarn over mesh: lace.py. Both say "can't tell" when the photo doesn't settle it.
- Next, in order: departures from the pattern (dropped stitches), true paths marked on a few lace photos and a new blind set, purl and ribbing read from photos, lace with double yarn overs and double decreases.
See the end of NOTES.md.

## Gate (added 2026-12-21)
Met: KNITTING.md is checked, and the owner approved training on real photos on 2026-12-22.

## Changed 2026-12-21
Real photos only (owner's rule). Every synthetic step below is retired; a real-photo plan follows once KNITTING.md is confirmed.

## Approach
1. Real photos: Open Images (CC-BY Flickr), labels Knitting / Crochet / Stitch / Wool. Hand-pick
   close-ups where strands are resolvable. Split by photo into train (unlabelled) and test (held out).
2. Synthetic photos: 3D yarn model (stockinette, reverse, garter, rib, seed; twisted/dropped stitches),
   rendered with ply, fuzz, lighting and perspective. Gives exact labels, including hidden yarn.
3. Network: U-Net, ImageNet encoder. Per pixel: yarn centreline, strand direction, gap between strands,
   and at each point where yarn dives under another strand, a vector to where it comes back out.
4. Tracer: centreline -> fragments -> join fragments across hidden parts (one-to-one matching) -> paths.
5. Adapt to real photos: self-training on the train photos.
6. Test: synthetic with exact truth, AND hand-annotated crops of held-out real photos.
   Real-photo scores are the ones that count.

## Go / no-go for mistake detection
Centreline precision and recall, and correct joins, on held-out real photos. Mistakes are only
detectable if joins are right, so join accuracy matters more than centreline accuracy.
