# The algorithm

This document explains how semafor finds and classifies colonies, why it is built this way,
and how its accuracy is measured. For how to *use* it, see the [README](README.md). The
code is in [`src/semafor/`](src/semafor/); every step below names the function that does it.

Numbers quoted here come from the 86 plates (8 imaging sessions, ~90 000 detected colonies)
in `data/raw/` as of 2026-10-30, see `results/image_statistics.csv` and `.png`.

## Overview

```
cy2.tif ─┐                                   ┌─ top-hat(cy2) ─┐
         ├─ align ─ plate (green, red) ──────┤                ├─ max ─ LoG blobs ─ dish mask ─ colonies (x, y, r)
cy3.tif ─┘                                   └─ top-hat(cy3) ─┘                                      │
                                     mean brightness in 0.7·r disc, both channels ◄──────────────────┘
                                                          │
                                  log10(cy3 / cy2) > red_threshold ?  →  red : green
```

The key design decision: **every colony is detected once, in both channels together, and
only then classified by its colour.** The previous MATLAB script (`CircleFinder.m`) ran a
circle detector separately on each channel's image. A green colony is also faintly visible
in cy3 (bleed-through, ~10 % of its cy2 brightness), so it could be found in both runs and
counted twice. With a single detection this cannot happen.

## 1. Input data

The ChemiDoc exports each filter image as an 8-bit RGBA TIFF in which R = G = B (a
grayscale image), except that saturated pixels are painted pure red. `read_channel` takes
the maximum over R, G, B, which turns those markers back into saturated values.

The images are display exports, not raw camera data: intensities are 8-bit, clipped to 0
at the bottom on many plates, and exposure differs between sessions. Ratios between the
two channels of the *same* plate are still meaningful (section 5); absolute brightness
across plates is not.

## 2. Aligning cy2 and cy3 (`plates.align`)

Each plate's cy2 and cy3 images were cropped by hand, so they have different sizes
(1004–1169 px) and are shifted by up to 62 px.

**Transformation model: pure translation.** This was checked on 18 plates by detecting the
brightest spots in both channels, matching them, and fitting a similarity transform
(translation + rotation + scale) with RANSAC. On every plate with enough shared spots
(≥ 50 matches), the fitted scale was 1.000 ± 0.001, rotation 0.00 ± 0.02°, and a pure
translation left a median residual of 0.6–1.0 px. Camera and plate do not move between
the two exposures; only the crop differs.

**Method: phase correlation** (`cv2.phaseCorrelate`). Both images are zero-padded to the
same size, log-transformed and blurred (σ = 3 px), so that the dish rim and agar glow, which
look alike in both channels, dominate over the colonies, which differ. A Hann window
suppresses edge effects. Phase correlation finds the translation t that maximises the
inverse Fourier transform of the normalised cross-power spectrum
F₁·conj(F₂) / |F₁·conj(F₂)|, with sub-pixel precision. The cy3 image is then shifted into
the frame of the cy2 image (`cv2.warpAffine`, bilinear); areas without data become 0.

The aligned plate is stored as one RGB PNG (R = cy3, G = cy2, B = 0, lossless) in
`data/plates/`. All coordinates in the project refer to this image.

## 3. Background removal (`detection.remove_background`)

The agar fluoresces, unevenly and differently in each channel. Each channel is lightly
denoised (Gaussian blur, σ = 1 px) and then filtered with a **white top-hat**: the image
minus its morphological opening with a disc of diameter `background_size` = 41 px. The
opening (erosion followed by dilation) removes every bright structure narrower than the
disc and keeps the slowly varying background, so the top-hat keeps only small bright
objects, i.e. colonies. The disc must be clearly larger than the largest colony (radius
≲ 13 px).

## 4. Dish mask (`detection.plate_mask`)

Only detections on the agar, inside the **inner wall** of the dish, are kept
(`detection.dish_circle`). The wall and the plastic rim glow, and reflections and condensation
there look like faint colonies. On the 17 checked plates, half of all false detections were
on or beyond the inner wall with the previous mask (the largest bright region of the image),
which also contains the rim.

1. **Rough dish.** The largest bright connected region of the heavily blurred log-image
   (σ = 8 px, Otsu threshold, holes filled) gives a rough centre and radius R.
2. **Ring points.** The wall and the rim appear as thin bright concentric rings at
   0.85–1.0 R. Along 360 rays from the rough centre, every clear brightness peak of the lightly
   blurred log-image (prominence 0.15, i.e. ≳ 16 % brighter than its surroundings) is a
   candidate ring point. Colonies near the wall also produce peaks, but only rings produce
   peaks that lie on one circle at many angles.
3. **Circle fits.** Circles are fitted with RANSAC (2 px tolerance), one after the other,
   removing the points of each ring before the next fit. A ring needs points at ≥ 30 % of
   the angles. Among the rings concentric with the best-supported one, the innermost is the
   inner wall. If no ring is found, a circle of 0.93 R is used.

On all 86 plates, the fitted wall was checked by eye. Its radius is 496–523 px (0.90–0.96 R).
A band of `plate_margin` × wall radius (2 %, ~10 px) along the inner wall is excluded as well.
Rejected alternatives: masking only the glowing agar lost up to 20 % of real colonies on
plates with weak, uneven glow; fitting one circle to the outline of the bright region locks
onto the outer rim, and fitting one circle to the strongest peak per ray locks onto colonies
along the wall on dense plates.

## 5. Detection (`detection.detect`)

Every colony is bright in at least one channel, so detection runs on the pixel-wise maximum
of the two top-hat images. Using the maximum rather than the sum keeps the result
independent of the bleed-through and treats both strains equally.

Colonies are found with the **Laplacian of Gaussian (LoG) blob detector**
(`skimage.feature.blob_log`). The image is filtered with the scale-normalised kernel
−σ²∇²G_σ for 10 values of σ. This kernel is a matched filter for a bright disc: a positive
centre with a negative surround. For a disc of radius r it responds most strongly at
σ = r/√2. Local maxima in (x, y, σ) above `threshold` are colonies, with radius r = √2·σ.
If two detections overlap by more than `overlap` (50 %) of their area, the smaller is
dropped. Unlike the Hough transform used by the MATLAB script, LoG uses all pixels of a
colony, not only its edge, so it is robust to blurry colonies.

The searched radius range (`min_radius`–`max_radius`, default 2–8 px) is the most
important trade-off. Colonies range from ~3 px (dense plates of the July 2026 sessions) to
~13 px (sparse plates). A larger `max_radius` makes the detector put one large circle around
clusters of small colonies; a smaller one under-sizes big colonies, which are still found,
only with too small a radius. Only the count matters, so the tuning (section 8) prefers the
small `max_radius`: 15 % of colonies now sit at the upper bound of 8 px, 4 % at the lower.

`threshold` is in grey levels of the top-hat image. The tuned value is 11: at 3–5, noise in
the dim cy3 channel is detected as colonies; above ~15, faint real colonies are missed.

## 6. Classification (`detection.detect`, `detection.mean_in_discs`)

For each colony, the mean top-hat brightness inside a disc of 0.7 × its radius is measured
in both channels: S₂ (cy2) and S₃ (cy3). The inner 70 % avoids the blurred edge and
neighbouring colonies. When discs overlap, the smaller colony keeps the shared pixels.

The colony's colour is

    log_ratio = log10((S₃ + 1) / (S₂ + 1)),   label = red if log_ratio > red_threshold, else green.

The +1 (one grey level) avoids division by zero. A ratio cancels everything that scales
both channels equally: colony size, overall brightness, and dimming by ink on the lid.
Only the colour remains. The log makes the two classes symmetric.

**Why one fixed threshold works.** The log_ratio of all colonies is clearly bimodal, with
modes at nearly the same place in every session (median log_ratio per label):

| session | green | red |
|---|---|---|
| 20251204 | −1.08 | 0.70 |
| 20260115 | −0.90 | 0.78 |
| 20260305 | −1.31 | 0.40 |
| 20260527 | −1.10 | 0.14 |
| 20260720 | −0.98 | 0.71 |
| 20260727 | −1.02 | 0.62 |
| 20260730 | −0.90 | 0.70 |
| 20261028 | −1.05 | 0.71 |

A green colony's cy3 signal is ~10 % of its cy2 signal (log_ratio ≈ −1, bleed-through); a
red colony is 2–5× brighter in cy3. The default threshold of −0.15 lies in the gap: the
minimum of the log_ratio density (pooled over all colonies) is at −0.13, and per session
between −0.18 and +0.06, except for 20260527, the closest call (minimum at −0.30, red mode
at 0.14, probably a different exposure setting). There, 3 % of colonies lie between the
minimum and −0.15 and may be red colonies called green. 1.7 % of all colonies lie within
±0.1 of the threshold. Plates with many colonies near the threshold are listed in column
`ambiguous_pct` of `results/image_statistics.csv` (±0.2); they deserve the most careful
checking.

The colour threshold could **not** be tuned independently on the annotations: their colours
were assigned with the same ratio rule (section 8), so the tuning only confirms that −0.15
reproduces them. The density minimum above is the actual evidence for the value.

A per-plate two-component Gaussian mixture was considered and rejected: many plates
contain (almost) only one strain, where a mixture fit would invent a second class.
Normalising each channel by its own brightness was also rejected, for the same reason:
on an all-green plate it would stretch the cy3 bleed-through until it looked red.

## 7. Evaluation (`evaluation.py`)

Predictions are compared with checked annotations plate by plate.

**Matching.** A predicted colony may be paired with a true colony only if its centre lies
inside it (distance ≤ true radius, at least 3 px). Among the allowed pairings, the
one-to-one assignment with the smallest total distance is found with the Hungarian
algorithm (`scipy.optimize.linear_sum_assignment`). Unpaired predictions are false
positives, unpaired true colonies are false negatives.

**Metrics** (per plate):
- `precision` = matched / predicted; `recall` = matched / true;
- `label_accuracy` = fraction of matched colonies with the correct colour;
- `score` = 2 × (matched with correct colour) / (predicted + true). This is the F1 score in
  which a colony only counts if it is both found and correctly coloured. It is the single
  number the tuning maximises;
- the green, red and total counts of both, from which count errors are computed.

## 8. Tuning and performance estimate (`scripts/gridsearch.py`)

**Grid.** `min_radius` ∈ {2, 3, 4}, `max_radius` ∈ {8, 10, 13}, `threshold` ∈
{4, 6, 8, 11, 15}, `plate_margin` ∈ {0, 0.01, 0.02, 0.03, 0.05}, `red_threshold` ∈
{−0.6, −0.45, −0.3, −0.15, 0}: 5625 combinations. `plate_margin` only removes detections and
`red_threshold` only relabels, so only 45 detector runs per plate are needed. Plates run in
parallel (joblib).

**Selection.** The best settings maximise the `score` pooled over all colonies of all
checked plates (each plate's score weighted by its number of colonies). The plain mean over
plates was rejected: it let the two sparse plates of 20260305 (14 and 36 colonies, most
false detections being faint specks) push the threshold up and lose real colonies on all
dense plates.

**Honest performance estimate: leave-one-session-out cross-validation.** Choosing settings
on the same plates that are used to measure performance overestimates it. So for each
imaging session, the settings are chosen on all *other* sessions and evaluated on the
held-out session. Sessions, not plates, are held out, because plates of one session share
exposure and growth conditions. A new session is the realistic future case.

**Reported** (`results/performance.txt`): mean precision, recall, label accuracy and score.
Then, per plate, the relative count error (predicted − true)/true for green, red and total:
its mean is the **systematic bias** (does the algorithm favour one strain?) and its mean
absolute value is the typical error. Finally, the error of the red fraction
red / (red + green), usually the quantity of biological interest. Means come with 95 %
bootstrap confidence intervals over plates (2000 resamples). If the interval for the red
fraction error contains 0, there is no evidence of a systematic preference for either
strain. Relative errors on plates with very few colonies of one strain (e.g. 2 red colonies)
are noisy, so look at the red-fraction error as well.

**Result (2026-10-31).** 17 checked plates, 2–3 per session, 9 827 colonies (3 422 red).
Leave-one-session-out chooses `threshold` 11, `max_radius` 8 and `red_threshold` −0.15 for
every held-out session; `min_radius` (2 or 3) and `plate_margin` (0.01 or 0.02) vary but
barely matter. Estimated performance on a new session:

| metric | value |
|---|---|
| score | 0.90 (0.93–0.98 on all but the two sparse 20260305 plates) |
| precision / recall | 0.89 / 0.94 |
| green count error | +8.7 % mean bias (95 % CI +0.5 to +23 %), 9.8 % typical |
| red count error | −1.2 % mean bias (95 % CI −7.5 to +6 %), 9.3 % typical |
| red fraction error | −3.9 points (95 % CI −8.6 to −0.9) |

The green over-count and the red-fraction bias come mostly from the two sparse 20260305
plates, where faint specks and debris are counted as (mostly green) colonies; on dense
plates the errors are a few percent. Compared with the previous hand-picked settings, the
number of corrections needed on the checked plates (false detections + missed colonies +
wrong colours) dropped from 20 to 12 per 100 colonies.

## 9. Caveats

- **Who annotated.** The 17 checked plates in `data/annotations/` were not annotated by a
  chemist. They were made by reviewing, by eye, enlarged crops of every doubtful candidate
  from a deliberately permissive detector run (low threshold, radius 2–20 px): faint
  detections, detections near the wall, ink on the lid, and large circles that might hold
  several colonies. Strong detections were accepted without individual review. Clusters
  were split into single colonies with a small-radius run, and colours were set with the
  ratio rule at −0.15. They should be spot-checked by a chemist, especially faint colonies,
  colonies touching the wall, and dense clusters.
- **Anchoring bias.** Because the annotations start from detector candidates, colonies that
  no detector setting finds are missing from them, and the colours are circular (section 6).
  To measure this, annotate one or two plates from scratch (delete their prediction file
  before opening them in the app) and compare.
- **What to annotate next.** More sparse plates (like 20260305), which are the weakest case,
  and plates with a high `ambiguous_pct`.
- **8-bit display exports.** Saturated pixels (up to ~1 % on some plates, column
  `cy2_saturated_pct`) make bright colonies' ratios less accurate, and clipping at 0 hides
  faint signals. Exporting raw 16-bit single-channel images with fixed exposure would make
  the colour measurement more robust.
- **Known errors:** handwriting on the lid (fluoresces in cy3), faint specks on sparse
  plates, two circles on one large colony (radius > 8 px), one circle on two touching
  colonies, and colonies touching the inner wall, which are ignored.

## Parameters

All in `detection.Params`; pass different values as `detect(plate, Params(threshold=6))`.

| Parameter | Default | Meaning |
|---|---|---|
| `min_radius` | 2 px | smallest colony radius searched for (tuned) |
| `max_radius` | 8 px | largest colony radius searched for (tuned) |
| `threshold` | 11 | minimum LoG blob strength (≈ grey levels above background) (tuned) |
| `red_threshold` | −0.15 | log10(cy3/cy2) above which a colony is red (density minimum, section 6) |
| `overlap` | 0.5 | overlap fraction above which the smaller of two detections is dropped |
| `background_size` | 41 px | disc diameter for the top-hat background removal |
| `plate_margin` | 0.01 | ignored band along the inner wall, as fraction of the wall radius (tuned) |
