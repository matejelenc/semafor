# internal.md — what has been tried, what was measured, what is still open

Working notes, not documentation. `README.md` describes what the code does now; this file says
why it does that and what else was tried, so nobody repeats the dead ends.

## 1. The problem

Colonies that touch are counted as one. Everything else about counting these plates is easy.
Images are 1113×1113 two-channel 8-bit exports, 32 to 3400 colonies per plate, colony radius
3–8 px. The channels are aligned by a pure translation (validated by RANSAC, error < 1 px).

Two facts make it hard, both measured here:

- **Two colonies closer than about 2 widths have one intensity maximum.** Measured on a fine
  grid: the second maximum appears at 1.6 widths for equal brightness, and at 2.0 widths when
  one is 1.5–2× brighter. Real colonies always differ in brightness, so 2.0 is the practical
  figure. No sharpening, deconvolution-before-peak-finding or `h_maxima` can create a maximum
  the function does not have — anything that *seeds from local maxima* is blind below it.
- **Adding colonies one at a time cannot reach the right answer below ~1.2 widths.** With one
  colony fitted at the centre of a pair, the best single colony you can add is another one at
  the same centre. This is deeper than the maxima argument and was established by ruling out
  the alternatives by measurement (supplying the true size changes nothing; shrinking the
  minimum separation from 0.5 to 0.15 widths changes nothing).

## 2. Ground truth, and how far to trust it

| Set | What it is | Status |
|---|---|---|
| `data/reference_regions/*.csv` (4 regions, 291 dots) | clicked from scratch, no predictions shown | used for tuning |
| `data/reference_regions/holdout/` (10 regions, 268 dots) | same, **never used for tuning** | the only honest test |
| `data/reference_regions/holdout/repeat/` (3 regions) | the same regions clicked a second time, blind | measures the noise |
| `data/annotations/` (17 plates) | made by *correcting* an older detector's output | biased towards it; floor only |

**The reference is noisy, and the noise was measured.** The same person annotated three
hold-out regions a second time without seeing the first pass:

| Region | pass 1 | pass 2 | self-agreement |
|---|---|---|---|
| `20260305_ms2` (sparse) | 37 | 37 | **1.000** |
| `20260727_r2` (chains) | 41 | 40 | 0.840 |
| `20260730_r4` (dense, saturated) | **50** | **33** | 0.795 |

**Ceiling ≈ 0.88 agreement; mean absolute count difference between passes 12 %.** Differences
below roughly 0.08 in agreement are not real. On isolated colonies the reference is exact; on
dense clumps it is not, and "how many colonies are in this blob" may have no answer a person
recovers twice.

Two further cautions. **Colour labels are not ground truth**: on the sparse hold-out plate all
37 colonies were labelled green by eye and all 37 measure red (`log10(cy3/cy2)` +0.34 to +0.54)
— the agar glows green under them. Position and count are the truth; colour comes from the
ratio, which is cleanly bimodal in every session. And **the dots carry no radius**, so matching
uses a fixed tolerance; on plates with 6–20 px colonies a 5 px tolerance is far too harsh, which
is why counts and several tolerances are reported rather than one number.

## 3. Methods tried

Agreement = 2 × matched / (found + clicked), one-to-one within 5 px, each method at its own best
faintness floor.

### On the four tuning regions

| Method | mean | note |
|---|---|---|
| Foreground (bright areas split by shape) | 0.638 | worst on dense regions |
| LoG blobs | 0.720 | the old default |
| Peaks (sharpen each channel, take maxima) | 0.820 | the old best |
| Group fitting, DAOPHOT-like (free width per colony) | ~0.75 | **12–255 min per plate** |
| Fast superposition fitting (fixed profile, block-coordinate LM) | 0.773 | |
| Learned, zero-shot (Spotiflow, pretrained) | 0.810 | fails the time limit, +1.1 GB |
| Multi-threshold deblending + second-moment counting | **0.830** | |
| **Sparse recovery (shipped)** | 0.746 | |

### On the ten hold-out regions — the ranking nearly inverts

| Method | mean | median abs. count error | regions scored 0.000 |
|---|---|---|---|
| *the person's own second pass* | *0.878* | *0.12* | — |
| LoG | **0.723** | 0.41 | 0 |
| **Sparse recovery (shipped)** | **0.699** | **0.36** | 0 |
| Multi-threshold deblending | 0.600 | 0.70 | 0 |
| Fast superposition fitting | 0.557 | 0.45 | 0 |
| Peaks | 0.366 | 0.49 | **3** |

**This is the most important table in the file.** Every method except LoG was tuned against the
same 291 dots in four regions of one character, and the ordering did not survive ten varied
regions. The two leaders are inside the noise of each other and of the ceiling.

Sparse recovery was chosen over LoG because it ties on agreement, has the better count error,
is much better on the two cases this project exists for (chains 0.721 vs 0.455; the dense
`20260727_4` 0.792 vs 0.537), and is the only one that can split touching colonies at all.

**Peaks, the old recommended method, is the worst on unseen data and fails outright on three
regions** — it finds nothing on plates with large or diffuse colonies, because its sharpening
step erases a colony that is large relative to its `colony_size`. Anyone picking it for touching
colonies on such a plate would get a silently wrong count. That is why it is gone.

### Decomposition, measured against exact truth

Synthetic plates of colony pairs at a known separation (`semafor.synthetic`). `count_error` is
(found − true)/true; every classical method sits at −0.50, i.e. one colony found where two are.

| separation (widths) | Peaks / LoG / Foreground | deblending | fast fitting | **sparse recovery, split on** |
|---|---|---|---|---|
| 0.6 | −0.50 | −0.50 | −0.50 | **0.000** |
| 0.8 | −0.50 | −0.50 | −0.069 | **0.000** |
| 1.0 | −0.50 | −0.44 | −0.005 | **0.000** |
| 1.2 | −0.50 | −0.055 | −0.005 | +0.023 |
| 1.5 | −0.50 | 0.000 | 0.000 | +0.78 |

Caveat the author of that method insisted on: the synthetic colonies *are* its model, so this
is what it does when the model is right, not a promise about agar. On real plates the split
costs accuracy (0.746 → 0.680 on the tuning regions) and doubles false colonies on sparse
plates, which is why it ships off.

### Rejected, with reasons

| Idea | Why not |
|---|---|
| Hough circles with bright-only voting | good on dense regions, fills sparse plates with hundreds of false circles |
| Per-plate GMM on the colour ratio | fails on single-strain plates |
| Per-channel normalisation | turns bleed-through red |
| Agar-glow masking | lost ~20 % of colonies |
| Rising threshold until round | swallows a touching colony of the other colour |
| Peak splitting inside existing circles | rarely fires; cannot add a colony outside one |
| The literal convex program (non-negative L1, FISTA) | the convolution operator's condition number is 4.5 million; returns nothing after 300 iterations. This is why radio astronomy runs CLEAN and not the Lasso on the same mathematics |
| BLASSO / atomic norm by SDP | infeasible in 2-D at this size |
| Cellpose, StarDist | 305 M parameters / no macOS-arm64 wheel; hours per plate at the 3× upscale these models need to see a 3–8 px colony |
| Bilobedness gate on the split | built and measured: **it never fired once** (0 of 70 splits rejected). The threshold was calibrated for "is there a colony here", which is far too small for "is this orientation better than that one" |

## 4. Things that were measured and are worth keeping

- **The colony model is the ceiling, not the noise.** One radially symmetric profile describes a
  real colony to 10–12 % of local brightness (9–20 % across plates, measured on 1481 colonies),
  and 31–83 % RMS over the colony body by a stricter measure. The code assumes 6 %. Rebuilding
  the synthetic plates with elliptical, per-colony-exponent colonies shows where this binds:
  **below 1.0 widths it dominates and nothing recovers the count; between 1.0 and 1.5 widths the
  count survives it.** That band is where the real gain is.
- **A fixed per-plate profile is what makes splitting possible.** Adopted for speed. Measured:
  after subtracting one fixed-width colony, the leftovers have two maxima 77 % of the time at
  0.8 widths and 93 % at 1.2, against 0 % in the original image. A profile free to stretch
  swallows the pair instead and leaves nothing.
- **Ignore 4 % of the dish radius, not 1 %.** The wall and rim glow. This alone cut false
  colonies on `20260305_ms2` from 185 to 61 for one method and 123 to 69 for another, at no cost
  elsewhere.
- **Faintness floors remove only noise, when set right.** On synthetic pairs, doubling the floor
  removed 102 detections and lost none of the 207 real colonies found.
- **Sparse plates are the trap.** Three independent methods produced 110–287 false colonies on
  near-empty agar before being fixed, each by a different mechanism (window-level normalisation,
  a fixed width band shattering big colonies, rim arcs). Always test a new per-plate statistic on
  empty agar before believing a score on dense regions.

## 5. Where this is weak

1. **Plates with few, large colonies** get far too many faint extras at the default floor
   (76 against 17 annotated on `20260305_ms1`); the floor must be raised. The faintness floor is
   not optional there.
2. **Nothing below 1.0 colony widths** on real plates, and the model error says nothing will be
   without a better colony model.
3. **Saturated clumps** have unreliable colour (both channels clipped) and are where the human
   reference is least reproducible.
4. **Smeared plates** (most of session 20260720) cannot be counted colony by colony by anyone.
   They are to be flagged, not solved.
5. **The split has no multiple-comparison correction.** It tries 8 widths × 6 angles × 3 offsets
   against a threshold calibrated for a single test, which is why its error is not monotone in
   separation. A few lines would fix it; untried.

## 6. Mistakes made here, so they are not repeated

- **`OPENBLAS_NUM_THREADS` set after numpy is imported does nothing.** OpenBLAS reads it at
  import. A guard placed below `import numpy` is dead code. `scripts/precompute.py` sets it at
  the top of the file, before any import, which is the only place it works.
- **Run-to-run differences were blamed on nondeterminism; they were machine load.** Four runs
  of the same input gave bit-identical results while wall time varied 195 → 1022 s. Timings
  taken on a loaded machine are useless: the same method measured 11 s busy and 3 s idle.
- **Tuning six constants on 291 dots in four similar regions does not generalise.** See the two
  tables in §3. This is the single clearest lesson here.
- **Comparing your floored result against someone else's unfloored one flatters you.** When any
  number is quoted at a tuned floor, every number it is compared with must be too.
- **Two modules both called `predict.py` silently return the same one.** Python's module cache
  made two completely different methods produce byte-identical scores, which is how it was
  caught. Load by file path when comparing implementations.
- **A table in a write-up can describe a different configuration than the code that ships.**
  Every method examined here had at least one such stale row. Re-measure, do not transcribe.

## 7. What to do next, in order

1. **More annotated regions.** 268 dots overturned conclusions drawn from four parallel
   investigations. It is by far the cheapest improvement available, and the repeat-pass
   measurement says how much of the remaining disagreement is even resolvable.
2. **A better colony model** — elliptical, or a per-colony width — which §4 says is the binding
   constraint, and which would fix the over-splitting and the sparse-plate extras at once, since
   both come from a round kernel failing to explain a non-round colony.
3. **A gate on the split that knows when not to fire**, with a correction for the number of
   configurations tried.
4. Only then, speed. The algorithm takes 3–37 s per plate; the budget was 600 s.
