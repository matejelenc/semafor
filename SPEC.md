# semafor app: specification

Status: agreed design, not implemented yet (updated 2026-11-02). It replaces the earlier plan of a
fully automatic detector with an estimated accuracy.

## 1. Goal

A desktop app in which a person gets reliable counts of green and red colonies, one plate at
a time and in any order. The algorithm makes a first proposal. The person tunes its
parameters until the mistakes are few, fixes the rest by hand, and saves.

Principles:
- A good user experience comes before automation and before a minimal number of buttons.
- Nothing runs on a plate until the user asks for it.
- Only **Save** changes an official annotation.
- Every saved result records how it was made, so results can be compared and repeated.
- The expert decides what counts as a colony, what is too faint to matter, and what is
  ambiguous. Defaults are only a starting point, not a claim about the right answer.

Not in scope for now:
- batch processing;
- a guaranteed precision such as 0.99;
- a trained model (see section 10).

## 2. Folders

On start, the user picks two folders. The app remembers them for the next start.

**Images folder** (read only). It holds one sub-folder per imaging session:

```
<images>/<session>/<prefix>cy2.tif
<images>/<session>/<prefix>cy3.tif
```

- `.tif` and `.tiff` are accepted, upper or lower case. An underscore before `cy` is optional.
- The plate name is `<session>_<prefix>`, for example `20251204_d1`.
- Files without a partner are skipped and listed in a warning.

**Results folder:**

```
<results>/plates/<plate>.png         aligned image, made once per plate
<results>/thumbnails/<plate>.png     small image for the grid
<results>/cache/<plate>.json         working copy, updated automatically
<results>/annotations/<plate>.json   official annotation, written only by Save
<results>/counts.csv                 one row per saved plate, rewritten on every Save
```

A new results folder means every plate starts as "not started". The old
`data/annotations/*.csv` files are not imported.

## 3. Screens

### Grid

Shows all plates, grouped by session. Clicking a plate opens it.

```
20251204
┌──────────┐ ┌──────────┐ ┌──────────┐
│ thumbnail│ │ thumbnail│ │ thumbnail│
│ ✓ Saved  │ │ ● Unsaved│ │          │
└──────────┘ └──────────┘ └──────────┘
 d1           d2 ⚑         d3
 G 512 R 201  G 390 R 88   not started
 A 14         A 31
```

| State | Meaning |
|---|---|
| Not started | no cache and no annotation |
| Unsaved | the cache differs from the annotation, or no annotation exists yet |
| Saved | the annotation exists and the cache has no newer changes |

`⚑` marks a flagged plate (section 7). Thumbnails are for recognising a plate; colonies are
too small to judge on them.

### Plate view

```
┌────────────────────────────────────┬──────────────────────────────┐
│                                    │ d2 (20251204)     < Grid >   │
│                                    │ Green 390 Red 88 Ambiguous 31│
│                                    │ Total 509   Unclassified 0   │
│           plate image              │──────────────────────────────│
│           with circles             │ View: Original | No backgr.  │
│                                    │       | Detection image      │
│                                    │ Show: cy2 cy3 circles wall   │
│                                    │       added deleted          │
│                                    │──────────────────────────────│
│                                    │ DETECT                       │
│                                    │ Method, main sliders         │
│                                    │ ▸ Advanced     [Detect]      │
│                                    │──────────────────────────────│
│                                    │ CLASSIFY                     │
│                                    │ histogram with 2 thresholds  │
│                                    │ ▸ Advanced     [Classify]    │
│                                    │──────────────────────────────│
│                                    │ [Save]  [⚑ Flag]  [Reset ▾]  │
└────────────────────────────────────┴──────────────────────────────┘
```

- Every slider also has a number box.
- Each parameter has a one-line tooltip in plain language.
- A new plate starts from the default settings. A **Use previous plate's settings** button
  copies them from the plate opened last.
- **Reset to defaults** in each section resets that section's parameters only.

## 4. Workflow rules

**Detect** finds circles, drawn in a neutral colour. It can run repeatedly:
- it replaces the circles the algorithm found earlier;
- manually added or moved circles stay;
- manually deleted circles stay deleted. A new detection is dropped if its centre lies within
  `max(3 px, 0.5 · r)` of a deleted circle, where `r` is that circle's radius;
- `min_signal` hides faint circles immediately, without running Detect again. It never hides
  manual circles.

**Classify** gives each circle a colour:
- it can run repeatedly, and colours set by hand stay;
- after the first Classify, moving a threshold updates colours immediately, because each
  circle's ratio is already known;
- a circle added afterwards is classified as soon as it is added;
- changes to background removal or the disc size need Classify to run again.

**Save** is refused while any circle is unclassified. It writes
`annotations/<plate>.json` and updates `counts.csv`.

**Cache:**
- it is written automatically after every Detect, Classify and edit;
- a plate opens from its cache if there is one, otherwise from its annotation, otherwise
  with no circles;
- closing the window or switching plates loses nothing and changes no annotation;
- if plates have unsaved work, closing the window only reminds the user how many; it does
  not force a choice.

**Reset** menu (each item asks for confirmation):

| Item | Effect |
|---|---|
| Revert to last saved | replaces the working copy with the annotation |
| Start from scratch | clears circles, edits and settings of the working copy; the annotation stays until the next Save |

## 5. Mouse and keys

| Action | Input |
|---|---|
| Zoom | mouse wheel |
| Pan | hold Space and drag |
| Add circle | Add mode (P), click; the circle snaps to the nearest brightness peak |
| Select | Select mode (S), click or drag a box |
| Move | Select mode, drag a circle |
| Delete | D under the mouse, or Delete for the selection |
| Set colour | G / R / A for selected circles and the next added ones |
| Resize | [ and ] |
| Hide circles | V |
| Undo / redo | Ctrl+Z / Ctrl+Shift+Z (for this session, not stored in the cache) |
| Save | Ctrl+S |
| Previous / next plate | B / N |

Snapping uses a small search around the click. If no clear peak is found, the circle stays
where it was clicked, with the last used radius.

## 6. Algorithm

Parameters marked **main** are always visible. The others are under "Advanced". Ranges are
starting points for the sliders.

### 6.1 Alignment (automatic)

Runs once when a plate is first needed, using the existing `plates.align`: phase correlation
on padded, log-transformed, blurred images. cy2 and cy3 differ only by a shift, with an
error under 1 px on checked plates, so this is not an interactive step.

| Parameter | Default | Meaning |
|---|---|---|
| shift x, y (Advanced) | found automatically | manual correction when the channels visibly do not overlap; changing it requires running Detect again |

### 6.2 Background removal

Existing `detection.remove_background`: Gaussian blur (sigma 1), then a white top-hat, per
channel. Used by both detection and classification.

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `background_size` | 41 px | 11-101 | disc diameter; must be larger than the largest colony |

Contrast or log transforms must never feed classification, because they would make the
ratios meaningless.

### 6.3 Dish wall

Existing `detection.dish_circle`: RANSAC on radial brightness peaks. The fitted wall is shown
on the image.

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `plate_margin` | 0.01 | 0-0.1 | ignored band along the wall, as a fraction of its radius |
| wall x, y, radius | fitted | | manual correction if the fit is wrong |

### 6.4 Detection

Both methods work on the **detection image**: the pixel-wise maximum of both background-free
channels. Circles centred outside the wall margin are dropped.

| Parameter | Default | Range | Main | Meaning |
|---|---|---|---|---|
| `min_signal` | 0 (off) | 0-255 | yes | hides circles whose brighter channel, averaged inside the classification disc, is below this |

`min_signal` has no general default because the brightness scale differs between plates. In
the reference regions, a value of 80 improved `20260730_s4` and made `20251204_m3` worse.

**Method** (main) is a choice between LoG, the default, and Foreground.

**LoG: for most plates.** Existing `skimage.feature.blob_log`.

| Parameter | Default | Range | Main | Meaning |
|---|---|---|---|---|
| `threshold` | 11 | 1-50 | yes | lower finds fainter colonies and more false ones |
| `min_radius` | 2 px | 1-10 | yes | smallest colony searched for |
| `max_radius` | 8 px | 3-30 | yes | largest colony searched for; too large puts one circle around clusters, too small puts several circles on one big colony |
| `overlap` | 0.5 | 0-1 | | above this overlap, the smaller of two circles is dropped |
| `num_sigma` | 10 | 5-20 | | number of sizes tried between min and max radius |

**Foreground: for big colonies and chains.** New, based on the 2026-11-02 prototype:
1. Foreground: pixels above `min_brightness` and above `local_contrast` × the brightest pixel
   within `local_window`.
2. Fill holes, then compute the distance transform.
3. Find seeds with `h_maxima`, using `split` as `h`.
4. Run watershed from the seeds inside the foreground.
5. Make one circle per region with at least `min_area` pixels: centre at the centroid, and
   radius `sqrt(area / π)`. There is no radius cap.

| Parameter | Default | Range | Main | Meaning |
|---|---|---|---|---|
| `min_brightness` | 15 | 1-50 | yes | how bright a pixel must be to count as colony |
| `local_contrast` | 0.65 | 0.3-0.95 | yes | higher separates touching colonies better but shrinks circles and loses faint neighbours |
| `split` | 0.4 | 0-3 | yes | lower splits more readily |
| `local_window` | 15 px | 5-51 | | area used for the local brightest pixel |
| `min_area` | 12 px | 4-100 | | smaller regions are ignored |

Known weaknesses: it can place false circles on bright agar, and it still merges tightly
touching colonies. Its defaults are rough; `split` was the lowest value tested.

Typical time on the densest plate: LoG 0.8 s, Foreground 0.3 s.

### 6.5 Classification

Existing `detection.mean_in_discs`: in a disc of `disc_fraction` · r, take the mean
background-free brightness of each channel, S2 and S3. Then:

```
log_ratio = log10((S3 + 1) / (S2 + 1))
green      if log_ratio <  t_green
red        if log_ratio >  t_red
ambiguous  otherwise
```

| Parameter | Default | Range | Main | Meaning |
|---|---|---|---|---|
| `t_green` | -0.45 | -2 to 2 | yes | below this, a colony is green |
| `t_red` | 0.0 | -2 to 2 | yes | above this, a colony is red |
| `disc_fraction` | 0.7 | 0.3-1 | | part of the radius that is measured |

- The thresholds are two handles on a histogram of the plate's `log_ratio` values, and
  `t_green` cannot pass `t_red`.
- The defaults are starting values, not validated limits. Over the current predictions they
  mark 5.5 % of colonies as ambiguous: 3 % on the median plate, 33 % on the worst plate, and
  13 % in session 20260527.
- A single-strain plate has one histogram peak. The thresholds must not be moved to split it.
  The tooltip says so.
- `ambiguous` is a normal saved label and has its own count: total = green + red + ambiguous.

## 7. Flagging crowded plates

Plates with smears or dense streaks cannot be counted reliably colony by colony. Most of
session 20260720 looks like this, and some 20260730 plates do too. They are flagged rather
than solved.

- **Flag** is a manual toggle, stored with the plate and shown on the grid and in
  `counts.csv`. A flagged plate can still be saved.
- **Coverage** is shown as a hint: the share of the dish where the detection image is above
  15. At 0.45 or more, the app suggests flagging, but it never flags by itself.
- Coverage is deliberately only a hint, because it makes mistakes in both directions. It
  wrongly catches `20251204_m6` (0.52, separate colonies) and misses `20260720_2` (0.39,
  streaks). At 0.45 it suggests 13 of the 86 plates.

## 8. Files

`cache/<plate>.json` and `annotations/<plate>.json` have the same format:

```json
{
  "format": 1,
  "plate": "20251204_d2",
  "saved_at": "2026-11-02T14:03:00",
  "flagged": false,
  "coverage": 0.32,
  "settings": {
    "shift": [12.4, -3.1],
    "wall": [553.0, 560.0, 501.0],
    "background_size": 41,
    "plate_margin": 0.01,
    "min_signal": 0,
    "method": "log",
    "log": {"threshold": 11, "min_radius": 2, "max_radius": 8, "overlap": 0.5, "num_sigma": 10},
    "foreground": {"min_brightness": 15, "local_contrast": 0.65, "split": 0.4, "local_window": 15, "min_area": 12},
    "t_green": -0.45,
    "t_red": 0.0,
    "disc_fraction": 0.7
  },
  "circles": [
    {"x": 120.4, "y": 88.1, "radius": 5.2, "label": "green", "log_ratio": -1.02,
     "source": "auto", "label_source": "auto"}
  ],
  "deleted": [{"x": 300.0, "y": 410.5, "radius": 7.1}],
  "counts": {"green": 390, "red": 88, "ambiguous": 31, "total": 509}
}
```

- `source` is `auto` or `manual`; a moved or resized circle becomes `manual`.
- `label_source` is `auto` or `manual`.
- `label` is `null` until the circle is classified.
- Files are written to a temporary name and then renamed, so a crash cannot leave half a file.

`counts.csv` columns: `plate, session, green, red, ambiguous, total, flagged, coverage,
n_added, n_deleted, n_relabelled, saved_at`.

## 9. Evidence behind the design (2026-11-02)

Prototypes were compared on 17 annotated plates and by eye on enlarged windows. The scores
favour LoG, because the annotations were corrected from LoG output.

| Method | Score | Finding |
|---|---|---|
| LoG, `max_radius` 8 | 0.941 | Good on separate colonies. Misses the middles of chains, and puts 2-3 circles on big colonies. |
| LoG, `max_radius` 5 | 0.868 | Finds more in chains, but puts up to 5 circles on a big colony. |
| Peak splitting inside circles | 0.928-0.941 | Rarely triggers, and cannot add circles outside the existing ones. Dropped. |
| Foreground + distance transform | 0.817-0.834 | One clean circle on big colonies, and better on chains. Kept as the second method. |
| Rising threshold until round | 0.808-0.859 | Can swallow a touching colony of the other colour. Dropped. |

Conclusions:
- Colony size differs too much between plates for one fixed radius, which supports tuning per
  plate.
- No classical method here solves dense streaks.
- Contrast steps do not create separation, and plain erosion would also remove colonies of
  radius 2-3 px.
- Hough was not tested. It is unlikely to work at radius 2-8 px with soft edges.

**Reference regions.** Four 100 × 100 px regions in `data/reference_regions/` were annotated
from scratch with `scripts/annotate_regions.py`, by a non-expert and quickly. Centres are
approximate, many colours were uncertain, and no radii were recorded. They are a loose guide
only. Dots were matched to circles within 5 px; 3 and 7 px gave similar conclusions.

| Region | Dots | LoG default | Foreground, first default | Agreement, LoG / Foreground |
|---|---|---|---|---|
| `20251204_m3` | 90 | 47 circles | 41 circles | 0.67 / 0.61 |
| `20260115_d3` | 33 | 26 circles | 17 circles | 0.78 / 0.52 |
| `20260527_3_6` | 106 | 58 circles | 37 circles | 0.66 / 0.50 |
| `20260730_s4` | 45 | 58 circles | 38 circles | 0.70 / 0.80 |

Agreement is 2 × matched / (circles + dots). The first Foreground default used
`min_brightness` 8 and `split` 0.75.

- **Touching colonies are still undercounted.** On three regions LoG finds 52-79 % as many
  circles as there are dots, often one circle over 2-4 dots. On the two densest of them, no
  tested setting got past 59 of 106 and 53 of 90, so this stays a job for manual cleanup.
- **Foreground stays the second method.** It lost on three of these dense regions. It was kept
  for big colonies (`20260305_ms1`), which these regions do not cover.
- **LoG defaults are unchanged.** `max_radius` 5 scored slightly higher here, but the regions
  were chosen for density, and it scored much lower on the 17 annotated plates.
- **Faint colonies are a matter of judgement.** On `20260730_s4` LoG circles many faint colonies
  that were left unclicked. This led to `min_signal`.
- **Colour looks promising, loosely.** Of 159 matched colonies, 141 got the same label, using
  -0.45 and 0. Only 1 was called green by the annotator and red by the algorithm, and none the
  other way round. The other 17 involve `ambiguous`; 12 of them were green dots that the
  algorithm called ambiguous.

## 10. Build order

1. Separate detection from classification in `detection.py`, add the Foreground method, and
   add JSON reading and writing, with tests.
2. Plate view: image, sliders, Detect, Classify, edits, cache, Save and Reset.
3. Grid, folder selection and `counts.csv`.
4. Try the app on Windows and Mac early, as neither has been tested. Fix any napari problems
   before polishing.
5. Update `README.md` and `ALGORITHM.md`, and retire the old `detect` and `annotate` commands
   and the `predictions` folder.

Implementation notes from testing napari:
- The Points layer's `A` shortcut (select all) overrides viewer shortcuts, so it must be
  overridden on the layer.
- Selecting a point changes the colour of the next added point, so the current colour must be
  set again afterwards.

Possible later steps, if the chemists want them:
- a trained model such as Cellpose or StarDist, using saved annotations as training data;
- detecting within a selected area;
- running on all unsaved plates of a session;
- two people annotating the same plates, to measure how much counts depend on the person.
