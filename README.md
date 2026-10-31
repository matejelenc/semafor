# semafor

Counts green (cy2) and red/orange (cy3) fluorescent bacterial colonies on agar plates
imaged with the ChemiDoc.

An algorithm finds every colony and decides its colour. You check and correct the result
in an app, and the program then counts the colonies.

## Open Problems
1. **Merged colonies.** Overlapping colonies are detected as one circle.
2. **Edge colonies.** Edge cases: an actual colony or markers/reflection of light?
3. **Annotations.** Get some ground truth annotations.
4. **Ambigous cases.** Explicitly model the algorithm to perform two things: identify easy cases for which the probability that the algorithm is true is >= 0.99, and flag others - overlap of both colonies which cannot be classified as green/red.


## Installation (once)

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. In a terminal, inside this folder, run:

   ```
   uv sync
   ```

## Workflow

All commands are run in a terminal inside this folder.

**1. Add images.** Copy the ChemiDoc TIFFs of one imaging session into a new folder
`data/raw/<date>/`, e.g. `data/raw/20261105/`. Every plate needs two files with the same
name, ending in `cy2.tif` and `cy3.tif` (e.g. `d1_cy2.tif` and `d1_cy3.tif`). The plate
is then called `<date>_<name>`, e.g. `20261105_d1`.

**2. Align and detect.**

```
uv run semafor convert
uv run semafor detect
```

`convert` aligns the cy2 and cy3 image of each new plate (they are cropped differently)
and saves them as one image in `data/plates/`. `detect` finds the colonies on every new
plate and saves them in `data/predictions/`. Both commands only process plates they have
not processed before and take a few seconds per plate.

**3. Check and correct.**

```
uv run semafor annotate
```

The app opens at the first plate you have not checked yet. Colonies the algorithm called
green have a green circle, red ones a red circle. Fix what is wrong, then press **Next**.
A quick look is usually enough: on typical plates about 1 in 10 colonies needs a
correction (mostly faint specks, or two touching colonies with one circle). Look most
carefully at sparse plates, at ink on the lid, and at colonies touching the dish wall,
which are not counted.

| Key | Action |
|---|---|
| mouse wheel | zoom (hold **Space** and drag to move around) |
| **P** | add mode: click to add a colony |
| **S** | select mode: click or drag a colony to select and move it; drag on empty space to select several |
| **Delete** | remove the selected colonies |
| **G** / **R** | mark the selected colonies (and the ones you add next) green / red |
| **[** / **]** | make the selected colonies smaller / larger (or use the *point size* slider) |
| **V** | hide / show the circles |
| **N** / **B** | next / previous plate |
| **Ctrl+S** | save |

The *colonies* layer must be selected in the layer list (bottom left) for these keys to
work. A plate is saved, and from then on counts as checked (✓ in the plate list), when you
press Save, go to another plate, or close the window after making changes. Corrections are
saved in `data/annotations/`. If an image looks too dark, drag the *contrast limits*
slider of the cy2 or cy3 layer.

**4. Count.**

```
uv run semafor count
```

This writes `results/counts.csv`, a table with the number of green, red and all colonies
per plate, which opens in Excel. Plates you have not checked are counted from the
algorithm's result and marked `checked = False`.

## Using it from Python

```python
from semafor import load_plate, detect, Params

plate = load_plate("data/plates/20251204_d1.png")
colonies = detect(plate)                      # table with x, y, radius, label, log_ratio
colonies = detect(plate, Params(threshold=6)) # with different settings
```

## Analysis scripts

**Image statistics.** After `convert` and `detect`, run:

```
uv run python scripts/image_statistics.py
```

It writes `results/image_statistics.csv`, with one row per plate: background brightness,
saturated pixels, colony counts, median colony radius, and `ambiguous_pct`, the share of
colonies whose colour is close to the green/red threshold (check these plates carefully).
It also writes `results/image_statistics.png`, which shows the colour of every colony per
session and the colony sizes.

**Tuning and performance estimate.** The default settings are already tuned on 17 checked
plates from all 8 sessions (see [ALGORITHM.md](ALGORITHM.md), section 8), so normally you
never need to change them. Re-tune only if new kinds of plates look clearly worse. To do
so, check a few plates per session in the app, then run:

```
uv run python scripts/gridsearch.py
```

It tries many detector settings on the checked plates, prints the best ones, and estimates
how accurate the algorithm is on a new session. The results go to
`results/performance.txt`, `performance.csv`, `performance.png` and `gridsearch.csv`. To
use the new settings:
1. Copy them into the defaults of `Params` in `src/semafor/detection.py`.
2. Delete the `data/predictions/` folder.
3. Run `uv run semafor detect` again.

Your checked annotations are not touched.

## Files

| Folder | Contents |
|---|---|
| `data/raw/` | original ChemiDoc TIFFs, one folder per imaging session |
| `data/plates/` | aligned plates: PNG with cy3 in the red and cy2 in the green channel |
| `data/predictions/` | colonies found by the algorithm (CSV) |
| `data/annotations/` | colonies checked by a person (CSV); these are the ground truth |
| `results/` | counts, statistics, algorithm performance |
| `src/semafor/` | the code: `plates.py` (reading, aligning), `detection.py` (the algorithm), `app.py`, `evaluation.py`, `cli.py` |
| `scripts/` | analyses: `image_statistics.py`, `gridsearch.py` (tuning and performance estimate) |

Colony CSVs have one row per colony: `x`, `y` (pixel position of the centre, measured from
the top-left corner), `radius` (pixels) and `label` (`green` or `red`).

## How the algorithm works

[ALGORITHM.md](ALGORITHM.md) explains every step, the reasons behind it, and how accuracy
is measured. In short:
1. The agar glow is subtracted from both images.
2. Colonies are found as bright round spots in either image (Laplacian-of-Gaussian blob
   detection).
3. Each colony's brightness is measured in both images. If cy3 / cy2 is above a threshold,
   the colony is red, otherwise green.

Every colony is found once, in both images together, so a colony can no longer be counted
twice, once as green and once as red. That was the problem with the old MATLAB script.

## Known limitations

- Handwriting on the lid can show up as red "colonies" in cy3. Delete them in the app.
- Colonies touching the inner wall of the dish are not counted (the band along the wall is
  ignored, because reflections there look like colonies). Add them in the app if needed.
- In very dense regions, touching colonies may get one circle, or a cluster may get one
  large circle.

## Troubleshooting

If the app does not start and the error mentions `Attempt to retrieve context when no valid
context`, start it with `PYOPENGL_PLATFORM=glx uv run semafor annotate`.
