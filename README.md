# semafor

Counts green (cy2) and red/orange (cy3) fluorescent bacterial colonies on agar plates
imaged with the ChemiDoc.

This is an app for semi-manual counting. You run the algorithm step by step on a plate, tune
its parameters until the mistakes are few, fix the rest by hand, and save. The counts and the
settings used are stored per plate.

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

## Starting the app

```
uv run semafor
```

On the first screen, choose two folders:

- **Images folder**: one sub-folder per imaging session, with two files per plate that end in
  `cy2.tif` and `cy3.tif`:

  ```
  images/20251204/d1_cy2.tif
  images/20251204/d1_cy3.tif
  ```

  This plate is called `20251204_d1`. The app only reads this folder.
- **Results folder**: the app writes everything here. Annotations in this folder do not
  depend on the images folder's location.

The app remembers both folders for the next time. You can also give them directly:
`uv run semafor --images path/to/images --results path/to/results`.

## Working on a plate

The grid shows all plates by session, with their state and counts: **not started**,
**unsaved** or **saved**. Click a plate to open it, in any order.

**1. Detect.** Set the parameters and press **Detect**. Circles are white until they have a
colour. Press Detect as often as you like. Circles you added or changed stay, and circles
you deleted do not come back.

**2. Fix the circles.** See the keys below. To see what the algorithm sees, choose *Detection
image* under View. To hide faint circles immediately, use **Hide fainter than**.

**3. Classify.** Press **Classify**. Each circle becomes green, red or ambiguous. After that,
moving a threshold (or dragging its line on the histogram) changes the colours immediately.
Colours you set by hand stay.

**4. Save.** Press **Save** or Ctrl+S. Nothing else changes the official annotation. Everything
in between is kept automatically as a working copy, so you can close the app or switch plates
at any time without losing work. You can also re-open a saved plate and change it: the saved
version stays as it is until you press Save again.

| Input | Action |
|---|---|
| mouse wheel | zoom |
| drag | move around (in Select mode, hold **Space**) |
| **P** | Add mode: click to add a circle, right-click to delete one |
| **S** | Select mode: click or drag a box to select, drag a selected circle to move it |
| **D** | delete the circle under the mouse |
| **Delete** | delete the selected circles |
| **G** / **R** / **A** | make the selected circles green / red / ambiguous; with nothing selected, sets the colour of new circles (press again for automatic) |
| **[** / **]** | make the selected circles smaller / larger |
| **V** | hide / show the circles |
| **Ctrl+Z** / **Ctrl+Shift+Z** | undo / redo |
| **Ctrl+S** | save |
| **B** / **N** | previous / next plate |

New circles snap to the nearest colony and take its size. Turn this off under Tools.

Other useful controls:

- Under **View**, the second list draws only green, only red, only ambiguous or only uncoloured
  circles. It only changes what is drawn, not the counts or what is saved. Circles that are not
  drawn cannot be edited. **cy2** and **cy3** switch the image channels instead.
- **Flag** marks a plate as not reliably countable, for example because of smears. The app
  suggests it when the coverage is high, but only you can set it.
- **Reset** has *Revert to last saved* and *Start from scratch*. Both ask first. Neither changes
  the saved annotation.
- **Defaults** resets the parameters of a section. **Copy previous plate** takes the settings of
  the plate you opened before. Every new plate starts from the defaults.
- Every parameter explains itself when you hold the mouse over it. Rarely needed parameters
  are under *Advanced* and *Image preparation*.

## What to report back

The app is meant for finding out what experts need before anything is automated further.
Useful things to note while using it:

- from what brightness a circle counts as a real colony (the value of **Hide fainter than**);
- which colonies really are ambiguous, and whether the thresholds separate them well;
- which settings work for which kinds of plates;
- what is still slow or impossible to fix by hand.

The settings used are saved with each plate, so these findings can be looked up later.

## Files

| In the results folder | Contents |
|---|---|
| `annotations/<plate>.json` | official annotation, written only by Save |
| `cache/<plate>.json` | working copy, updated automatically |
| `counts.csv` | one row per saved plate: green, red, ambiguous, total, flag, number of manual changes; opens in Excel |
| `plates/`, `thumbnails/` | aligned images and small images, made once per plate |

The JSON format is described in [SPEC.md](SPEC.md), section 8. It holds the circles that count
(`circles`), those hidden as faint (`hidden`), those you deleted (`deleted`), the settings used
and the counts.

| In this repository | Contents |
|---|---|
| `src/semafor/` | `detection.py` (the algorithm), `annotation.py` (the rules for editing a plate), `project.py` (the two folders), `plate_view.py`, `grid_view.py`, `widgets.py`, `app.py` (the interface), `plates.py` (reading and aligning images), `evaluation.py` |
| `tests/` | run with `uv run pytest` |
| `scripts/` | older analyses, see below |
| `data/raw/` | original ChemiDoc TIFFs, one folder per imaging session |
| `data/plates/`, `data/predictions/`, `data/annotations/`, `results/` | data of the older analyses |
| `data/reference_regions/` | four small regions annotated from scratch, a very loose guide |

## Older analysis scripts

These come from before the app and work on the files in `data/plates/`, `data/predictions/` and
`data/annotations/`, not on the app's results folder. New plates are not added to these folders
any more.

- `uv run python scripts/image_statistics.py`: statistics per plate.
- `uv run python scripts/gridsearch.py`: tunes the one-step `detect` function on `data/annotations/`.
- `uv run python scripts/annotate_regions.py`: annotates `data/reference_regions/` from scratch.

## How the algorithm works

[ALGORITHM.md](ALGORITHM.md) explains every step and the reasons behind it. In short:
1. The agar glow is subtracted from both images.
2. Colonies are found as bright spots in either image, with one of three methods. *LoG* looks
   for round bright blobs and suits most plates. *Foreground* splits bright areas by their shape
   and suits big colonies and chains. *Peaks* sharpens each image and takes its brightest points,
   and suits touching colonies. Its most important setting is *Colony size*: raise it if one
   colony gets several circles.
3. Each colony's brightness is measured in both images. Two thresholds on cy3 / cy2 make it
   green, red or ambiguous.

Every colony is found once, in both images together, so a colony can no longer be counted
twice, once as green and once as red. That was the problem with the old MATLAB script.

## Known limitations

- Handwriting on the lid can show up as "colonies" in cy3. Delete them with a box in Select
  mode.
- Colonies touching the inner wall of the dish are ignored, because reflections there look like
  colonies. Add them by hand, or lower the wall margin under *Image preparation*.
- Tightly touching colonies often get one circle, in LoG and Foreground, and less often in Peaks. Plates with smears cannot be
  counted colony by colony: flag them.
- The app has only been tested on Linux so far, not yet on Windows or Mac.

## Troubleshooting

If the app does not start and the error mentions `Attempt to retrieve context when no valid
context`, start it with `PYOPENGL_PLATFORM=glx uv run semafor`.
