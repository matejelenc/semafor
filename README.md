# semafor

Counts green (cy2) and red/orange (cy3) fluorescent bacterial colonies on agar plates imaged
with a ChemiDoc.

The hard part is not finding colonies, it is **separating ones that touch**. A clump of three
colonies looks like one bright blob with a single peak, and every simple detector counts it
once. This algorithm instead explains the whole image as a sum of colonies of a known shape,
and adds colonies one at a time for as long as each new one explains more of the picture than
noise would. That lets it split colonies that have no visible gap between them.

## Installation (once)

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. In a terminal, inside this folder, run `uv sync`.

## Use

```
uv run python scripts/precompute.py      # counts every plate; about 25 minutes
uv run semafor                           # opens the viewer
```

`precompute.py` is the only place the algorithm runs. The viewer reads what it wrote, so it
opens instantly and **cannot change or save anything** — it is there to show what the algorithm
does on every plate.

In the viewer:

| Input | Action |
|---|---|
| click a plate, or **N** / **B** | next / previous plate |
| **G** / **R** / **A** | show or hide the green, red and ambiguous colonies |
| **V** | show or hide all of them |
| mouse wheel, drag | zoom, move around |

Counts for the plate on screen are shown top right, and `results/counts.csv` has one row per
plate for Excel.

Images live in `data/plates/` as aligned two-channel PNGs. To add a session, put its ChemiDoc
TIFFs in `data/raw/<session>/` as `<plate>_cy2.tif` and `<plate>_cy3.tif`, then re-run
`precompute.py`.

## How the algorithm works

Everything is measured from the plate itself. There are no settings to tune per plate, except
the two faintness floors described below.

```
count_colonies(plate):

    # 1. Prepare the image                                         (prepare.py)
    find the inner wall of the dish; ignore it and a 4 % band inside it
    for each channel:
        estimate the agar's own glow from the pixels that are not colonies, and subtract it
    measure how much light each channel leaks into the other, as a curve over brightness
        (it is not a constant fraction on these exports), and subtract that too
    mark saturated pixels: their true value is unknown, only "at least this"

    # 2. Measure this plate's colonies                    (stats.py, kernels.py)
    width  <- 25th percentile of the radii of clearly isolated colonies
              (a blend measures wide and never narrow, so a low percentile is the right choice)
    kernel <- the average radial profile of isolated colonies of about that width
    sigma  <- the noise level; floor <- the faintest colony that counts

    # 3. Find the colonies, one channel at a time               (recover.py)
    split the channel into blocks of connected bright pixels, and for each block:
        colonies <- empty
        repeat:
            residual <- signal - (the colonies found so far)
            for each of 4 colony widths:
                z <- match the kernel against the residual at every position,
                     whitened so that z is in units of noise
            candidates <- positions where z > 5 sigma, strongest first, kept apart
            if none: stop
            add the candidates
            re-solve every colony's brightness together, by non-negative least squares
                (a colony whose brightness falls to zero is thereby removed: the fit decides,
                 not a rule)
            nudge positions and widths a few steps down the gradient
        optionally: propose two colonies where one stands and keep the pair only if the fit
            improves by more than noise  (see "splitting", below)

    # 4. Colour, and join the two channels                       (colour.py, count.py)
    for each colony:
        ratio <- log10(cy3 / cy2), measured in a disc of 0.7 x its radius
        label <- green if ratio < -0.45, red if ratio > 0, else ambiguous
    where a green and a red colony sit at the same place:
        if one is much fainter, it is leftover leak -> drop it
        otherwise it is one colony seen in both channels -> label it 'both'

    # 5. Faintness floors                                         (count.py)
    drop colonies dimmer than green_min / red_min in their own channel
```

Two points about step 3 worth knowing, because they are what makes this work:

- **The colony shape is fixed per plate, not per colony.** This was adopted for speed, but it
  turns out to be what makes splitting possible at all: a profile that may stretch freely will
  swallow a pair of colonies into one fat blob and leave nothing behind, while a fixed one
  cannot, so the leftovers still show two lumps.
- **The threshold is in units of noise, not grey levels.** `z` has unit variance by
  construction, so "5 sigma" means the same thing on a bright plate and a dim one, and no
  per-plate threshold is needed.

### Splitting touching colonies

Two colonies closer than about two widths have a single peak: there is no dip to find, at any
contrast. Worse, adding colonies one at a time cannot reach the right answer — with one colony
already placed at the middle of a pair, the best *single* colony you can add is another one in
the same place. So the detector offers a move that proposes **two colonies where one stands**,
and keeps the pair only if the fit improves by more than noise.

On plates built from known colonies, that recovers **every** pair down to 0.6 colony widths
apart, where every other method tried on this project counts exactly one. On real plates it
also adds false splits, so it is **off by default**:

```python
count_colonies(plate, split=True)
```

### The two faintness floors

Whether a faint smudge is a colony is a judgement an expert makes, not a fact in the image, so
the algorithm does not decide it. `green_min` and `red_min` drop colonies dimmer than a given
brightness in their own channel. They are applied **after** everything is measured, never to the
image, so raising and lowering them is instant and reverses exactly.

```python
count_colonies(plate, green_min=60, red_min=60)
```

The two channels need different values because the agar glows green but not red. The default is
deliberately low, which means **faint extras on plates with few colonies**: on `20260305_ms1`,
where a person counted 17 colonies, the default gives 76 and a floor of 60 gives 16.

## What it gets right and wrong

Measured on ten regions a person annotated from scratch, having never been used for tuning
(`internal.md` has the tables):

- It counts as well as the best alternative tried, and better than the method this app used
  before, which silently misses large colonies.
- It is the only method tried here that splits touching colonies at all.
- **Plates with few, large colonies get too many faint extras** unless the floor is raised.
- **A person counting the same dense region twice differs from themselves by about 12 %**, and
  by 34 % on the hardest one. No algorithm can be judged finer than that, and neither can a
  person's count be taken as exactly right.

## Files

| Path | Contents |
|---|---|
| `src/semafor/prepare.py` | dish, agar glow, channel leak, saturation |
| `src/semafor/stats.py`, `kernels.py` | this plate's colony size, brightness and profile |
| `src/semafor/recover.py` | the search that finds the colonies |
| `src/semafor/colour.py`, `count.py` | colour, merging the channels, the public entry point |
| `src/semafor/demo.py`, `cli.py` | the viewer |
| `src/semafor/plates.py` | reading and aligning the two channels |
| `src/semafor/synthetic.py` | plates built from known colonies, for tests and measurement |
| `scripts/precompute.py` | counts every plate |
| `scripts/annotate_regions.py` | click colonies from scratch, to make new reference data |
| `data/plates/`, `data/raw/` | images |
| `data/reference_regions/` | colonies clicked by a person; `holdout/` was never tuned against |
| `results/colonies/`, `results/counts.csv` | what `precompute.py` wrote |
| `internal.md` | what has been tried, what was measured, and what is still open |

Run the tests with `uv run pytest tests`.

## Troubleshooting

If the viewer does not start and the error mentions `Attempt to retrieve context when no valid
context`, start it with `PYOPENGL_PLATFORM=glx uv run semafor`.
