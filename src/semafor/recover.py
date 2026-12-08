"""Sparse recovery of colony positions from one channel of one plate.

Two solvers, both of which replace the per-clump nonlinear fit of ``clump_lib`` with one
globally posed problem and no merge heuristic:

``solve_block_greedy``
    Non-negative, multi-scale, sub-pixel matching pursuit with a non-negative least-squares
    re-solve of all amplitudes and a descent step on each new colony's position: CLEAN with
    unit loop gain and major/minor cycles, non-negative orthogonal matching pursuit, and the
    **alternating descent conditional gradient** method, which are three names for nearly the
    same algorithm. Colonies are added at the largest whitened matched-filter value and the
    pursuit stops when that value falls below ``tau`` sigma -- the method's one real knob,
    alongside the faintness floor the user is meant to set anyway.

    Three details are not optional, and each is a mistake waiting to be made (FINDINGS.md 2.3):
    the search must consider every allowed position and not only the local maxima; a new colony
    must be walked to where it best explains the residual; and two colonies may not sit closer
    than the separation at which the data stop being able to tell two from one.

``solve_block_fista`` (removed)
    The same problem as a convex program: ``min 0.5*||W(Kx - y)||^2 + lam*|x|_1, x >= 0``,
    solved by FISTA on a half-pixel grid with FFT convolution. Its support is then clustered
    into colonies. This is the textbook non-negative sparse deconvolution; it is kept so that
    the price of the greedy support search can be measured.

Both share the same scaffolding:

* **Blocks.** Connected components of the signal above a low level, grown by the kernel's
  reach. Components further apart than that cannot influence each other, so solving them
  separately is an exact decomposition of the global problem, not an approximation.
* **Whitening.** Every residual is divided by its own sigma (read noise plus a 6 % model
  error), so the detection statistic is in sigmas on every plate and in every channel.
* **Saturation.** A clipped pixel is a lower bound: its residual counts only while the model
  is *below* it. In a least-squares problem that is a hinge, which keeps the problem convex.
* **Glow.** The measured kernel is truncated at 6 % of its height, and the broad optical halo
  that remains is taken up by one non-negative flat term per block, fitted with the amplitudes.
"""


from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.fft import next_fast_len, rfft2, irfft2
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

from semafor.kernels import Kernel
from semafor.prepare import COMPRESSED, MIN_HEIGHT, MIN_SHARE_OF_TYPICAL, REL_ERROR, Prepared
from semafor.stats import VISIBLE, visible_radius

cv2.setNumThreads(1)   # determinism: no thread-dependent reduction order

# --- constants, with the evidence for each in FINDINGS.md ---------------------------------
TAU = 5.0            # a new colony must raise the whitened fit by this many sigma
SCALES = (0.7, 1.0, 1.41, 2.0)   # colony widths tried, as multiples of the plate's kernel
BLOCK_LEVEL = 4.0    # block pixels: signal above this many sigma (and at least 5 counts)
BLOCK_FLOOR = 5.0
MIN_SEPARATION = 1.5 # no two colonies of one channel may sit closer than this (px), and
MIN_WIDTHS = 0.5     # ... no closer than this many colony widths: below that the evidence for
                     # two rather than one is under 2 sigma even with no model error at all
GAP_SHARE = 1.0      # within one pass, accepted atoms stay this many kernel reaches apart
DETECT_LEVEL = 0.25  # detection uses the colony's core only, down to this share of its height
NNLS_EXACT = 160     # up to this many atoms the exact active-set solver is used
NNLS_ITERS = 400     # projected-gradient iterations for bigger blocks
TILE, TILE_MARGIN = 128, 32   # facet size for large connected pieces, and its overlap
MAX_ATOMS = 4000     # a safety stop per block; never reached on a real plate
MAX_PASSES = 20      # ... and a safety stop on the minor cycles
GIVE_UP = 3          # a place is abandoned after the fit has rejected a colony there this often
# Ask of every colony whether it is really two (see _split_once). **Off by default**: it is the
# only thing here that resolves below one colony width, and it over-counts everywhere that is
# not that crowded. Measured on the four regions: it takes the densest one, 20251204_m3, from
# 0.776 to 0.798 (above the incumbent's 0.755) and costs 0.06 to 0.14 on the other three. It
# belongs next to Peaks's `colony_size` as a per-plate choice, not as a default.
SPLIT = False
SPLIT_ROUNDS = 1     # ... once: repeating it over-splits, measured on synthetic pairs at 0.8


# ---------------------------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------------------------
@dataclass
class Block:
    """One independent piece of the plate: a rectangle plus the masks that go with it."""

    box: tuple[int, int, int, int]      # r0, r1, c0, c1 in whole-plate pixels
    data: np.ndarray                    # signal on the rectangle
    weight: np.ndarray                  # 1/sigma, zero where no data may be used
    censored: np.ndarray                # saturated in this channel: a lower bound
    seed: np.ndarray                    # where a colony centre may be placed
    core: tuple[int, int, int, int] = (0, 0, 0, 0)   # keep only atoms centred here
    atoms: list = field(default_factory=list)


def make_blocks(signal: np.ndarray, weight: np.ndarray, usable: np.ndarray, censored: np.ndarray,
                sigma: float, reach: float, region=None) -> list[Block]:
    """Splits the plate into blocks: one per connected piece of signal, tiled if it is large.

    Pieces further apart than the kernel's reach cannot influence each other, so solving them
    separately is exact. A dense plate is one single piece covering the whole dish, which would
    make every problem as large as the plate, so large pieces are cut into ``TILE``-wide facets
    with a ``TILE_MARGIN`` overlap -- faceted CLEAN. The margin is wider than the kernel, so a
    colony in a facet's core sees all of its own data; colonies in the margin are fitted too
    but kept only by the facet that owns them.
    """
    level = max(BLOCK_LEVEL * sigma, BLOCK_FLOOR)
    bright = (cv2.GaussianBlur(signal, (0, 0), 1) > level) & usable
    bright |= censored & usable                      # a clipped colony is still a colony
    grow = int(np.ceil(reach * max(SCALES))) + 1
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)
    labels, _ = ndimage.label(cv2.dilate(bright.astype(np.uint8), disc), structure=np.ones((3, 3)))
    seeds = cv2.dilate(bright.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    margin = max(grow + 2, TILE_MARGIN)
    blocks = []
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        for core in _facets(box, region, margin):
            r0, r1, c0, c1 = (max(core[0] - margin, 0), min(core[1] + margin, signal.shape[0]),
                              max(core[2] - margin, 0), min(core[3] + margin, signal.shape[1]))
            cut = (slice(r0, r1), slice(c0, c1))
            own = labels[cut] == index
            seed = seeds[cut] & own
            if not seed[core[0] - r0:core[1] - r0, core[2] - c0:core[3] - c0].any():
                continue
            blocks.append(Block(box=(r0, r1, c0, c1), data=signal[cut].astype(np.float32),
                                weight=np.where(own & usable[cut], weight[cut], 0).astype(np.float32),
                                censored=(censored[cut] & own), seed=seed, core=core))
    return blocks


def _facets(box, region, margin: int):
    """The core rectangles of one connected piece: itself if small, else one per tile."""
    r0, r1, c0, c1 = box[0].start, box[0].stop, box[1].start, box[1].stop
    if region is not None:
        x0, y0, size = region
        r0, r1 = max(r0, y0 - margin), min(r1, y0 + size + margin)
        c0, c1 = max(c0, x0 - margin), min(c1, x0 + size + margin)
        if r0 >= r1 or c0 >= c1:
            return
    if (r1 - r0) <= TILE + margin and (c1 - c0) <= TILE + margin:
        yield (r0, r1, c0, c1)
        return
    for a in range(r0, r1, TILE):
        for b in range(c0, c1, TILE):
            yield (a, min(a + TILE, r1), b, min(b + TILE, c1))


# ---------------------------------------------------------------------------------------------
# Atoms
# ---------------------------------------------------------------------------------------------
def atom_patch(kernel: Kernel, scale: float, x: float, y: float, shape: tuple[int, int]):
    """The kernel of unit height at (x, y) on a block, clipped to the block: (slice, values)."""
    (r0, r1, c0, c1), values = kernel.window(x, y, scale)
    a0, a1 = max(r0, 0), min(r1, shape[0])
    b0, b1 = max(c0, 0), min(c1, shape[1])
    if a0 >= a1 or b0 >= b1:
        return None
    return (slice(a0, a1), slice(b0, b1)), values[a0 - r0:a1 - r0, b0 - c0:b1 - c0]


def _templates(kernel: Kernel, level: float = 0.0) -> list[np.ndarray]:
    """One pixel-centred template per scale, for the correlation maps.

    ``level`` truncates the profile: the templates used to *detect* a colony keep only its core
    (down to ``DETECT_LEVEL`` of the peak), while the atom used to *subtract* it keeps the whole
    measured profile including its halo. The two jobs want different shapes. The halo carries a
    large share of a colony's total mass, spread over hundreds of pixels, so a template that
    includes it is a blunt matched filter: it smooths the statistic exactly where two touching
    colonies have to be told apart. Dropping it from the template costs nothing in calibration,
    because ``sum(w^2 r a) / sqrt(sum(w^2 a^2))`` has unit variance for *any* template.
    """
    keep = kernel.profile >= level
    radius, profile = kernel.radius[keep], kernel.profile[keep]
    out = []
    for scale in SCALES:
        span = max(int(np.ceil(radius[-1] * scale)), 1)
        rows, cols = np.ogrid[-span:span + 1, -span:span + 1]
        distance = np.sqrt(rows ** 2 + cols ** 2) / scale
        out.append(np.interp(distance, radius, profile, right=0.0).astype(np.float32))
    return out


def _correlate(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Correlation of an image with a radially symmetric template, same size, zero outside.

    FFT, not a direct sum: the kernels reach 30 px on plates with big colonies, where a direct
    convolution of a facet costs a hundred times more and the matched-filter maps are rebuilt
    once per pass. ``workers=1`` keeps the result independent of how many threads are free.
    """
    pad = template.shape[0] // 2
    shape = (next_fast_len(image.shape[0] + 2 * pad), next_fast_len(image.shape[1] + 2 * pad))
    spectrum = rfft2(image, shape, workers=1) * rfft2(template, shape, workers=1)
    full = irfft2(spectrum, shape, workers=1)
    return full[pad:pad + image.shape[0], pad:pad + image.shape[1]]


# ---------------------------------------------------------------------------------------------
# Non-negative least squares on the normal equations
# ---------------------------------------------------------------------------------------------
def nnls_gram(gram: sparse.spmatrix, rhs: np.ndarray) -> np.ndarray:
    """``argmin_{x>=0} 0.5 x'Gx - b'x``, exactly for small systems and iteratively for big ones.

    Both paths are deterministic: the active-set solver by construction, the projected
    gradient because its step size comes from a Gershgorin bound rather than from a
    thread-dependent eigenvalue estimate.
    """
    n = len(rhs)
    if n == 0:
        return np.zeros(0)
    if n <= NNLS_EXACT:
        dense = gram.toarray()
        dense.flat[:: n + 1] += 1e-8 * max(dense.trace() / n, 1e-12)
        try:
            factor = np.linalg.cholesky(dense)
            target = solve_triangular(factor, rhs, lower=True, check_finite=False)
            return nnls(factor.T, target)[0]
        except (np.linalg.LinAlgError, ValueError):
            pass
    step = 1.0 / max(float(abs(gram).sum(axis=1).max()), 1e-12)   # Gershgorin: >= largest eigenvalue
    x = np.zeros(n)
    z, momentum = x.copy(), 1.0
    for _ in range(NNLS_ITERS):
        new = np.maximum(z - step * (gram @ z - rhs), 0)
        momentum_next = 0.5 * (1 + np.sqrt(1 + 4 * momentum ** 2))
        z = new + (momentum - 1) / momentum_next * (new - x)
        x, momentum = new, momentum_next
    return x


class Fit:
    """The atoms of one block, with everything about them that can be reused.

    An atom never moves once it is placed, so its pixel patch, its row of the normal equations
    and its overlap with every other atom are computed once and cached. Without that the normal
    equations are rebuilt from scratch at every major cycle, which dominated the run time.
    """

    def __init__(self, block: Block, kernel: Kernel):
        self.block, self.kernel = block, kernel
        self.weight2 = (block.weight.astype(np.float64) ** 2)
        self.data = block.data.astype(np.float64)
        self.flat = float(self.weight2.sum())
        self.flat_rhs = float(np.sum(self.weight2 * self.data))
        self.keys: list = []
        self._patch: dict = {}
        self._rhs: dict = {}
        self._cross: dict = {}      # atom -> coupling to the flat term
        self._pair: dict = {}       # (atom, atom) -> coupling between two atoms
        self._span: dict = {}

    def patch(self, key):
        """``(window, values)`` of one atom on the block, or None if it falls outside."""
        if key not in self._patch:
            x, y, scale = key
            found = atom_patch(self.kernel, scale, x, y, self.block.data.shape)
            self._patch[key] = found
            if found is None:
                self._rhs[key], self._cross[key] = 0.0, 0.0
            else:
                window, values = found
                shared = self.weight2[window] * values
                self._rhs[key] = float(np.sum(shared * self.data[window]))
                self._cross[key] = float(shared.sum())
            self._span[key] = self.kernel.reach * scale
        return self._patch[key]

    def add(self, key) -> bool:
        """Registers a new atom. False if it lies entirely outside the block."""
        if self.patch(key) is None:
            return False
        self.keys.append(key)
        return True

    def keep(self, alive: np.ndarray) -> None:
        self.keys = [key for key, live in zip(self.keys, alive) if live]

    def _overlap(self, a, b) -> float:
        order = (a, b) if a <= b else (b, a)
        if order not in self._pair:
            (wa, va), (wb, vb) = self._patch[a], self._patch[b]
            r0, r1 = max(wa[0].start, wb[0].start), min(wa[0].stop, wb[0].stop)
            c0, c1 = max(wa[1].start, wb[1].start), min(wa[1].stop, wb[1].stop)
            if r0 >= r1 or c0 >= c1:
                self._pair[order] = 0.0
            else:
                cut_a = (slice(r0 - wa[0].start, r1 - wa[0].start),
                         slice(c0 - wa[1].start, c1 - wa[1].start))
                cut_b = (slice(r0 - wb[0].start, r1 - wb[0].start),
                         slice(c0 - wb[1].start, c1 - wb[1].start))
                self._pair[order] = float(np.sum(self.weight2[r0:r1, c0:c1]
                                                 * va[cut_a] * vb[cut_b]))
        return self._pair[order]

    def normal_equations(self) -> tuple[sparse.csr_matrix, np.ndarray]:
        """The weighted normal equations for the current atoms plus the block's flat term.

        Only pairs of atoms whose kernels actually overlap can have a non-zero entry, and those
        pairs come from one ``query_pairs`` call rather than one neighbour query per atom.
        """
        n = len(self.keys)
        rhs = np.array([self._rhs[key] for key in self.keys] + [self.flat_rhs])
        if n == 0:
            return sparse.csr_matrix(([self.flat], ([0], [0])), shape=(1, 1)), rhs
        points = np.array([[key[0], key[1]] for key in self.keys], float)
        spans = np.array([self._span[key] for key in self.keys])
        index = np.arange(n)
        rows = [index, np.full(n, n), index, [n]]
        cols = [np.full(n, n), index, index, [n]]
        values = [np.array([self._cross[key] for key in self.keys])] * 2
        values += [np.array([self._overlap(key, key) for key in self.keys]), [self.flat]]
        from scipy.spatial import cKDTree
        pairs = cKDTree(points).query_pairs(float(2 * spans.max()), output_type="ndarray")
        if len(pairs):
            near = (np.hypot(*(points[pairs[:, 0]] - points[pairs[:, 1]]).T)
                    <= spans[pairs[:, 0]] + spans[pairs[:, 1]])
            pairs = pairs[near]
        if len(pairs):
            shared = np.array([self._overlap(self.keys[i], self.keys[j]) for i, j in pairs])
            rows += [pairs[:, 0], pairs[:, 1]]
            cols += [pairs[:, 1], pairs[:, 0]]
            values += [shared, shared]
        gram = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows),
                                                           np.concatenate(cols))),
                                 shape=(n + 1, n + 1))
        return gram, rhs

    def render(self, amplitudes: np.ndarray) -> np.ndarray:
        """The model image: the atoms plus the block's flat term."""
        model = np.full(self.block.data.shape, float(amplitudes[len(self.keys)]), np.float32)
        for key, amplitude in zip(self.keys, amplitudes[:len(self.keys)]):
            if amplitude > 0:
                window, values = self._patch[key]
                model[window] += np.float32(amplitude) * values
        return model


# ---------------------------------------------------------------------------------------------
# Solver 1: multi-scale non-negative matching pursuit (CLEAN with unit gain + NNLS)
# ---------------------------------------------------------------------------------------------
def _residual(block: Block, model: np.ndarray) -> np.ndarray:
    """Weighted residual, with saturated pixels treated as lower bounds (a hinge)."""
    residual = (block.data - model) * block.weight
    if block.censored.any():
        residual[block.censored] = np.maximum(residual[block.censored], 0)
    return residual


def _statistic(residual_w: np.ndarray, weight: np.ndarray, templates, denominators):
    """Whitened matched-filter maps: one per scale, in sigmas."""
    return [_correlate(residual_w * weight, template) / denominator
            for template, denominator, in zip(templates, denominators)]


def _subpixel(z: np.ndarray, row: int, col: int) -> tuple[float, float]:
    """Sub-pixel peak of a correlation map by a parabola through three points per axis."""
    def shift(a: float, b: float, c: float) -> float:
        bottom = a - 2 * b + c
        return float(np.clip(0.5 * (a - c) / bottom, -0.5, 0.5)) if bottom < -1e-9 else 0.0
    dy = shift(z[row - 1, col], z[row, col], z[row + 1, col]) if 0 < row < z.shape[0] - 1 else 0.0
    dx = shift(z[row, col - 1], z[row, col], z[row, col + 1]) if 0 < col < z.shape[1] - 1 else 0.0
    return dx, dy


def _candidates(maps, allowed: np.ndarray, tau: float, thin: int = 0):
    """Allowed positions whose matched-filter statistic reaches ``tau``, strongest first.

    Not only the local maxima. After one atom has been placed on a pair of touching colonies,
    the residual's correlation peak is still at the *centroid* of the pair, because the
    template is wider than the gap between them -- so there is no local maximum anywhere else,
    and a search restricted to local maxima can never place the second colony. That single
    fact is what stops plain CLEAN and plain matching pursuit from resolving a close pair.
    Taking the strongest allowed position instead, with the centroid already taken, puts the
    next atom just off the pair's centre, from where the descent step below walks it onto the
    colony it belongs to.
    """
    stack = np.stack(maps)
    best = stack.max(axis=0)
    keep = allowed & (best >= tau)
    if thin > 1:
        # one candidate per min-separation disc: the strongest *allowed* position in it. The
        # mask goes inside the maximum filter, so a position that is only the best because its
        # stronger neighbours are already taken still counts -- which is the whole point.
        masked = np.where(keep, best, -np.inf)
        keep &= masked >= ndimage.maximum_filter(masked, size=thin, mode="constant", cval=-np.inf)
    rows, cols = np.nonzero(keep)
    if len(rows) == 0:
        return rows, cols, rows
    order = np.argsort(-best[rows, cols], kind="stable")
    rows, cols = rows[order], cols[order]
    return rows, cols, stack[:, rows, cols].argmax(axis=0)


def _derivative(kernel: Kernel) -> np.ndarray:
    """d profile / d radius, for the position-descent step."""
    return np.gradient(kernel.profile.astype(np.float64), kernel.radius)


def _core(kernel: Kernel) -> Kernel:
    """The kernel truncated to its core, for detection and for the descent step."""
    keep = kernel.profile >= DETECT_LEVEL
    if keep.sum() < 3:
        return kernel
    from semafor.kernels import Kernel as Shape
    return Shape(kernel.radius[keep], kernel.profile[keep], kernel.width, kernel.exponent,
                 kernel.peaks, kernel.source)


def _descend(block: Block, model: np.ndarray, kernel: Kernel, core: Kernel, slope: np.ndarray,
             key, steps: int = 2, cap: float = 2.0):
    """Walks one atom to where it explains the residual best: ADCG's descent step.

    A Gauss-Newton step on the atom's position only, with its amplitude re-solved each time
    (separable least squares). This is the half of the alternating descent conditional gradient
    method that the plain conditional-gradient step does not have, and without it the pursuit
    places atoms on a ring around a clump instead of on its colonies. The move is capped at
    ``cap`` px so that an atom cannot wander onto its neighbour.
    """
    x, y, scale = key
    x0, y0 = x, y
    weight2 = block.weight.astype(np.float64) ** 2
    for _ in range(steps):
        # the colony's core only: that is what locates it, and it is a quarter of the pixels
        patch = atom_patch(core, scale, x, y, block.data.shape)
        if patch is None:
            break
        window, values = patch
        rows = np.arange(window[0].start, window[0].stop)[:, None] - y
        cols = np.arange(window[1].start, window[1].stop)[None, :] - x
        radius = np.sqrt(rows ** 2 + cols ** 2)
        grow = np.interp(radius / scale, core.radius, slope, right=0.0) / scale
        d_x = grow * (-cols / np.maximum(radius, 1e-6))
        d_y = grow * (-rows / np.maximum(radius, 1e-6))
        local_w = weight2[window]
        residual = block.data[window].astype(np.float64) - model[window]
        if block.censored.any():
            residual = np.where(block.censored[window], np.maximum(residual, 0), residual)
        amplitude = max(float(np.sum(local_w * values * residual)
                              / max(float(np.sum(local_w * values ** 2)), 1e-12)), 0.0)
        if amplitude <= 0:
            break
        left = residual - amplitude * values
        step = []
        for gradient in (d_x, d_y):
            top = float(np.sum(local_w * left * amplitude * gradient))
            bottom = float(np.sum(local_w * (amplitude * gradient) ** 2))
            step.append(np.clip(top / max(bottom, 1e-12), -1.0, 1.0))
        if abs(step[0]) < 0.02 and abs(step[1]) < 0.02:
            break
        x, y = x + step[0], y + step[1]
        if np.hypot(x - x0, y - y0) > cap:                 # stay near where it was found
            angle = np.arctan2(y - y0, x - x0)
            x, y = x0 + cap * np.cos(angle), y0 + cap * np.sin(angle)
            break
    return (float(x), float(y), scale)


def solve_block_greedy(block: Block, kernel: Kernel, tau: float = TAU, floor: float = 0.0,
                       width: float | None = None, split: bool | None = None,
                       max_passes: int = MAX_PASSES) -> tuple[list, np.ndarray]:
    """Fits one block. Returns its atoms ``(x, y, scale)`` in block pixels and their amplitudes.

    One pass is a CLEAN minor cycle done in batch: every allowed position whose matched-filter
    statistic reaches ``tau``, taken strongest first, each walked to where it best explains the
    residual, and each kept only if it is at least ``GAP_SHARE`` kernel reaches from the others
    accepted in the same pass. Colonies a whole reach apart do not interact, so adding them
    together is exact rather than an approximation. The pass ends with a major cycle: a
    non-negative least-squares re-solve of every amplitude in the block, which drops the ones it
    cannot justify. Passes repeat until a pass adds nothing.

    A colony has to clear two bars, and both are needed. ``tau`` is statistical: the fit must
    improve by that many sigma. ``floor`` is physical: the colony's own fitted height must reach
    that many counts. Without the floor the broad halo around a bright colony -- a few per cent
    of its height, spread over hundreds of pixels -- is itself worth many sigma, and the pursuit
    fills the halo with faint atoms until it runs out of passes.
    """
    templates = _templates(kernel, DETECT_LEVEL)
    weight2 = block.weight ** 2
    denominators = [np.sqrt(np.maximum(_correlate(weight2, template ** 2), 1e-12))
                    for template in templates]
    gap = max(GAP_SHARE * kernel.reach, MIN_SEPARATION)
    # ``width`` is the colony width estimated from the narrowest colonies, ``kernel.width`` the
    # width fitted to the stacked profile. The second is inflated by the halo and by any blend
    # that survived the isolation test, so it looks like the wrong one to use here -- but
    # measured, the first resolves nothing extra and costs 0.013 of mean agreement by splitting
    # faint colonies on ``20260730_s4``, so the kernel's own width stays.
    del width
    apart = max(MIN_WIDTHS * kernel.width, MIN_SEPARATION)
    core = _core(kernel)
    slope = _derivative(core)
    thin = 2 * int(np.ceil(apart)) + 1
    fit = Fit(block, kernel)
    amplitudes = np.zeros(1)
    model = np.zeros(block.data.shape, np.float32)
    # How often the fit has thrown a colony out of each place. A place is given up only after
    # ``GIVE_UP`` tries: in an early pass, before its neighbours exist, a real colony's
    # amplitude is badly estimated and one rejection means little. Barring it for good was
    # what lost half the colonies in the densest region.
    rejected = np.zeros(block.data.shape, np.uint8)
    ring = _disc(apart)                 # "another colony already stands here"
    spacing = _disc(gap)                # "accepted in this same pass, so it may still move"
    for _ in range(max_passes):
        maps = _statistic(_residual(block, model), block.weight, templates, denominators)
        occupied = _paint(block.data.shape, fit.keys, ring)
        allowed = block.seed & (rejected < GIVE_UP) & ~occupied
        rows, cols, scales = _candidates(maps, allowed, tau, thin)
        claimed = np.zeros(block.data.shape, bool)
        fresh = 0
        for row, col, scale_index in zip(rows, cols, scales):
            if claimed[row, col]:
                continue
            dx, dy = _subpixel(maps[scale_index], row, col)
            key = _descend(block, model, kernel, core, slope,
                           (col + dx, row + dy, SCALES[scale_index]))
            moved = (int(round(key[1])), int(round(key[0])))
            inside = (0 <= moved[0] < occupied.shape[0] and 0 <= moved[1] < occupied.shape[1])
            if not inside or occupied[moved]:
                # The descent walked it onto a colony that is already there: one colony, not
                # two. Only skipped for this pass, not barred -- where the descent lands
                # depends on the model, and the model is still changing.
                continue
            if not fit.add(key):
                continue
            window, values = fit.patch(key)
            top = float(np.sum(weight2[window] * values * (block.data[window] - model[window])))
            bottom = float(np.sum(weight2[window] * values ** 2))
            # The floor must *not* be applied here. This is the atom's *incremental* height on
            # the current residual, and for the second colony of a close pair that is small
            # whatever its real height: the first atom already explains most of the light. Only
            # the joint amplitude, after the major cycle below, says how bright a colony is.
            _stamp(claimed, moved, spacing)
            _stamp(occupied, moved, ring)
            fresh += 1
            model[window] += np.float32(max(top / max(bottom, 1e-12), 0.0)) * values
            if len(fit.keys) >= MAX_ATOMS:
                break
        if not fresh or len(fit.keys) >= MAX_ATOMS:
            break
        before = set(fit.keys)
        amplitudes, model = _major(fit, floor, tau)
        for x, y, _scale in before - set(fit.keys):     # the fit could not justify these
            row, col = int(round(y)), int(round(x))
            if 0 <= row < rejected.shape[0] and 0 <= col < rejected.shape[1]:
                piece = rejected[max(row - 1, 0):row + 2, max(col - 1, 0):col + 2]
                piece[piece < GIVE_UP] += 1
    amplitudes, model = _major(fit, floor, tau)
    for _ in range(SPLIT_ROUNDS if (SPLIT if split is None else split) else 0):
        if not _split_pass(fit, amplitudes, model, kernel, tau, floor, apart):
            break
        amplitudes, model = _major(fit, floor, tau)
    return list(fit.keys), amplitudes


def _disc(radius: float) -> np.ndarray:
    """A boolean disc of the given radius, for stamping exclusion zones."""
    span = max(int(np.ceil(radius)), 1)
    rows, cols = np.ogrid[-span:span + 1, -span:span + 1]
    return np.sqrt(rows ** 2 + cols ** 2) <= radius


def _stamp(mask: np.ndarray, centre: tuple[int, int], disc: np.ndarray) -> None:
    """Sets ``disc`` around ``centre`` in ``mask``, clipped to its edges."""
    span = disc.shape[0] // 2
    r0, r1 = max(centre[0] - span, 0), min(centre[0] + span + 1, mask.shape[0])
    c0, c1 = max(centre[1] - span, 0), min(centre[1] + span + 1, mask.shape[1])
    if r0 >= r1 or c0 >= c1:
        return
    mask[r0:r1, c0:c1] |= disc[r0 - centre[0] + span:r1 - centre[0] + span,
                               c0 - centre[1] + span:c1 - centre[1] + span]


def _paint(shape: tuple[int, int], keys, disc: np.ndarray) -> np.ndarray:
    """The union of ``disc`` around every atom: where no further colony may be placed."""
    mask = np.zeros(shape, bool)
    for x, y, _scale in keys:
        _stamp(mask, (int(round(y)), int(round(x))), disc)
    return mask


SPLIT_ANGLES = 6     # directions tried when asking whether one colony is really two
SPLIT_OFFSETS = (1.0, 1.5, 2.2)   # ... and separations, as multiples of the minimum separation
# Widths for the split test only. The pursuit uses the coarse ``SCALES`` because it pays for
# one correlation map per scale per pass; the split test pays only for a few small solves, so
# it can afford a finer grid -- and it needs one. The measured kernel is routinely 10-20 %
# wider than a colony, so a colony's true width falls *between* two coarse scales, is fitted
# badly by both, and leaves a ring of residual that two smaller colonies mop up honestly. A
# finer grid gives the single-colony baseline something that actually fits.
FINE_SCALES = (0.6, 0.72, 0.85, 1.0, 1.19, 1.41, 1.68, 2.0)


def _split_once(fit: Fit, index: int, amplitudes: np.ndarray, model: np.ndarray, kernel: Kernel,
                tau: float, floor: float, apart: float):
    """Asks whether the colony at ``index`` is really two, and returns the better pair or None.

    **Why this exists.** The pursuit adds one colony at a time, each the best single addition
    given the others. On a pair closer than about 1.2 widths that path never passes through the
    right answer: with one colony already fitted at the pair's centroid, the best *single*
    addition is another colony at the centroid, which is a duplicate -- not one colony at each
    true centre. Measured: forbidding duplicates at 0.5, 0.25 or 0.15 colony widths changes
    nothing at separations of 1.0 and below, so it is the one-at-a-time path itself that is the
    obstacle, not the no-duplicates rule. The two-colony configuration has to be reached in one
    move, and this is that move. It is not a merge heuristic in reverse: nothing here decides
    anything. It proposes, and the weighted least squares accepts or rejects.
    """
    key = fit.keys[index]
    found = fit.patch(key)
    if found is None:
        return None
    window, values = found
    weight2 = fit.weight2[window]
    # the light this colony is standing on: what it explains, plus whatever is left over
    target = fit.data[window] - model[window] + amplitudes[index] * values
    if fit.block.censored[window].any():
        target = np.where(fit.block.censored[window], np.maximum(target, model[window]), target)
    x, y, scale = key
    # The baseline the pair must beat is **the best single colony of any width**, not the one
    # that happens to be fitted here. Measured: comparing against the incumbent instead was
    # what over-split well-separated colonies. A colony whose true width falls between two of
    # the four scales is fitted badly by both, leaves a ring of residual, and two smaller
    # colonies mop that ring up and lower the chi-square honestly -- so the split fires on a
    # single colony for a reason that has nothing to do with there being two. Letting the
    # baseline search the widths first removes that reason, and it costs four small solves.
    alone = np.inf
    for only in FINE_SCALES:
        piece = atom_patch(kernel, only, x, y, fit.block.data.shape)
        if piece is None:
            continue
        column = _onto(piece, window, fit.block.data.shape)
        bottom = float(np.sum(weight2 * column ** 2))
        if bottom <= 0:
            continue
        height = max(float(np.sum(weight2 * column * target)) / bottom, 0.0)
        alone = min(alone, float(np.sum(weight2 * (target - height * column) ** 2)))
    if not np.isfinite(alone) or alone < tau ** 2:
        return None                        # nothing left to explain: it is one colony
    # Two colonies that were fitted as one were fitted *too wide*, so the halves must be
    # allowed to be narrower than the whole. Without this the split never fires on the pairs it
    # is meant for: two atoms of the parent's width fit a close pair worse than one does.
    narrower = [small for small in FINE_SCALES if small <= scale]
    best = None
    for angle in np.linspace(0, np.pi, SPLIT_ANGLES, endpoint=False):
        step = np.array([np.cos(angle), np.sin(angle)])
        for share, half_scale in ((o, s) for o in SPLIT_OFFSETS for s in narrower):
            half = 0.5 * share * apart
            pair = [(x - half * step[0], y - half * step[1], half_scale),
                    (x + half * step[0], y + half * step[1], half_scale)]
            columns = []
            for twin in pair:
                piece = atom_patch(kernel, half_scale, twin[0], twin[1], fit.block.data.shape)
                if piece is None:
                    break
                columns.append(_onto(piece, window, fit.block.data.shape))
            if len(columns) != 2:
                continue
            gram = np.array([[float(np.sum(weight2 * a * b)) for b in columns] for a in columns])
            rhs = np.array([float(np.sum(weight2 * a * target)) for a in columns])
            gram.flat[::3] += 1e-9 * max(gram.trace(), 1e-12)
            try:
                heights = np.linalg.solve(gram, rhs)
            except np.linalg.LinAlgError:
                continue
            if heights.min() < max(floor, 1e-6):
                continue
            left = target - heights[0] * columns[0] - heights[1] * columns[1]
            two = float(np.sum(weight2 * left ** 2))
            if (best is None or two < best[0]) and alone - two >= tau ** 2:
                best = (two, pair)
    return None if best is None else best[1]


def _onto(piece, window, shape) -> np.ndarray:
    """A neighbouring atom's values written onto another atom's window."""
    out = np.zeros((window[0].stop - window[0].start, window[1].stop - window[1].start),
                   np.float32)
    their_window, values = piece
    r0 = max(window[0].start, their_window[0].start); r1 = min(window[0].stop, their_window[0].stop)
    c0 = max(window[1].start, their_window[1].start); c1 = min(window[1].stop, their_window[1].stop)
    if r0 < r1 and c0 < c1:
        out[r0 - window[0].start:r1 - window[0].start,
            c0 - window[1].start:c1 - window[1].start] = values[
                r0 - their_window[0].start:r1 - their_window[0].start,
                c0 - their_window[1].start:c1 - their_window[1].start]
    return out


def _split_pass(fit: Fit, amplitudes: np.ndarray, model: np.ndarray, kernel: Kernel, tau: float,
                floor: float, apart: float) -> bool:
    """One sweep of :func:`_split_once` over every colony. True if anything was split."""
    proposals = {}
    for index in np.argsort(-amplitudes[:len(fit.keys)]):
        pair = _split_once(fit, int(index), amplitudes, model, kernel, tau, floor, apart)
        if pair is not None:
            proposals[int(index)] = pair
    if not proposals:
        return False
    keys = []
    for index, key in enumerate(fit.keys):
        keys.extend(proposals.get(index, [key]))
    fit.keys = []
    for key in keys:
        fit.add(key)
    return True


def _major(fit: Fit, floor: float = 0.0, tau: float = 0.0, rounds: int = 2):
    """A major cycle: re-solve every amplitude by NNLS, drop the atoms it cannot justify.

    Two bars, and both come free with the normal equations:

    * ``A_i >= floor``: the colony's own fitted height reaches the plate's faintness floor.
    * ``A_i * sqrt(G_ii) >= tau``: it is still worth ``tau`` sigma *given every other colony in
      the block*. At the non-negative least-squares optimum the gradient in a live amplitude
      vanishes, so this product is exactly the drop in the weighted chi-square from removing
      that colony -- the same statistic that put it there, now asked in reverse. It needs no
      extra work: ``G_ii`` is already on the diagonal of the Gram matrix. It is what removes
      the duplicates a greedy support search leaves behind, in place of a merge heuristic.
    """
    for _ in range(rounds):
        if not fit.keys:
            return np.zeros(1), np.zeros(fit.block.data.shape, np.float32)
        gram, rhs = fit.normal_equations()
        amplitudes = nnls_gram(gram, rhs)
        count = len(fit.keys)
        strength = np.sqrt(np.maximum(gram.diagonal()[:count], 1e-12))
        alive = ((amplitudes[:count] > max(floor, 1e-6))
                 & (amplitudes[:count] * strength >= tau))
        if alive.all():
            return amplitudes, fit.render(amplitudes)
        fit.keep(alive)
    if not fit.keys:
        return np.zeros(1), np.zeros(fit.block.data.shape, np.float32)
    amplitudes = nnls_gram(*fit.normal_equations())
    return amplitudes, fit.render(amplitudes)


