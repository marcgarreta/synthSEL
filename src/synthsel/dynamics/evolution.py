"""Lesion-mask evolution with known per-lesion change (the "ground truth" of the simulator).

A baseline lesion map (26-connected components labelled 1..N) is evolved into one or more
follow-up maps. Each lesion keeps its label through time, new lesions get new labels, and every
change is recorded, so the change of each lesion is known exactly. This is the mask-level
counterpart of the Fake Lesion Mask module of TimeLesSeg (Caselles-Ballester et al., 2026),
run forward in time and with geometric control of growth:

- **grow** (SEL-like): concentric growth of the whole border by `d` mm at every step, the
  defining pattern of slowly expanding lesions. Implemented with an exact Euclidean distance
  transform in mm (anisotropic voxels), not repeated binary dilation.
- **shrink**: concentric erosion of the border by `d` mm.
- **new**: a new lesion with a smooth irregular shape, placed in allowed tissue.
- **stable**: unchanged (and, in the image, unchanged voxel for voxel).

Lesions never merge: growth is blocked one voxel away from other lesions, so per-lesion
identity and volume stay well defined (confluence is a stated limitation).

Two growth modes (`EvolutionConfig.growth`):

- ``binary``: the border moves `d` mm per step from the previous step's mask. A voxel is added
  when its centre is within `d` mm of the lesion, so displacements below one voxel add nothing
  and never accumulate.
- ``pv`` (partial volume): growth is measured from the *baseline* border and set as a
  percentage of the baseline volume per step, compounded (V_t = V_0 (1 + p)^t). Each voxel
  outside the baseline lesion gets a coverage fraction f = clip(1 + (D_t - dist) / h, 0, 1),
  with `dist` its distance (mm) to the baseline lesion, `h` the mean voxel size and `D_t` the
  border displacement solved so that V_0 + sum(f) * voxel = V_t. Sub-voxel growth is therefore
  represented exactly and accumulates over steps. The binary label map marks f >= 0.5; the
  image is a blend (1 - f) * tissue + f * lesion (see `scripts/simulate_followup.py`).

The image side (painting the grown rim as lesion, the eroded rim as healthy tissue) is done by
`synthsel.diffusion.inpaint` or by the heuristic baseline in `synthsel.dynamics.render`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, label

from synthsel.synthesis.copy_paste import STRUCT_26

KINDS = ("stable", "grow", "shrink", "new")


@dataclass
class EvolutionConfig:
    """Probabilities and magnitudes of each change type.

    Defaults loosely follow the "realistic" FLM setting of TimeLesSeg (stable lesions are the
    majority, enlargement is the dominant change, shrinkage is rare, large lesions are kept
    stable), but growth is expressed in mm per step so that SEL-like expansion is controlled.
    """

    p_grow: float = 0.25
    p_shrink: float = 0.05
    grow_mm: tuple[float, float] = (0.5, 2.0)  # border displacement per step, uniform
    shrink_mm: tuple[float, float] = (0.5, 1.5)
    n_new: tuple[int, int] = (1, 6)  # new lesions per step, inclusive
    new_volume_mm3: tuple[float, float] = (15.0, 400.0)
    min_volume_mm3: float = 10.0  # smaller baseline lesions stay stable
    max_volume_mm3: float = 2500.0  # larger (often confluent) lesions stay stable
    gap_voxels: int = 1  # minimum free voxels kept between two lesions
    growth: str = "binary"  # "binary" (mm per step) or "pv" (% volume per step, partial volume)
    grow_pct: tuple[float, float] = (0.02, 0.20)  # pv mode: volume growth per step, uniform


@dataclass
class LesionChange:
    """Known change of one lesion over one step."""

    lesion: int
    step: int
    kind: str
    volume_before_mm3: float
    volume_after_mm3: float
    distance_mm: float = 0.0  # border displacement requested (+ grow, - shrink)
    blocked_fraction: float = 0.0  # share of the requested growth shell that was not allowed
    donor: str = ""  # for new lesions shaped from a real lesion: its donor pair

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvolutionStep:
    """One step: the follow-up map and the voxels whose state changed."""

    labels: np.ndarray  # follow-up lesion map, int32, same ids as before + new ids
    to_lesion: np.ndarray  # bool: healthy before, lesion now (grown rims and new lesions)
    to_healthy: np.ndarray  # bool: lesion before, healthy now (eroded rims)
    changes: list[LesionChange] = field(default_factory=list)
    # new lesion id -> (placement slices, payload of the shape source, e.g. a BankLesion)
    sources: dict[int, tuple[tuple[slice, ...], Any]] = field(default_factory=dict)
    # pv growth only: coverage fraction (0..1) of grown rims outside the baseline lesions
    fraction: np.ndarray | None = None
    owner: np.ndarray | None = None  # pv growth only: growing lesion id of each rim voxel


# A shape source returns (binary shape crop, payload) for a new lesion; None = random blobs.
ShapeSource = Callable[[np.random.Generator], tuple[np.ndarray, Any]]


def components(mask: np.ndarray) -> np.ndarray:
    """26-connected components labelled 1..N (int32)."""
    labels, _ = label(mask, structure=STRUCT_26)
    return labels.astype(np.int32)


def grow(lesion: np.ndarray, distance_mm: float, spacing: tuple[float, ...],
         allowed: np.ndarray) -> np.ndarray:
    """Concentric growth: every voxel within `distance_mm` of the lesion, if allowed."""
    if distance_mm <= 0 or not lesion.any():
        return lesion.copy()
    dist = distance_transform_edt(~lesion, sampling=spacing)
    return lesion | ((dist <= distance_mm) & allowed)


def shrink(lesion: np.ndarray, distance_mm: float, spacing: tuple[float, ...]) -> np.ndarray:
    """Concentric erosion: keep voxels deeper than `distance_mm` from the lesion border."""
    if distance_mm <= 0 or not lesion.any():
        return lesion.copy()
    depth = distance_transform_edt(lesion, sampling=spacing)
    return lesion & (depth > distance_mm)


def random_blob(volume_mm3: float, spacing: tuple[float, ...], rng: np.random.Generator,
                irregularity: float = 0.35) -> np.ndarray:
    """A smooth, irregular, roughly ellipsoidal binary blob of about `volume_mm3`.

    An ellipsoid with random axes (ratio up to 1:2, typical of ovoid MS lesions) is perturbed
    by smoothed noise and thresholded at the level that gives the requested volume.
    """
    voxel = float(np.prod(spacing))
    radius_mm = (3 * volume_mm3 / (4 * np.pi)) ** (1 / 3)
    axes = radius_mm * rng.uniform(0.75, 1.5, 3)
    axes *= radius_mm / np.prod(axes) ** (1 / 3)  # keep the volume of the ellipsoid
    half = np.ceil(1.8 * axes.max() / np.asarray(spacing)).astype(int) + 2
    grid = np.meshgrid(*[np.arange(-h, h + 1) * s for h, s in zip(half, spacing, strict=True)],
                       indexing="ij")
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    coords = np.stack([g.ravel() for g in grid])
    local = (rot @ coords).reshape(3, *grid[0].shape)
    r = np.sqrt(sum((local[i] / axes[i]) ** 2 for i in range(3)))
    noise = gaussian_filter(rng.normal(size=r.shape), sigma=max(1.0, half.min() / 3))
    noise /= noise.std() + 1e-8
    field_ = r + irregularity * noise * 0.5
    n_vox = max(1, int(round(volume_mm3 / voxel)))
    thr = np.partition(field_.ravel(), n_vox - 1)[n_vox - 1]
    blob = field_ <= thr
    # keep the largest component so the blob is one lesion
    lab = components(blob)
    if lab.max() > 1:
        blob = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return blob


def place_blob(blob: np.ndarray, allowed: np.ndarray, rng: np.random.Generator,
               tries: int = 200) -> tuple[slice, ...] | None:
    """A random position where the whole blob falls on `allowed` voxels, or None."""
    bs = np.asarray(blob.shape)
    if np.any(bs >= allowed.shape):
        return None
    candidates = np.argwhere(allowed)
    if len(candidates) == 0:
        return None
    for _ in range(tries):
        centre = candidates[rng.integers(len(candidates))]
        lo = centre - bs // 2
        if np.any(lo < 0) or np.any(lo + bs > allowed.shape):
            continue
        sl = tuple(slice(int(a), int(a + b)) for a, b in zip(lo, bs, strict=True))
        if allowed[sl][blob].all():
            return sl
    return None


def _others_blocked(labels: np.ndarray, lesion_id: int, gap: int) -> np.ndarray:
    """Voxels a lesion may not grow into: other lesions plus a `gap`-voxel ring."""
    others = (labels > 0) & (labels != lesion_id)
    if gap > 0 and others.any():
        others = binary_dilation(others, STRUCT_26, iterations=gap)
    return others


@dataclass
class GrowthPlan:
    """Partial-volume growth of all growing lesions over all steps (``pv`` mode)."""

    owner: np.ndarray  # int32: growing lesion that owns each rim voxel (0 = none)
    fractions: list[np.ndarray]  # per step: float32 coverage of rim voxels (step 1..T)
    volumes: dict[int, list[float]]  # lesion -> continuous volume at steps 0..T (mm^3)
    displacement: dict[int, list[float]]  # lesion -> border displacement D_t (mm), steps 0..T
    blocked: dict[int, float]  # lesion -> share of the target growth that could not be placed


def coverage(dist: np.ndarray, displacement: float, h: float) -> np.ndarray:
    """Fraction of each voxel covered when the border moves `displacement` mm outwards."""
    return np.clip(1.0 + (displacement - dist) / h, 0.0, 1.0)


def plan_pv_growth(labels: np.ndarray, allowed: np.ndarray, spacing: tuple[float, ...],
                   kinds: dict[int, str], rates: dict[int, float], n_steps: int,
                   cfg: EvolutionConfig, max_mm: float = 6.0) -> GrowthPlan:
    """Coverage fractions so that each growing lesion has V_t = V_0 (1 + rate)^t exactly.

    Each lesion grows only into `allowed` voxels that are not within `cfg.gap_voxels` of another
    lesion or of another growing lesion's rim, so rims never touch.
    """
    voxel = float(np.prod(spacing))
    h = float(np.prod(spacing)) ** (1 / 3)
    sp = np.asarray(spacing, float)
    margin = np.ceil(max_mm / sp).astype(int) + 2
    owner = np.zeros(labels.shape, np.int32)
    fractions = [np.zeros(labels.shape, np.float32) for _ in range(n_steps)]
    volumes, displacement, blocked = {}, {}, {}
    for lid in sorted(k for k, v in kinds.items() if v == "grow"):
        lesion0 = labels == lid
        if not lesion0.any():
            continue
        idx = np.argwhere(lesion0)
        lo = np.maximum(idx.min(0) - margin, 0)
        hi = np.minimum(idx.max(0) + margin + 1, labels.shape)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi, strict=True))
        les = lesion0[sl]
        taken = owner > 0
        if cfg.gap_voxels > 0 and taken.any():
            taken = binary_dilation(taken, STRUCT_26, iterations=cfg.gap_voxels)
        ok = (allowed & ~_others_blocked(labels, lid, cfg.gap_voxels) & ~taken)[sl] & ~les
        dist = distance_transform_edt(~les, sampling=spacing)
        v0 = float(les.sum()) * voxel
        rate = rates.get(lid, 0.0)

        def vol(d: float) -> float:
            return v0 + float(coverage(dist, d, h)[ok].sum()) * voxel

        vols, ds = [v0], [0.0]
        v_max = vol(max_mm)
        for t in range(1, n_steps + 1):
            target = v0 * (1.0 + rate) ** t
            if target >= v_max:
                d = max_mm
            else:
                a, b = ds[-1], max_mm
                for _ in range(40):
                    m = 0.5 * (a + b)
                    a, b = (m, b) if vol(m) < target else (a, m)
                d = b
            f = coverage(dist, d, h) * ok
            fractions[t - 1][sl] = np.maximum(fractions[t - 1][sl], f.astype(np.float32))
            vols.append(v0 + float(f.sum()) * voxel)
            ds.append(d)
        rim = fractions[n_steps - 1][sl] > 0
        owner[sl][rim & (owner[sl] == 0)] = lid
        target_t = v0 * (1.0 + rate) ** n_steps - v0
        blocked[lid] = round(max(0.0, 1.0 - (vols[-1] - v0) / target_t), 3) if target_t > 0 \
            else 0.0
        volumes[lid], displacement[lid] = vols, ds
    return GrowthPlan(owner, fractions, volumes, displacement, blocked)


def assign_kinds(labels: np.ndarray, spacing: tuple[float, ...], cfg: EvolutionConfig,
                 rng: np.random.Generator) -> dict[int, str]:
    """Choose stable / grow / shrink for each baseline lesion (fixed over all steps)."""
    voxel = float(np.prod(spacing))
    counts = np.bincount(labels.ravel())
    kinds = {}
    for lid in range(1, len(counts)):
        if counts[lid] == 0:
            continue
        vol = counts[lid] * voxel
        if not cfg.min_volume_mm3 <= vol <= cfg.max_volume_mm3:
            kinds[lid] = "stable"
            continue
        u = rng.uniform()
        kinds[lid] = ("grow" if u < cfg.p_grow
                      else "shrink" if u < cfg.p_grow + cfg.p_shrink else "stable")
    return kinds


def evolve_step(labels: np.ndarray, allowed: np.ndarray, spacing: tuple[float, ...],
                kinds: dict[int, str], rates: dict[int, float], step: int,
                cfg: EvolutionConfig, rng: np.random.Generator,
                shape_source: ShapeSource | None = None,
                plan: GrowthPlan | None = None) -> EvolutionStep:
    """Apply one step of change to `labels`.

    Args:
        labels: current lesion map (ids 1..N, possibly with gaps).
        allowed: tissue where lesion may appear or grow (brain minus CSF, typically).
        kinds: change type of each existing lesion (see `assign_kinds`); missing ids are stable.
        rates: border displacement in mm per step for grow/shrink lesions.
        step: index written into the change records (1 = first follow-up).
        shape_source: shapes for new lesions (e.g. `LesionBank.sample`, real lesion shapes);
            default: random smooth blobs with log-uniform volume.
        plan: partial-volume growth plan (``pv`` mode); growing lesions then follow it, their
            rims are excluded from `to_lesion` (they are blended, not painted voxel by voxel)
            and kept free of new lesions.
    """
    voxel = float(np.prod(spacing))
    out = labels.copy()
    changes: list[LesionChange] = []
    ids = [int(i) for i in np.unique(labels) if i > 0]
    for lid in ids:
        lesion = labels == lid
        before = float(lesion.sum()) * voxel
        kind = kinds.get(lid, "stable")
        d = rates.get(lid, 0.0)
        if kind == "grow" and plan is not None:
            frac = plan.fractions[step - 1]
            out[(plan.owner == lid) & (frac >= 0.5) & (out == 0)] = lid
            changes.append(LesionChange(
                lid, step, "grow", plan.volumes[lid][step - 1], plan.volumes[lid][step],
                plan.displacement[lid][step], plan.blocked.get(lid, 0.0)))
        elif kind == "grow":
            ok = allowed & ~_others_blocked(out, lid, cfg.gap_voxels)
            target = grow(lesion, d, spacing, np.ones_like(allowed))
            new = grow(lesion, d, spacing, ok)
            shell = target & ~lesion
            blocked = float((shell & ~new).sum()) / max(1.0, float(shell.sum()))
            out[new & ~lesion] = lid
            changes.append(LesionChange(lid, step, "grow", before, float(new.sum()) * voxel,
                                        d, round(blocked, 3)))
        elif kind == "shrink":
            new = shrink(lesion, d, spacing)
            if not new.any():  # never erode to nothing: that would be "vanish"
                new = lesion
            out[lesion & ~new] = 0
            changes.append(LesionChange(lid, step, "shrink", before, float(new.sum()) * voxel,
                                        -d))
        else:
            changes.append(LesionChange(lid, step, "stable", before, before))
    # new lesions, away from every lesion
    n_new = int(rng.integers(cfg.n_new[0], cfg.n_new[1] + 1))
    free = allowed & ~_others_blocked(out, -1, cfg.gap_voxels + 1)
    if plan is not None and (plan.owner > 0).any():  # keep future rims free of new lesions
        free &= ~binary_dilation(plan.owner > 0, STRUCT_26, iterations=cfg.gap_voxels + 1)
    next_id = (max(ids) if ids else 0) + 1
    sources: dict[int, tuple[tuple[slice, ...], Any]] = {}
    for _ in range(n_new):
        payload = None
        if shape_source is None:
            lo, hi = np.log(cfg.new_volume_mm3[0]), np.log(cfg.new_volume_mm3[1])
            vol = float(np.exp(rng.uniform(lo, hi)))  # log-uniform: many small, few large
            blob = random_blob(vol, spacing, rng)
        else:
            blob, payload = shape_source(rng)
        sl = place_blob(blob, free, rng)
        if sl is None:
            continue
        region = out[sl]
        region[blob] = next_id
        free[sl] &= ~binary_dilation(blob, STRUCT_26, iterations=cfg.gap_voxels + 1)
        changes.append(LesionChange(next_id, step, "new", 0.0, float(blob.sum()) * voxel,
                                    donor=getattr(payload, "donor", "")))
        if payload is not None:
            sources[next_id] = (sl, payload)
        next_id += 1
    before_any, after_any = labels > 0, out > 0
    to_lesion = after_any & ~before_any
    fraction = owner = None
    if plan is not None:
        to_lesion &= plan.owner == 0  # rims are blended from `fraction` instead
        fraction, owner = plan.fractions[step - 1], plan.owner
    return EvolutionStep(out, to_lesion, before_any & ~after_any, changes, sources, fraction,
                         owner)


def evolve_sequence(baseline: np.ndarray, allowed: np.ndarray, spacing: tuple[float, ...],
                    n_steps: int, rng: np.random.Generator,
                    cfg: EvolutionConfig | None = None,
                    shape_source: ShapeSource | None = None) -> list[EvolutionStep]:
    """Evolve a baseline lesion map over `n_steps` follow-ups.

    Each baseline lesion gets one kind and one constant rate for the whole sequence, so a
    "grow" lesion expands concentrically and at a constant rate over >= 3 time points, which
    is the full SEL criterion (and SEL-like for a single step). New lesions appear at each
    step and stay stable afterwards.
    """
    cfg = cfg or EvolutionConfig()
    labels = components(baseline > 0) if baseline.dtype == bool else baseline.astype(np.int32)
    kinds = assign_kinds(labels, spacing, cfg, rng)
    pv = cfg.growth == "pv"
    rates = {lid: float(rng.uniform(*(
        (cfg.grow_pct if pv else cfg.grow_mm) if k == "grow" else cfg.shrink_mm)))
        for lid, k in kinds.items() if k in ("grow", "shrink")}
    plan = plan_pv_growth(labels, allowed, spacing, kinds, rates, n_steps, cfg) if pv else None
    steps = []
    for s in range(1, n_steps + 1):
        step = evolve_step(labels, allowed, spacing, kinds, rates, s, cfg, rng, shape_source,
                           plan)
        steps.append(step)
        labels = step.labels
    return steps
