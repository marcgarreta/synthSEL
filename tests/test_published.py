import numpy as np
import pytest

from synthsel.dynamics.bank import BankLesion
from synthsel.dynamics.evolution import EvolutionConfig, components, evolve_sequence
from synthsel.dynamics.published import (
    carvemix_new,
    find_fill_lesions,
    niftyseg_fill,
    render_step_published,
)

SPACING = (1.0, 1.0, 1.0)


def ball(shape, centre, r):
    g = np.indices(shape) - np.asarray(centre)[:, None, None, None]
    return np.sqrt((g**2).sum(0)) <= r


def _has_niftyseg() -> bool:
    try:
        find_fill_lesions()
        return True
    except FileNotFoundError:
        return False


needs_niftyseg = pytest.mark.skipif(not _has_niftyseg(), reason="NiftySeg not installed")


@pytest.fixture
def scene(rng):
    shape = (40, 40, 40)
    brain = ball(shape, (20, 20, 20), 18)
    lesion = ball(shape, (20, 20, 20), 4)
    img = np.stack([np.where(brain, 1.0, 0.0) + 3.0 * lesion,
                    np.where(brain, 1.0, 0.0) - 1.0 * lesion]).astype(np.float32)
    img += rng.normal(0, 0.05, img.shape).astype(np.float32) * brain
    return img, brain, lesion


@needs_niftyseg
def test_niftyseg_fill_only_fill_voxels_and_healthy_values(scene):
    img, brain, lesion = scene
    out = niftyseg_fill(img, lesion, brain & ~lesion, SPACING)
    assert np.array_equal(out[:, ~lesion], img[:, ~lesion])
    assert abs(float(out[0][lesion].mean()) - 1.0) < 0.3  # filled like healthy tissue


def test_carvemix_pastes_donor_lesion_only_near_it(scene, rng):
    img, brain, _ = scene
    healthy = img * ~ball(img.shape[1:], (20, 20, 20), 4)
    m = ball((13, 13, 13), (6, 6, 6), 3)
    donor = np.stack([np.where(m, 5.0, 1.0), np.where(m, -2.0, 1.0)]).astype(np.float32)
    item = BankLesion("donor", m, donor, float(m.sum()))
    sl = (slice(14, 27), slice(14, 27), slice(14, 27))
    out = carvemix_new(healthy, sl, item, brain, SPACING, margin_mm=2.0)
    zone = np.zeros(brain.shape, bool)
    zone[sl] = True
    assert np.array_equal(out[:, ~zone], healthy[:, ~zone])
    les = np.zeros(brain.shape, bool)
    les[sl] = m
    assert out[0][les].mean() > 3.0  # donor contrast carried over


@needs_niftyseg
def test_published_renderer_runs_on_shared_masks(rng):
    shape = (40, 40, 40)
    brain = ball(shape, (20, 20, 20), 18)
    base = components(ball(shape, (14, 20, 20), 4) | ball(shape, (27, 20, 20), 4))
    img = np.stack([np.where(brain, 0.0, 0) + 2.0 * (base > 0),
                    np.where(brain, 0.0, 0) - 1.0 * (base > 0)]).astype(np.float32)
    img += rng.normal(0, 0.1, img.shape).astype(np.float32) * brain
    cfg = EvolutionConfig(p_grow=0.5, p_shrink=0.5, n_new=(0, 0), min_volume_mm3=1)
    st = evolve_sequence(base, brain, SPACING, 1, rng, cfg)[0]
    out = render_step_published(img, base, st, brain, SPACING, rng)
    assert np.isfinite(out).all() and out.shape == img.shape
