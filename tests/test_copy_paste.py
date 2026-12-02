import numpy as np
import pytest

from synthsel.synthesis import copy_paste as cp


def ball(shape, center, radius):
    grid = np.indices(shape)
    return ((grid - np.array(center)[:, None, None, None]) ** 2).sum(axis=0) <= radius**2


def test_zscore_inside_brain(phantom, rng):
    image, brain, _ = phantom
    noisy = image + rng.normal(0, 0.1, image.shape).astype(np.float32)
    z, mean, std = cp.zscore(noisy, brain)
    assert abs(z[brain].mean()) < 1e-5 and abs(z[brain].std() - 1) < 1e-5
    assert (z[~brain] == 0).all()
    assert std > 0 and mean == pytest.approx(noisy[brain].mean(), rel=1e-5)


def test_carve_weight_profile():
    lesion = ball((21, 21, 21), (10, 10, 10), 3)
    w = cp.carve_weight(lesion, margin_mm=2.0, spacing=(1.0, 1.0, 1.0))
    assert (w[lesion] == 1).all()
    assert w[10, 10, 14] == pytest.approx(0.5)  # 1 mm outside the lesion edge
    assert w[10, 10, 15] == 0  # at the margin
    assert ((w > 0) & (w < 1) & lesion).sum() == 0


def test_paste_keeps_contrast_and_blends():
    shape = (21, 21, 21)
    lesion = ball(shape, (10, 10, 10), 3)
    recipient = np.full(shape, 0.0, np.float32)
    donor = np.where(lesion, 3.0, 1.0).astype(np.float32)  # donor tissue 1 brighter overall
    w = cp.carve_weight(lesion, 2.0, (1.0, 1.0, 1.0))
    out, shift = cp.paste(recipient, donor, lesion, w)
    assert shift == pytest.approx(-1.0)  # donor background matched to recipient
    assert np.allclose(out[lesion], 2.0)  # lesion contrast over tissue kept (3 - 1)
    assert np.allclose(out[w == 0], 0.0)  # untouched outside the margin
    ring = (w > 0) & ~lesion
    assert np.allclose(out[ring], 0.0)  # tissue in the ring already matches: no seam


def test_placement_rules():
    shape = (30, 30, 30)
    brain = ball(shape, (15, 15, 15), 13)
    lesion = ball(shape, (15, 15, 15), 2)
    region = ball(shape, (15, 15, 15), 4)
    none = np.zeros(shape, bool)
    assert cp.placement_ok(lesion, region, brain, none, none)
    assert not cp.placement_ok(lesion, region, brain, ball(shape, (15, 15, 19), 1), none)
    assert not cp.placement_ok(lesion, region, brain, none, lesion)  # all CSF
    edge = ball(shape, (15, 15, 27), 2)
    assert not cp.placement_ok(edge, ball(shape, (15, 15, 27), 4), brain, none, none)


def test_paste_from_donor_respects_limits(rng):
    shape = (40, 40, 40)
    brain = ball(shape, (20, 20, 20), 18)
    donor_mask = (ball(shape, (12, 20, 20), 2) | ball(shape, (28, 20, 20), 2)
                  | ball(shape, (20, 12, 20), 0))  # last one: 1 voxel, below min volume
    comps = cp.components(donor_mask)
    donor = np.where(donor_mask, 4.0, 0.0).astype(np.float32)
    recipient = np.zeros(shape, np.float32)
    none = np.zeros(shape, bool)
    out, pasted, recs = cp.paste_from_donor(recipient, brain, none, none, donor, comps,
                                            (1.0, 1.0, 1.0), "D", n_wanted=5, rng=rng,
                                            min_mm3=10, start_index=3)
    assert len(recs) == 2
    assert sorted(np.unique(pasted)) == [0, 3, 4]
    assert out[pasted > 0].min() > 3.0
    assert all(r.volume_mm3 >= 10 for r in recs)


def test_lesion_contrast_and_filter(rng):
    shape = (30, 30, 30)
    brain = ball(shape, (15, 15, 15), 13)
    bright, faint = ball(shape, (10, 15, 15), 2), ball(shape, (20, 15, 15), 2)
    donor = (brain + np.where(bright, 2.0, 0.0) + np.where(faint, 0.2, 0.0)).astype(np.float32)
    assert cp.lesion_contrast(donor, bright, brain) == pytest.approx(2.0)
    assert cp.lesion_contrast(donor, faint, brain) == pytest.approx(0.2)
    none = np.zeros(shape, bool)
    _, _, recs = cp.paste_from_donor(np.zeros(shape, np.float32), brain, none, none, donor,
                                     cp.components(bright | faint), (1.0, 1.0, 1.0), "D",
                                     n_wanted=5, rng=rng, min_mm3=1, min_contrast=0.5)
    assert len(recs) == 1 and recs[0].donor_contrast == pytest.approx(2.0)


def test_resample_handles_ras_to_lps():
    """A known +3 voxel shift along the first (RAS x) axis is undone exactly."""
    import SimpleITK as sitk

    shape = (20, 20, 20)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    fixed = ball(shape, (10, 10, 10), 4).astype(np.float32)
    moving = np.roll(fixed, 3, axis=0)
    tx = sitk.TranslationTransform(3, (-3.0, 0.0, 0.0))  # RAS +x is LPS -x
    back = cp.resample_to(moving, affine, shape, affine, tx, nearest=True)
    assert np.array_equal(back, fixed)


def test_register_affine_recovers_shift():
    from scipy.ndimage import gaussian_filter

    shape = (48, 48, 48)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    fixed = (ball(shape, (24, 24, 24), 14).astype(np.float32)
             + 2 * ball(shape, (24, 30, 26), 4) + ball(shape, (18, 20, 22), 3))
    fixed = gaussian_filter(fixed, 1.0)
    moving = np.roll(fixed, 3, axis=0)
    tx = cp.register_affine(fixed, affine, moving, affine)
    back = cp.resample_to(moving, affine, shape, affine, tx)
    assert np.abs(back - fixed).mean() < np.abs(moving - fixed).mean() / 4
