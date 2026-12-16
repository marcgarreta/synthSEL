import numpy as np
import pytest

from synthsel.data.imaginem import CHANNELS, resample_pair


def _pair(shape=(43, 50, 47), spacing=(0.86, 0.86, 0.86)):
    rng = np.random.default_rng(0)
    brain = np.zeros(shape, bool)
    brain[5:-5, 5:-5, 5:-5] = True
    vols = {k: np.where(brain, 100 + 10 * rng.standard_normal(shape), 0).astype(np.float32)
            for k in CHANNELS}
    seg = np.zeros(shape, np.float32)
    seg[15:25, 18:28, 16:26] = 1  # 1000 voxels
    seg[30:33, 30:33, 30:33] = 2
    vols["seg"] = seg
    affine = np.diag([-spacing[0], spacing[1], spacing[2], 1.0])
    affine[:3, 3] = (10.0, -20.0, 5.0)
    return vols, affine, spacing


def _world(affine, ijk):
    return affine[:3, :3] @ np.asarray(ijk, float) + affine[:3, 3]


def test_resample_pair_spacing_shape_and_fov():
    vols, affine, spacing = _pair()
    out, a, sp = resample_pair(vols, affine, spacing, 1.0)
    assert out["seg"].shape == (37, 43, 40)  # round(43 * 0.86), ...
    assert sp == pytest.approx((43 * 0.86 / 37, 50 * 0.86 / 43, 47 * 0.86 / 40))
    assert np.allclose(np.abs(np.diag(a)[:3]), sp)
    # the outer edge of the field of view is unchanged: first voxel edge maps to the same point
    old_edge = _world(affine, (-0.5, -0.5, -0.5))
    new_edge = _world(a, (-0.5, -0.5, -0.5))
    assert np.allclose(old_edge, new_edge, atol=1e-6)


def test_resample_pair_keeps_lesion_volume_position_and_labels():
    vols, affine, spacing = _pair()
    out, a, sp = resample_pair(vols, affine, spacing, 1.0)
    v_old = (vols["seg"] == 1).sum() * np.prod(spacing)
    v_new = (out["seg"] == 1).sum() * np.prod(sp)
    assert v_new == pytest.approx(v_old, rel=0.15)
    c_old = _world(affine, np.argwhere(vols["seg"] == 1).mean(0))
    c_new = _world(a, np.argwhere(out["seg"] == 1).mean(0))
    assert np.linalg.norm(c_new - c_old) < 0.5  # mm
    assert set(np.unique(out["seg"])) == {0.0, 1.0, 2.0}


def test_resample_pair_background_stays_zero():
    vols, affine, spacing = _pair()
    out, _, _ = resample_pair(vols, affine, spacing, 1.0)
    for k in CHANNELS:
        assert out[k][0, 0, 0] == 0.0 and out[k][-1, -1, -1] == 0.0
        assert (out[k] != 0).mean() > 0.2
