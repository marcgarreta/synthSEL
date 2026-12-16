import numpy as np
import pytest

from synthsel.data.imaginem import patient_of, split_by_patient
from synthsel.dynamics.evolution import (
    EvolutionConfig,
    components,
    evolve_sequence,
    grow,
    random_blob,
    shrink,
)
from synthsel.dynamics.render import render_step
from synthsel.evaluation.longitudinal import change_agreement, detection_table

SPACING = (1.0, 1.0, 1.0)


def ball(shape, centre, r):
    g = np.indices(shape) - np.asarray(centre)[:, None, None, None]
    return np.sqrt((g**2).sum(0)) <= r


def test_grow_is_concentric_and_exact():
    lesion = ball((40, 40, 40), (20, 20, 20), 4)
    out = grow(lesion, 2.0, SPACING, np.ones_like(lesion))
    assert (out & lesion).sum() == lesion.sum()  # never loses voxels
    assert out.sum() > lesion.sum()
    # every new voxel is within 2 mm of the old lesion
    from scipy.ndimage import distance_transform_edt
    d = distance_transform_edt(~lesion)
    assert d[out & ~lesion].max() <= 2.0 + 1e-6


def test_grow_respects_allowed_and_anisotropy():
    lesion = ball((40, 40, 40), (20, 20, 20), 3)
    allowed = np.ones_like(lesion)
    allowed[:, :, 22:] = False
    out = grow(lesion, 3.0, SPACING, allowed)
    assert not (out & ~lesion & ~allowed).any()
    aniso = grow(lesion, 3.0, (1.0, 1.0, 3.0), np.ones_like(lesion))
    zext = np.argwhere(aniso)[:, 2]
    xext = np.argwhere(aniso)[:, 0]
    assert np.ptp(zext) < np.ptp(xext)  # 3 mm voxels along z grow fewer voxels


def test_shrink_is_inside():
    lesion = ball((30, 30, 30), (15, 15, 15), 6)
    out = shrink(lesion, 2.0, SPACING)
    assert out.sum() < lesion.sum() and not (out & ~lesion).any()


def test_random_blob_volume(rng):
    blob = random_blob(200.0, SPACING, rng)
    assert abs(blob.sum() - 200) <= 20
    assert components(blob).max() == 1


@pytest.fixture
def scene():
    shape = (48, 48, 48)
    brain = ball(shape, (24, 24, 24), 22)
    lesions = (ball(shape, (16, 24, 24), 3) | ball(shape, (32, 24, 24), 4)
               | ball(shape, (24, 14, 24), 2))
    return brain, components(lesions)


def test_evolution_known_change_is_exact(scene, rng):
    brain, base = scene
    cfg = EvolutionConfig(p_grow=1.0, p_shrink=0.0, grow_mm=(1.0, 1.0), n_new=(2, 2),
                          new_volume_mm3=(20, 60), min_volume_mm3=1)
    steps = evolve_sequence(base, brain, SPACING, 3, rng, cfg)
    assert len(steps) == 3
    prev = base
    for st in steps:
        for c in st.changes:
            vol_after = float((st.labels == c.lesion).sum())
            assert vol_after == pytest.approx(c.volume_after_mm3)
            if c.kind != "new":
                assert float((prev == c.lesion).sum()) == pytest.approx(c.volume_before_mm3)
        # change voxels are exactly the mask difference
        assert np.array_equal(st.to_lesion, (st.labels > 0) & ~(prev > 0))
        assert np.array_equal(st.to_healthy, (prev > 0) & ~(st.labels > 0))
        # lesions keep their identity: growing lesions contain their previous self
        for lid in np.unique(prev[prev > 0]):
            assert ((prev == lid) <= (st.labels == lid)).all()
        prev = st.labels
    # SEL criterion: monotonic growth over 3 steps for growing lesions
    grows = [c for st in steps for c in st.changes if c.kind == "grow" and c.lesion == 1]
    vols = [c.volume_after_mm3 for c in grows]
    assert vols == sorted(vols) and vols[-1] > vols[0]


def test_lesions_never_merge(scene, rng):
    brain, base = scene
    cfg = EvolutionConfig(p_grow=1.0, p_shrink=0.0, grow_mm=(3.0, 3.0), n_new=(0, 0),
                          min_volume_mm3=1)
    steps = evolve_sequence(base, brain, SPACING, 3, rng, cfg)
    final = steps[-1].labels
    assert components(final > 0).max() == len(np.unique(final[final > 0]))


def test_render_keeps_unchanged_voxels(scene, rng):
    brain, base = scene
    image = np.stack([np.where(brain, 0.0, 0) + np.where(base > 0, 2.0, 0),
                      np.where(brain, 0.0, 0) - np.where(base > 0, 1.0, 0)]).astype(np.float32)
    image += rng.normal(0, 0.1, image.shape).astype(np.float32) * brain
    cfg = EvolutionConfig(p_grow=1.0, grow_mm=(1.5, 1.5), n_new=(1, 1), min_volume_mm3=1,
                          new_volume_mm3=(30, 30))
    st = evolve_sequence(base, brain, SPACING, 1, rng, cfg)[0]
    out = render_step(image, base, st, brain, rng)
    from scipy.ndimage import binary_dilation

    from synthsel.synthesis.copy_paste import STRUCT_26
    touched = binary_dilation(st.to_lesion | st.to_healthy, STRUCT_26)  # the smoothed seam
    assert np.allclose(out[:, ~touched & brain], image[:, ~touched & brain])
    # painted rims look like lesion on FLAIR
    assert out[0][st.to_lesion].mean() > 1.0


def test_split_by_patient_has_no_leak():
    pairs = [f"MSVIS_{i:03d}_{j:02d}" for i in range(30) for j in range(1, 4)]
    pairs += [f"TTO_{i:02d}_05" for i in range(10)]
    s = split_by_patient(pairs, seed=1)
    pats = {k: {patient_of(p) for p in v} for k, v in s.items()}
    assert not pats["train"] & pats["test"] and not pats["train"] & pats["val"]
    assert sum(len(v) for v in s.values()) == len(pairs)


def test_agreement_and_detection():
    ins = np.array([10.0, 20.0, 30.0, 0.0])
    a = change_agreement(ins, ins * 1.0)
    assert a["slope"] == pytest.approx(1.0) and a["bias_mm3"] == pytest.approx(0.0)
    d = detection_table(np.array([50, 50, 0, 0]), np.array([50, 0, 0, 0]),
                        np.array([100, 100, 100, 100]))
    assert d["sensitivity"] == 0.5 and d["specificity"] == 1.0


def test_pv_growth_is_exact_subvoxel_and_cumulative(scene, rng):
    brain, base = scene
    cfg = EvolutionConfig(p_grow=1.0, p_shrink=0.0, growth="pv", grow_pct=(0.05, 0.05),
                          n_new=(1, 1), new_volume_mm3=(20, 40), min_volume_mm3=1)
    steps = evolve_sequence(base, brain, SPACING, 3, rng, cfg)
    for lid in np.unique(base[base > 0]):
        v0 = float((base == lid).sum())
        grows = [c for st in steps for c in st.changes if c.lesion == lid and c.kind == "grow"]
        assert len(grows) == 3
        for t, c in enumerate(grows, 1):
            # continuous volume follows V0 (1 + p)^t, and each step starts where the last ended
            assert c.volume_after_mm3 == pytest.approx(v0 * 1.05**t, rel=1e-3)
            assert c.volume_after_mm3 - c.volume_before_mm3 > 0  # sub-voxel growth is inserted
        assert [c.distance_mm for c in grows] == sorted(c.distance_mm for c in grows)
        assert grows[0].distance_mm < 1.0  # 5 % of a small ball is less than one voxel
    # coverage is monotonic over time and lives only outside the baseline lesions
    for a, b in zip(steps, steps[1:], strict=False):
        assert (b.fraction >= a.fraction - 1e-6).all()
    assert not (steps[-1].fraction[base > 0] > 0).any()
    # rims are blended, not painted voxel by voxel, and no new lesion lands on a rim
    for st in steps:
        assert not (st.to_lesion & (st.owner > 0)).any()
        new_ids = [c.lesion for c in st.changes if c.kind == "new"]
        assert not (np.isin(st.labels, new_ids) & (st.owner > 0)).any()
    final = steps[-1].labels
    assert components(final > 0).max() == len(np.unique(final[final > 0]))


def test_pv_growth_rims_do_not_touch(scene, rng):
    brain, base = scene
    cfg = EvolutionConfig(p_grow=1.0, p_shrink=0.0, growth="pv", grow_pct=(0.6, 0.6),
                          n_new=(0, 0), min_volume_mm3=1)
    st = evolve_sequence(base, brain, SPACING, 3, rng, cfg)[-1]
    from scipy.ndimage import binary_dilation

    from synthsel.synthesis.copy_paste import STRUCT_26
    for lid in np.unique(st.owner[st.owner > 0]):
        mine = (st.owner == lid) | (base == lid)
        others = ((st.owner > 0) | (base > 0)) & ~mine
        assert not (binary_dilation(mine, STRUCT_26) & others).any()
