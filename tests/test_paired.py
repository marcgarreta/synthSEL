import numpy as np
import pytest

from synthsel.evaluation.paired import paired_metrics, ring


def ball(shape, centre, r):
    g = np.indices(shape) - np.asarray(centre)[:, None, None, None]
    return np.sqrt((g**2).sum(0)) <= r


@pytest.fixture
def scene():
    shape = (30, 30, 30)
    valid = ball(shape, (15, 15, 15), 14)
    region = ball(shape, (15, 15, 15), 3)
    base = np.where(valid, 0.0, 0.0)
    real = base.copy()
    real[region] = 2.0  # the real follow-up has a new lesion of contrast 2
    return base, real, region, valid


def test_ring_is_outside_region(scene):
    _, _, region, _ = scene
    r = ring(region, 1, 3)
    assert r.any() and not (r & region).any()


def test_perfect_rendering(scene):
    base, real, region, valid = scene
    m = paired_metrics(real.copy(), real, base, region, valid)
    assert m["mae"] == 0 and m["contrast_error"] == 0
    assert m["mae_unchanged"] == pytest.approx(2.0)  # rendering nothing misses the lesion
    assert m["contrast_real"] == pytest.approx(2.0)


def test_contrast_is_self_referenced(scene):
    base, real, region, valid = scene
    synth = real + 0.7  # a global offset (other scan scaling) does not change the contrast
    m = paired_metrics(synth, real, base, region, valid)
    assert m["contrast_error"] == pytest.approx(0.0)
    assert m["mae"] == pytest.approx(0.7)


def test_too_faint_lesion_has_negative_contrast_error(scene):
    base, real, region, valid = scene
    synth = base.copy()
    synth[region] = 1.0
    m = paired_metrics(synth, real, base, region, valid)
    assert m["contrast_error"] == pytest.approx(-1.0)


def test_floor_measures_scan_difference_outside_region(scene, rng):
    base, real, region, valid = scene
    real = real + np.where(valid, rng.normal(0, 0.3, real.shape), 0)
    m = paired_metrics(real, real, base, region, valid)
    assert 0.15 < m["mae_floor"] < 0.35  # E|N(0, 0.3)| ~ 0.24


def test_exclude_keeps_other_lesions_out_of_the_reference(scene):
    base, real, region, valid = scene
    other = ring(region, 1, 3)
    real2 = real.copy()
    real2[other] = 5.0  # a bright neighbour would distort the reference
    m_bad = paired_metrics(real2, real2, base, region, valid)
    m_ok = paired_metrics(real2, real2, base, region, valid, exclude=other)
    assert m_ok["contrast_real"] != m_bad["contrast_real"]


def test_empty_region_raises(scene):
    base, real, region, valid = scene
    with pytest.raises(ValueError):
        paired_metrics(real, real, base, np.zeros_like(region), valid)
