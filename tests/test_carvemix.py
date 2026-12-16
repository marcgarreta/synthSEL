import numpy as np
import pytest

from synthsel.synthesis.carvemix import carvemix, signed_distance


def _cube(n=40, lo=15, hi=25):
    m = np.zeros((n, n, n), np.uint8)
    m[lo:hi, lo:hi, lo:hi] = 1
    return m


def test_signed_distance_sign_convention():
    d = signed_distance(_cube(), (1.0, 1.0, 1.0))
    assert d[20, 20, 20] < 0 and d[0, 0, 0] > 0  # negative inside, positive outside
    assert d.min() == pytest.approx(-5.0)  # centre of a 10-voxel cube: 5 voxels to the edge


def test_carvemix_replaces_inside_the_carved_region_only():
    rng = np.random.default_rng(0)
    a, b = np.zeros((2, 40, 40, 40)), np.ones((2, 40, 40, 40))
    la, lb = np.zeros((40, 40, 40), np.uint8), _cube()
    lams = []
    for _ in range(200):
        img, lab, mask, lam = carvemix(a, b, la, lb, (1.0, 1.0, 1.0), rng)
        assert np.array_equal(img[0] == 1, mask) and np.array_equal(img[1] == 1, mask)
        assert np.array_equal(lab.astype(bool), mask & lb.astype(bool))
        lams.append(lam)
    lams = np.asarray(lams)
    # c > 0: lam in [min/2, 0) (an eroded part of the lesion); c <= 0: lam in [0, -min]
    assert lams.min() >= -2.5 - 1e-9 and lams.max() <= 5.0 + 1e-9
    assert (lams < 0).mean() == pytest.approx(0.5, abs=0.1)


def test_carvemix_needs_a_donor_lesion():
    z = np.zeros((1, 8, 8, 8))
    with pytest.raises(ValueError):
        carvemix(z, z, z[0].astype(np.uint8), z[0].astype(np.uint8), (1, 1, 1),
                 np.random.default_rng(0))


def test_harmonise_matches_scale_and_keeps_region():
    rng = np.random.default_rng(1)
    brain = np.zeros((40, 40, 40), bool)
    brain[5:35, 5:35, 5:35] = True
    a = np.where(brain, rng.normal(500, 50, brain.shape), 0)[None].repeat(2, 0)
    b = np.where(brain, rng.normal(20000, 2000, brain.shape), 0)[None].repeat(2, 0)
    la, lb = np.zeros((40, 40, 40), np.uint8), _cube()
    raw = carvemix(a, b, la, lb, (1.0, 1.0, 1.0), np.random.default_rng(3))
    harm = carvemix(a, b, la, lb, (1.0, 1.0, 1.0), np.random.default_rng(3), harmonise=True)
    assert np.array_equal(raw[2], harm[2]) and np.array_equal(raw[1], harm[1])
    assert raw[3] == harm[3]
    pasted = harm[0][0][harm[2]]
    assert abs(pasted.mean() - 500) < 25  # on the target's scale, not the donor's 20,000
    assert harm[0][0][~brain].max() == 0  # outside the brain stays 0
