import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from synthsel.evaluation.longitudinal import axis_steps, coherence_metrics


def test_axis_steps_detects_slicewise_painting():
    rng = np.random.default_rng(0)
    real = gaussian_filter(rng.normal(size=(1, 24, 24, 24)), (0, 2, 2, 2))  # smooth tissue
    region = np.zeros((24, 24, 24), bool)
    region[6:18, 6:18, 6:18] = True
    s = axis_steps(real[0], region)
    assert set(s) == {"in_0", "in_1", "in_2", "bd_0", "bd_1", "bd_2"}
    # painting each axial slice (axis 2) independently breaks coherence along axis 2 only
    pred = real.copy()
    for z in range(6, 18):
        pred[0, 6:18, 6:18, z] += rng.normal(scale=0.5)
    m = coherence_metrics(real, pred, region)
    assert m["in_2_c0"] > 2 * m["real_in_2_c0"]
    assert m["in_0_c0"] == pytest.approx(m["real_in_0_c0"])
    assert m["in_1_c0"] == pytest.approx(m["real_in_1_c0"])
    # an exact copy has the same steps as the real image along every axis
    same = coherence_metrics(real, real, region)
    assert all(same[f"{k}_c0"] == same[f"real_{k}_c0"] for k in s)
