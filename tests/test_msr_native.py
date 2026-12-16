"""scripts/msrepaint/msr_mni.py --space native: crop/pad to the grid and resampling to 1 mm."""

import importlib.util
from pathlib import Path

import nibabel as nib
import numpy as np

spec = importlib.util.spec_from_file_location(
    "msr_mni", Path(__file__).resolve().parents[1] / "scripts" / "msrepaint" / "msr_mni.py")
msr_mni = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msr_mni)


def test_fit_grid_keeps_world_coordinates():
    vol = np.zeros((250, 250, 200), np.float32)
    brain = np.zeros(vol.shape, bool)
    brain[60:200, 40:220, 30:170] = True
    vol[brain] = 1.0
    vol[100, 100, 100] = 7.0
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    aff[:3, 3] = (-125, -125, -100)
    out, aff2 = msr_mni.fit_grid(vol, aff, brain)
    assert out.shape == msr_mni.GRID
    (i, j, k), = np.argwhere(out == 7.0)
    assert np.allclose(aff2 @ [i, j, k, 1], aff @ [100, 100, 100, 1])
    assert out.sum() == vol.sum()  # nothing of the brain is lost


def test_to_native_resamples_anisotropic(tmp_path):
    shape = (160, 160, 50)
    aff = np.diag([1.2, 1.2, 3.0, 1.0])
    rng = np.random.default_rng(0)
    brain = np.zeros(shape, bool)
    brain[30:130, 25:135, 8:42] = True
    f = np.where(brain, rng.uniform(100, 200, shape), 0).astype(np.float32)
    seg = np.zeros(shape, np.uint8)
    seg[70:80, 70:80, 20:24] = 1
    for n, v in (("f", f), ("t", f * 0.5), ("s", seg)):
        nib.save(nib.Nifti1Image(v, aff), tmp_path / f"{n}.nii.gz")
    msg = msr_mni.to_native("X", tmp_path / "f.nii.gz", tmp_path / "t.nii.gz", None,
                            tmp_path / "s.nii.gz", tmp_path / "out")
    assert "-> 1 mm" in msg
    img = nib.load(tmp_path / "out" / "X" / "X_flair.nii.gz")
    assert img.shape == msr_mni.GRID
    assert np.allclose(img.header.get_zooms()[:3], 1.0)
    s = np.asanyarray(nib.load(tmp_path / "out" / "X" / "X_seg.nii.gz").dataobj)
    vol_mm3 = s.sum()
    assert abs(vol_mm3 - seg.sum() * 1.2 * 1.2 * 3.0) / (seg.sum() * 4.32) < 0.25
