import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from synthsel.segmentation.newlesion import (  # noqa: E402
    NewLesionPatches,
    build_unet,
    lesion_metrics,
    list_cases,
    load_case,
    postprocess,
    predict,
    rescan_augment,
    subset_by_patient,
    summarise,
    write_case,
    write_scan_case,
)


def ball(shape, centre, r):
    g = np.indices(shape) - np.asarray(centre)[:, None, None, None]
    return np.sqrt((g**2).sum(0)) <= r


@pytest.fixture
def case_dir(tmp_path):
    shape = (40, 40, 40)
    brain = ball(shape, (20, 20, 20), 18)
    t0 = np.where(brain, 0.1, 0.0).astype(np.float32)
    new = ball(shape, (12, 20, 20), 3) | ball(shape, (28, 20, 20), 2)
    t1 = np.where(new, 2.0, t0).astype(np.float32)
    write_case(tmp_path, "MSVIS_001_01", t0, t1, new, (1.0, 1.0, 1.0), "test")
    write_case(tmp_path, "MSVIS_001_02", t0, t0, np.zeros(shape, bool), (1.0, 1.0, 1.0), "test")
    write_case(tmp_path, "MSVIS_002_01", t0, t1, new, (1.0, 1.0, 1.0), "test")
    return tmp_path


def test_case_round_trip_and_centres(case_dir):
    case = load_case(case_dir / "MSVIS_001_01")
    assert case.image.shape == (2, 40, 40, 40) and case.image.dtype == np.float16
    assert len(case.meta["new_lesions"]) == 2
    for c in case.meta["new_lesions"]:  # every stored centre is inside a new lesion
        assert case.label[tuple(c)] == 1
    assert load_case(case_dir / "MSVIS_001_02").meta["new_lesions"] == []


def test_write_case_rejects_mismatched_grids(tmp_path):
    with pytest.raises(ValueError):
        write_case(tmp_path, "x", np.zeros((4, 4, 4)), np.zeros((4, 4, 5)), np.zeros((4, 4, 4)),
                   (1, 1, 1), "test")


def test_subset_keeps_patients_together(case_dir):
    cases = list_cases(case_dir)
    assert subset_by_patient(cases, 1.0) == cases
    half = subset_by_patient(cases, 0.5)
    patients = {c.name.rsplit("_", 1)[0] for c in half}
    assert len(patients) == 1
    assert all(c in half for c in cases if c.name.rsplit("_", 1)[0] in patients)


def test_lesion_metrics_counts():
    gt = np.zeros((30, 30, 30), bool)
    gt[2:5, 2:5, 2:5] = True  # detected
    gt[20:23, 20:23, 20:23] = True  # missed
    pred = np.zeros_like(gt)
    pred[3:6, 3:6, 3:6] = True  # touches the first lesion
    pred[10:12, 10:12, 10:12] = True  # false positive
    m = lesion_metrics(pred, gt)
    assert m["n_gt"] == 2 and m["tp_gt"] == 1 and m["n_pred"] == 2 and m["fp"] == 1
    assert m["lesion_sensitivity"] == 0.5 and m["lesion_precision"] == 0.5
    assert m["lesion_f1"] == pytest.approx(0.5)
    inter = (pred & gt).sum()
    assert m["dice"] == pytest.approx(2 * inter / (pred.sum() + gt.sum()))


def test_lesion_metrics_empty_cases():
    z = np.zeros((8, 8, 8), bool)
    m = lesion_metrics(z, z)
    assert math.isnan(m["dice"]) and math.isnan(m["lesion_f1"])
    p = z.copy()
    p[2, 2, 2] = True
    m = lesion_metrics(p, z)  # nothing to find, one false positive
    assert m["fp"] == 1 and m["lesion_f1"] == 0.0 and m["dice"] == 0.0


def test_lesion_metrics_voxel_and_volume():
    gt = np.zeros((20, 20, 20), bool)
    gt[2:6, 2:6, 2:6] = True  # 64 voxels
    pred = np.zeros_like(gt)
    pred[2:6, 2:6, 2:4] = True  # 32 voxels, all inside gt
    pred[10:12, 10:12, 10:12] = True  # 8 voxels outside
    m = lesion_metrics(pred, gt, spacing=(1.0, 1.0, 2.0))
    assert m["voxel_tpr"] == pytest.approx(32 / 64)
    assert m["voxel_ppv"] == pytest.approx(32 / 40)
    assert m["volume_difference"] == pytest.approx(abs(40 - 64) / 64)
    assert m["gt_volume_mm3"] == 128.0 and m["pred_volume_mm3"] == 80.0


def test_lesion_metrics_min_overlap():
    gt = np.zeros((20, 20, 20), bool)
    gt[2:12, 2:12, 2:12] = True  # 1000 voxels
    pred = np.zeros_like(gt)
    pred[2:4, 2:4, 2:4] = True  # 8 voxels inside: 0.8% of the gt lesion, 100% of itself
    assert lesion_metrics(pred, gt)["tp_gt"] == 1  # any touching voxel
    m = lesion_metrics(pred, gt, min_overlap=0.1)
    assert m["tp_gt"] == 0 and m["lesion_sensitivity"] == 0.0
    assert m["tp_pred"] == 1 and m["fp"] == 0


def test_lesion_metrics_empty_voxel_ratios():
    z = np.zeros((8, 8, 8), bool)
    m = lesion_metrics(z, z)
    assert math.isnan(m["voxel_ppv"]) and math.isnan(m["voxel_tpr"])
    assert math.isnan(m["volume_difference"])


def test_summarise_counts_fp_on_empty_cases():
    rows = [{"dice": 0.5, "fp": 2, "n_gt": 1, "n_pred": 3, "tp_gt": 1, "tp_pred": 1},
            {"dice": float("nan"), "fp": 1, "n_gt": 0, "n_pred": 1, "tp_gt": 0, "tp_pred": 0},
            {"dice": float("nan"), "fp": 0, "n_gt": 0, "n_pred": 0, "tp_gt": 0, "tp_pred": 0}]
    s = summarise(rows)
    assert s["fp_empty_cases"] == 2 and s["fp_empty_mean"] == 0.5 and s["fp_empty_any"] == 0.5
    assert math.isnan(s["voxel_ppv_mean"])  # missing keys in old rows are tolerated


def test_summarise_pools_counts():
    rows = [{"dice": 0.5, "lesion_sensitivity": 1.0, "lesion_precision": 0.5, "lesion_f1": 2 / 3,
             "fp": 1, "n_gt": 1, "n_pred": 2, "tp_gt": 1, "tp_pred": 1},
            {"dice": float("nan"), "lesion_sensitivity": float("nan"),
             "lesion_precision": float("nan"), "lesion_f1": float("nan"), "fp": 0,
             "n_gt": 0, "n_pred": 0, "tp_gt": 0, "tp_pred": 0}]
    s = summarise(rows)
    assert s["dice_mean"] == 0.5  # NaN ignored
    assert s["pooled_sensitivity"] == 1.0 and s["pooled_precision"] == 0.5


def test_postprocess_removes_small_components():
    prob = np.zeros((20, 20, 20), np.float32)
    prob[2:5, 2:5, 2:5] = 0.9
    prob[15, 15, 15] = 0.9
    out = postprocess(prob, 0.5, min_voxels=3)
    assert out[3, 3, 3] and not out[15, 15, 15]


def test_rescan_augment_keeps_label_on_lesion(rng):
    image = np.zeros((2, 24, 24, 24), np.float32)
    brain = ball((24, 24, 24), (12, 12, 12), 10)
    lesion = ball((24, 24, 24), (12, 12, 12), 3)
    image[:] = np.where(brain, 0.1, 0.0)
    image[1][lesion] = 3.0
    for _ in range(5):
        img, lab = rescan_augment(image, lesion, rng)
        # the label still sits on the bright follow-up voxels, whatever the flip and shift
        assert img[1][lab].mean() > 1.5
        assert lab.sum() == pytest.approx(lesion.sum(), rel=0.35)
        assert not np.array_equal(img[0], img[1])  # time points differ beyond the lesion


def test_patches_sample_positives(case_dir):
    ds = NewLesionPatches([case_dir / "MSVIS_001_01"], size=16, samples=20, p_pos=1.0, seed=0)
    pos = [float(ds[i]["label"].sum()) for i in range(10)]
    assert all(p > 0 for p in pos)
    b = ds[0]
    assert b["image"].shape == (2, 16, 16, 16) and b["label"].shape == (1, 16, 16, 16)


def test_unet_trains_and_predicts_whole_volume(case_dir):
    torch.manual_seed(0)
    model = build_unet((4, 4, 8, 8, 16, 4))
    x = torch.randn(2, 2, 32, 32, 32)
    model(x).sum().backward()
    case = load_case(case_dir / "MSVIS_001_01", mmap=False)
    model.eval()
    prob = predict(model, case.image, size=32, overlap=0.25, device="cpu", bf16=False)
    assert prob.shape == case.label.shape
    assert prob.min() >= 0 and prob.max() <= 1
    assert (prob[np.asarray(case.image[0]) == 0] == 0).all()


def test_scan_case_one_channel_samples_trains_and_predicts(tmp_path, rng):
    """Cross-sectional cases: 1-channel FLAIR, all lesions, sampled around every lesion."""
    shape = (40, 40, 40)
    brain = ball(shape, (20, 20, 20), 18)
    lesions = ball(shape, (12, 20, 20), 3) | ball(shape, (28, 20, 20), 2)
    flair = np.where(lesions, 2.0, np.where(brain, 0.1, 0.0)).astype(np.float32)
    write_scan_case(tmp_path, "MSVIS_003_01", flair, lesions, (1.0, 1.0, 1.0), "test")
    case = load_case(tmp_path / "MSVIS_003_01", mmap=False)
    assert case.image.shape == (1, *shape) and len(case.meta["lesion_centres"]) == 2
    ds = NewLesionPatches([tmp_path / "MSVIS_003_01"], size=16, samples=10, p_pos=1.0, seed=0)
    assert all(float(ds[i]["label"].sum()) > 0 for i in range(5))  # centred on lesions
    assert ds[0]["image"].shape == (1, 16, 16, 16)
    img, lab = rescan_augment(case.image.astype(np.float32), case.label > 0, rng)  # no shift
    assert img.shape == (1, *shape) and lab.sum() == (case.label > 0).sum()
    model = build_unet((4, 4, 8, 8, 16, 4), in_channels=1)
    model(torch.randn(1, 1, 32, 32, 32)).sum().backward()
    model.eval()
    prob = predict(model, case.image, size=32, overlap=0.25, device="cpu", bf16=False)
    assert prob.shape == shape
