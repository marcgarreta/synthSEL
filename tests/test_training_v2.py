"""synthSEL v2 training additions: Min-SNR weighting, missing contrasts, transplant regions and
data-source probabilities (docs/plan_drago_2026-12-11.md)."""

import json
from collections import Counter

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from synthsel.data.imaginem import CHANNELS, lesion_index  # noqa: E402
from synthsel.diffusion.ddpm import build_model  # noqa: E402
from synthsel.diffusion.patches import InpaintPatches, source_of  # noqa: E402

N = 56  # toy volume side (voxels)


def _scan(folder, name, lesions: list[tuple[int, int, int, int]], t1: bool = True):
    """A toy cached scan: a sphere of 'white matter' (FLAIR z = 1) with a dark 'ventricle' in
    the middle (z = -2) and cubic lesions (z = 3) at the given (x, y, z, half-side)."""
    g = np.indices((N, N, N)) - (N - 1) / 2
    r = np.sqrt((g**2).sum(0))
    brain = r < N / 2 - 2
    flair = np.where(brain, 1.0, 0.0)
    flair[r < 5] = -2.0
    seg = np.zeros((N, N, N), np.uint8)
    for x, y, z, h in lesions:
        seg[x - h:x + h + 1, y - h:y + h + 1, z - h:z + h + 1] = 1
    flair[seg > 0] = 3.0
    t1v = np.where(brain, 0.5, 0.0) if t1 else np.zeros_like(flair)
    image = np.stack([flair, t1v, flair, t1v]).astype(np.float16)
    out = folder / name
    out.mkdir()
    np.save(out / "image.npy", image)
    np.save(out / "seg.npy", seg)
    stats = {k: {"mean": 0.0, "std": 1.0} for k in CHANNELS}
    if not t1:
        stats["t1_baseline"] = stats["t1_followup"] = None
    meta = {"pair": name, "spacing": [1.0, 1.0, 1.0], "shape": [N, N, N], "zscore": stats,
            "lesions": {tp: lesion_index(seg > 0) for tp in ("baseline", "followup")}}
    (out / "meta.json").write_text(json.dumps(meta))


@pytest.fixture
def cache(tmp_path):
    _scan(tmp_path, "FIS_001_01", [(18, 28, 28, 2), (38, 28, 20, 3)])
    _scan(tmp_path, "FIS_002_01", [(28, 16, 30, 2), (30, 40, 26, 2)])
    _scan(tmp_path, "LEMON_001", [], t1=False)
    return tmp_path


def test_min_snr_weight_off_is_one_and_on_is_bounded():
    torch.manual_seed(0)
    m = build_model(contrasts=2, channels=(8, 16), attention=(False, True), num_res_blocks=1,
                    timesteps=50, norm_groups=8, head_channels=8)
    t = torch.arange(50)
    assert torch.equal(m.timestep_weight(t), torch.ones(50))
    m.min_snr = 5.0
    w = m.timestep_weight(t)
    acp = m.scheduler.alphas_cumprod[t]
    snr = acp / (1 - acp)
    assert torch.allclose(w, torch.clamp(snr, max=5.0) / (snr + 1))
    assert (w > 0).all() and (w <= 1).all()
    assert w[0] < 0.5  # the least noisy step (very high SNR) is strongly down-weighted


def test_missing_contrast_is_never_available_and_gets_no_loss():
    torch.manual_seed(0)
    m = build_model(contrasts=2, channels=(8, 16), attention=(False, True), num_res_blocks=1,
                    timesteps=50, norm_groups=8, head_channels=8)
    m.p_drop = 1.0  # dropout would hide FLAIR half of the time
    present = torch.tensor([[1.0, 0.0]]).repeat(300, 1)  # FLAIR-only scans
    av = m.random_available(300, torch.device("cpu"), present)
    assert (av[:, 1] == 0).all() and (av[:, 0] == 1).all()  # never both hidden
    # no loss on the missing contrast: changing it does not change the loss
    x = torch.randn(1, 2, 16, 16, 16)
    r = torch.zeros(1, 1, 16, 16, 16)
    r[..., 6:10, 6:10, 6:10] = 1
    p1 = present[:1]
    m.eval()
    torch.manual_seed(1)
    a = m.loss(x, r, torch.zeros_like(r), present=p1)
    x2 = x.clone()
    x2[:, 1] = 100.0
    torch.manual_seed(1)
    b = m.loss(x2, r, torch.zeros_like(r), present=p1)
    assert torch.isclose(a, b)


def test_transplant_region_is_lesion_free_tissue_with_empty_lesion_mask(cache):
    names = ["FIS_001_01", "FIS_002_01", "LEMON_001"]
    ds = InpaintPatches(str(cache), names, size=32, kind_p={"transplant": 1.0}, seed=0,
                        transplant={"jitter": 1.0})
    for i in range(30):
        b = ds[i]
        assert b["region"].sum() > 0
        assert b["lesion"].sum() == 0  # filling: no lesion asked for
        assert (b["region"] * b["lesions"]).sum() == 0  # never on a lesion of the scan
        flair = b["image"][0][b["region"][0] > 0]
        assert (flair < -1.0).float().mean() <= 0.25  # not in the 'ventricle'
        assert (flair != 0).all()  # inside the brain


def test_healthy_scans_only_give_lesion_free_kinds_and_flag_missing_t1(cache):
    # only LEMON is drawn (ImaginEM has probability 0), but ImaginEM still gives donors
    ds = InpaintPatches(str(cache), ["LEMON_001", "FIS_001_01"], size=32,
                        kind_p={"lesion": 0.5, "healthy": 0.25, "transplant": 0.25}, seed=0,
                        source_p={"LEMON": 1.0, "IMAGINEM": 0.0})
    for i in range(20):
        b = ds[i]
        assert b["lesion"].sum() == 0
        assert b["present"].tolist() == [1.0, 0.0]


def test_source_probabilities(cache):
    names = ["FIS_001_01", "FIS_002_01", "LEMON_001"]
    assert source_of("FIS_001_01") == source_of("TTO_002_01") == "IMAGINEM"
    assert source_of("MSL_P1_T1") == "MSL"
    with pytest.raises(ValueError, match="LEMON"):
        InpaintPatches(str(cache), names, size=32, source_p={"IMAGINEM": 1.0})
    ds = InpaintPatches(str(cache), names, size=32, seed=0,
                        source_p={"IMAGINEM": 0.2, "LEMON": 0.8})
    rng = np.random.default_rng(0)
    counts = Counter(source_of(ds._pick_pair(rng)) for _ in range(2000))
    assert abs(counts["LEMON"] / 2000 - 0.8) < 0.05


def test_failed_draws_do_not_change_the_source_mix(cache):
    """Scans whose draws fail more often (lesion kinds) must not be under-sampled: a failed
    draw is retried on the same scan, so patch shares follow source_p."""
    names = ["FIS_001_01", "FIS_002_01", "LEMON_001"]
    ds = InpaintPatches(str(cache), names, size=32, seed=0,
                        source_p={"IMAGINEM": 0.5, "LEMON": 0.5})
    rng = np.random.default_rng(1)

    def flaky(rng_, name):  # ImaginEM draws fail 80 % of the time, LEMON never
        if source_of(name) == "IMAGINEM" and rng.uniform() < 0.8:
            return None
        return {"source": source_of(name)}

    ds._try = flaky
    counts = Counter(ds[i]["source"] for i in range(2000))
    assert abs(counts["LEMON"] / 2000 - 0.5) < 0.04


# --- random regions and configurable shells ----------------------------------------------

def test_random_region_lies_near_a_lesion_and_l_is_its_lesion_voxels(cache):
    from scipy.ndimage import binary_dilation

    ds = InpaintPatches(str(cache), ["FIS_001_01", "FIS_002_01"], size=32,
                        kind_p={"random": 1.0}, seed=0)
    for i in range(40):
        b = ds[i]
        region, lesion = b["region"][0] > 0, b["lesion"][0] > 0
        lesions, brain = b["lesions"][0] > 0, b["brain"][0] > 0
        assert region.sum() >= 4
        assert not (region & ~brain).any()
        assert torch.equal(lesion, region & lesions)  # L = the lesion voxels inside R
        near = binary_dilation(lesions.numpy(), iterations=ds.rnd["reach"] + 2)
        assert (region.numpy() & near).any()  # centred within `reach` of a lesion border


def test_random_regions_give_every_layout(cache):
    """L empty (tissue against a lesion), partial (a lesion cut by R) and full all occur."""
    ds = InpaintPatches(str(cache), ["FIS_001_01", "FIS_002_01"], size=32,
                        kind_p={"random": 1.0}, seed=0)
    layouts = Counter()
    for i in range(150):
        b = ds[i]
        frac = float(b["lesion"].sum() / b["region"].sum())
        layouts["empty" if frac == 0 else "full" if frac == 1 else "partial"] += 1
    assert all(layouts[k] > 0 for k in ("empty", "partial", "full")), layouts


def test_random_is_a_lesion_kind_so_healthy_scans_fall_back(cache):
    ds = InpaintPatches(str(cache), ["LEMON_001"], size=32,
                        kind_p={"random": 0.5, "healthy": 0.5}, seed=0)
    for i in range(10):
        assert ds[i]["lesion"].sum() == 0


def test_rim_depth_and_margin_are_configurable(cache):
    def regions(depth, margin_p):
        ds = InpaintPatches(str(cache), ["FIS_001_01", "FIS_002_01"], size=32,
                            kind_p={"rim": 1.0}, seed=0,
                            rim={"depth": [depth, depth], "margin_p": margin_p})
        return [ds[i] for i in range(20)]

    thin, thick = regions(1.0, 0.0), regions(2.0, 0.0)
    for b in thin + thick:  # no margin: the shell is all lesion, L = R
        assert torch.equal(b["lesion"], b["region"])
    mean = lambda bs: np.mean([float(b["region"].sum()) for b in bs])  # noqa: E731
    assert mean(thick) > mean(thin)
    with_margin = regions(1.0, 1.0)
    assert all(b["region"].sum() > b["lesion"].sum() for b in with_margin)


def test_deep_shells_are_thicker_and_keep_a_core(cache):
    def regions(rim):
        ds = InpaintPatches(str(cache), ["FIS_001_01", "FIS_002_01"], size=32,
                            kind_p={"rim": 1.0}, seed=0, rim={"margin_p": 0.0, **rim})
        return [ds[i] for i in range(30)]

    usual, deep = regions({}), regions({"big_p": 1.0})
    mean = lambda bs: np.mean([float(b["region"].sum()) for b in bs])  # noqa: E731
    assert mean(deep) > mean(usual)
    for b in deep:  # the shell is lesion (L = R) and part of the lesion is left as a core
        assert torch.equal(b["lesion"], b["region"])
        assert ((b["lesions"] > 0) & (b["region"] == 0)).any()


def test_evaluation_summary_splits_random_regions_by_layout():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts" / "evaluation" / "evaluate_inpainting.py"
    spec = importlib.util.spec_from_file_location("evaluate_inpainting", path)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    rows = [{"kind": "random", "item": i, "method": "diffusion", "voxels": 10,
             "lesion_frac": f, "mae_c0": float(i)} for i, f in enumerate([0.0, 0.0, 0.5, 1.0])]
    s = ev.summarise(rows)
    assert s["random_empty/diffusion"]["mae_c0"]["n"] == 2
    assert s["random_partial/diffusion"]["mae_c0"]["median"] == 2.0
    assert s["random_full/diffusion"]["mae_c0"]["n"] == 1
    assert s["random/diffusion"]["mae_c0"]["n"] == 4
