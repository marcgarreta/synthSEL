import numpy as np
import pytest

torch = pytest.importorskip("torch")

from synthsel.diffusion.ddpm import build_model  # noqa: E402
from synthsel.diffusion.inpaint import inpaint_regions  # noqa: E402
from synthsel.diffusion.patches import crop  # noqa: E402


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    return build_model(contrasts=2, channels=(8, 16), attention=(False, True), num_res_blocks=1,
                       timesteps=50, norm_groups=8, head_channels=8).eval()


def test_unet_shapes_and_loss_backward(tiny):
    x = torch.randn(2, 2, 16, 16, 16)
    r = torch.zeros(2, 1, 16, 16, 16)
    r[:, :, 6:10, 6:10, 6:10] = 1
    tiny.train()
    loss = tiny.loss(x, r, r, torch.ones_like(r))
    loss.backward()
    assert torch.isfinite(loss)


def test_contrast_dropout_hides_input_and_loss(tiny):
    x = torch.randn(1, 2, 16, 16, 16)
    r = torch.zeros(1, 1, 16, 16, 16)
    av = torch.tensor([[1.0, 0.0]])
    cond = tiny.condition(x, r, r, av)
    assert cond[:, 1].abs().sum() == 0  # T1 input zeroed
    assert cond[:, -2].min() == 1 and cond[:, -1].max() == 0  # availability maps
    tiny.p_drop = 1.0
    drops = tiny.random_available(200, torch.device("cpu"))
    assert (drops.sum(1) == 1).all()  # exactly one contrast hidden, never both


def test_sample_keeps_outside_region(tiny):
    x = torch.randn(1, 2, 16, 16, 16)
    r = torch.zeros(1, 1, 16, 16, 16)
    r[:, :, 4:8, 4:8, 4:8] = 1
    y = tiny.sample(x, r, r, steps=5)
    y1 = tiny.sample(x, r, r, torch.tensor([[1.0, 0.0]]), steps=5)  # FLAIR only
    assert torch.equal(y1[r.expand_as(y1) == 0], x[r.expand_as(x) == 0])
    assert torch.equal(y[r.expand_as(y) == 0], x[r.expand_as(x) == 0])
    assert torch.isfinite(y).all()


def test_resampling_keeps_outside_and_calls_net_more(tiny):
    x = torch.randn(1, 2, 16, 16, 16)
    r = torch.zeros(1, 1, 16, 16, 16)
    r[:, :, 4:8, 4:8, 4:8] = 1
    calls = []
    hook = tiny.net.register_forward_hook(lambda *a: calls.append(1))
    y1 = tiny.sample(x, r, r, steps=5, generator=torch.Generator().manual_seed(0))
    n1 = len(calls)
    y2 = tiny.sample(x, r, r, steps=5, resample=2, generator=torch.Generator().manual_seed(0))
    hook.remove()
    assert n1 == 5 and len(calls) - n1 == 9  # every step twice except the last
    assert torch.equal(y2[r.expand_as(y2) == 0], x[r.expand_as(x) == 0])
    assert torch.isfinite(y2).all() and not torch.equal(y1, y2)


def test_crop_pads_at_edges():
    a = np.arange(5 * 5 * 5).reshape(5, 5, 5)
    c = crop(a, np.array([0, 0, 0]), 4)
    assert c.shape == (4, 4, 4) and c[0, 0, 0] == 0 and c[2, 2, 2] == a[0, 0, 0]


def test_inpaint_regions_only_touches_region(tiny):
    img = np.random.default_rng(0).normal(size=(2, 30, 30, 30)).astype(np.float32)
    region = np.zeros((30, 30, 30), bool)
    region[3:6, 3:6, 3:6] = True  # near the edge: patch is padded
    region[20:23, 20:23, 20:23] = True
    out = inpaint_regions(tiny, img, region, region, size=16, steps=3, device="cpu")
    assert np.array_equal(out[:, ~region], img[:, ~region])
    assert not np.allclose(out[:, region], img[:, region])


def test_scanner_augment_keeps_brain_and_can_simulate_thick_slices():
    from synthsel.diffusion.patches import scanner_augment

    rng = np.random.default_rng(0)
    img = np.zeros((2, 32, 32, 32), np.float32)
    img[:, 4:28, 4:28, 4:28] = rng.normal(size=(2, 24, 24, 24))
    assert scanner_augment(img, rng, p=0.0) is img  # off: unchanged
    out = scanner_augment(img, np.random.default_rng(1), p=1.0)
    assert out.shape == img.shape and np.isfinite(out).all()
    assert (out[:, img[0] == 0] == 0).all()  # nothing painted outside the brain
    # thick slices only: one axis becomes much smoother than the other two
    thick = scanner_augment(img, np.random.default_rng(2), p=1.0, max_gamma=0.0, max_bias=0.0,
                            thick_p=1.0, blur_p=0.0, noise_p=0.0)
    inner = (slice(None), slice(8, 24), slice(8, 24), slice(8, 24))
    steps = [np.abs(np.diff(thick[inner], axis=a + 1)).mean() for a in range(3)]
    assert min(steps) < 0.5 * sorted(steps)[1]
