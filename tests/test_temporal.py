"""Temporal conditioning: extra input channels start at zero and change nothing."""

import torch

from synthsel.diffusion.ddpm import build_model, expand_input_channels

SMALL = dict(channels=(16, 16, 32), attention=(False, False, True), norm_groups=8,
             head_channels=8)


def test_expanded_model_matches_original_until_trained():
    torch.manual_seed(0)
    base = build_model(**SMALL).eval()
    big = build_model(**SMALL, prior_channels=3).eval()
    big.load_state_dict(expand_input_channels(base.state_dict(), 3))
    x = torch.randn(1, 2, 16, 16, 16)
    region = torch.zeros(1, 1, 16, 16, 16)
    region[..., 4:12, 4:12, 4:12] = 1
    lesion = torch.zeros_like(region)
    av = torch.ones(1, 2)
    t = torch.tensor([500])
    with torch.no_grad():
        ref = base.net(torch.cat([x, base.condition(x, region, lesion, av)], 1), t)
        prior = torch.randn(1, 3, 16, 16, 16)  # any content: its weights are zero
        out = big.net(torch.cat([x, big.condition(x, region, lesion, av, prior)], 1), t)
    assert torch.allclose(ref, out, atol=1e-5)


def test_condition_without_prior_gives_zeros():
    big = build_model(**SMALL, prior_channels=3)
    x = torch.randn(2, 2, 8, 8, 8)
    r = torch.ones(2, 1, 8, 8, 8)
    c = big.condition(x, r, torch.zeros_like(r), torch.ones(2, 2))
    assert c.shape[1] == 6 + 3
    assert torch.count_nonzero(c[:, -3:]) == 0
