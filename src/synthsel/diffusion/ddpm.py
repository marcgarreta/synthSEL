"""Conditional denoising diffusion for mask-guided 3D inpainting of lesions (MONAI-based).

Task (one model for both directions of change, as in MSRepaint, but in 3D patches and with a
lesion-focused objective, as in LeFusion):

    inputs   known image with the region R blanked, the region mask R, the lesion mask L
             (the voxels of R that must look like lesion; R \\ L must look like healthy tissue),
             and one availability map per contrast
    target   the image inside R

- Growth of a lesion: R = grown rim, L = R.
- New lesion: R = lesion plus a thin margin, L = lesion.
- Shrinkage / lesion filling: R = eroded rim, L = empty.

**Contrast dropout** ("FLAIR and/or T1"): during training one contrast is hidden at random
(input zeroed, availability map 0, excluded from the loss), so at inference the model works with
FLAIR + T1 or with either contrast alone.

Building blocks are MONAI's (`DiffusionModelUNet`, `DDPMScheduler`, `DDIMScheduler`):
v-prediction with a cosine schedule. Sampling is DDIM; voxels outside R are replaced at every
step by the known image noised to that level (RePaint-style composition), and the final output
keeps the voxels outside R exactly.
"""

from __future__ import annotations

import torch
from monai.networks.nets import DiffusionModelUNet
from monai.networks.schedulers import DDIMScheduler, DDPMScheduler
from torch import nn

SCHEDULE = {"schedule": "cosine", "prediction_type": "v_prediction", "clip_sample": False}


def n_cond(contrasts: int) -> int:
    """Conditioning channels: masked image (C), R, L, availability maps (C)."""
    return 2 * contrasts + 2


class InpaintDiffusion(nn.Module):
    """Wraps a denoiser `net(x, t)` whose input is [x_t, conditioning] (channels)."""

    def __init__(self, net: nn.Module, contrasts: int, timesteps: int = 1000,
                 outside_weight: float = 0.1, p_drop: float = 0.3, min_snr: float | None = None,
                 n_prior: int = 0):
        super().__init__()
        self.net, self.C, self.T = net, contrasts, timesteps
        # extra conditioning channels appended last, e.g. the previous visit's image and lesion
        # mask (temporal conditioning); 0 = the original model
        self.n_prior = n_prior
        self.outside_weight, self.p_drop = outside_weight, p_drop
        self.min_snr = min_snr  # gamma of Min-SNR weighting (Hang et al., 2023); None = off
        self.scheduler = DDPMScheduler(num_train_timesteps=timesteps, **SCHEDULE)

    def timestep_weight(self, t: torch.Tensor) -> torch.Tensor:
        """Per-sample loss weight. Min-SNR-gamma for v-prediction: min(SNR, gamma) / (SNR + 1),
        which stops the many easy low-noise timesteps from dominating the gradient; 1 if off."""
        if not self.min_snr:
            return torch.ones(t.shape, device=t.device)
        acp = self.scheduler.alphas_cumprod.to(t.device)[t]
        snr = acp / (1 - acp)
        return torch.clamp(snr, max=self.min_snr) / (snr + 1)

    # --- conditioning -------------------------------------------------------------------
    def condition(self, image: torch.Tensor, region: torch.Tensor, lesion: torch.Tensor,
                  available: torch.Tensor, prior: torch.Tensor | None = None) -> torch.Tensor:
        """[image with R blanked and missing contrasts zeroed, R, L, availability maps
        (, prior channels)].

        R and L are (B, 1, ...) in {0, 1}; `available` is (B, C) in {0, 1}; `prior` is
        (B, n_prior, ...), zeros if not given (also the "no previous visit" input).
        """
        av = available[:, :, None, None, None].to(image.dtype)
        maps = av.expand(-1, -1, *image.shape[2:])
        parts = [image * (1 - region) * av, region, lesion, maps]
        if self.n_prior:
            if prior is None:
                prior = image.new_zeros((image.shape[0], self.n_prior, *image.shape[2:]))
            parts.append(prior.to(image.dtype))
        return torch.cat(parts, dim=1)

    def random_available(self, b: int, device: torch.device,
                         present: torch.Tensor | None = None) -> torch.Tensor:
        """All contrasts, except with probability `p_drop` one random contrast is hidden.

        `present` (B, C) marks the contrasts the scan has (e.g. LEMON: FLAIR only); missing ones
        are never available, and dropout never hides the last contrast a sample has left.
        """
        av = torch.ones(b, self.C, device=device)
        if self.C > 1 and self.p_drop > 0:
            drop = torch.rand(b, device=device) < self.p_drop
            which = torch.randint(0, self.C, (b,), device=device)
            av[drop, which[drop]] = 0
        if present is not None:
            present = present.to(device=device, dtype=av.dtype)
            av = av * present
            empty = av.sum(1) == 0
            av[empty] = present[empty]
        return av

    # --- training -----------------------------------------------------------------------
    def loss(self, x0: torch.Tensor, region: torch.Tensor, lesion: torch.Tensor,
             loss_mask: torch.Tensor | None = None,
             available: torch.Tensor | None = None,
             present: torch.Tensor | None = None,
             prior: torch.Tensor | None = None) -> torch.Tensor:
        """v-prediction MSE, weighted 1 inside R and `outside_weight` elsewhere, on the
        available contrasts only. `loss_mask` (B, 1, ...) excludes voxels (e.g. background).
        `present` (B, C): contrasts the scans have (default: all); missing ones get no input
        and no loss. With `min_snr`, each sample is also weighted by `timestep_weight`."""
        b = x0.shape[0]
        if available is None:
            available = (self.random_available(b, x0.device, present) if self.training
                         else (torch.ones(b, self.C, device=x0.device) if present is None
                               else present.to(device=x0.device, dtype=x0.dtype)))
        t = torch.randint(0, self.T, (b,), device=x0.device).long()
        noise = torch.randn_like(x0)
        xt = self.scheduler.add_noise(x0, noise, t)
        v = self.scheduler.get_velocity(x0, noise, t)
        pred = self.net(torch.cat([xt, self.condition(x0, region, lesion, available, prior)], 1),
                        t)
        w = region + self.outside_weight * (1 - region)
        if loss_mask is not None:
            w = w * loss_mask
        w = w * available[:, :, None, None, None]  # (B, C, ...)
        err = w * (pred - v) ** 2
        if self.min_snr:  # per-sample weight; normalisation unchanged, so off = identical
            err = err * self.timestep_weight(t).to(err.dtype)[:, None, None, None, None]
        return err.sum() / (w.sum() + 1e-8)

    # --- sampling -----------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, image: torch.Tensor, region: torch.Tensor, lesion: torch.Tensor,
               available: torch.Tensor | None = None, steps: int = 100, eta: float = 0.0,
               compose_every_step: bool = True, resample: int = 1,
               generator: torch.Generator | None = None,
               prior: torch.Tensor | None = None) -> torch.Tensor:
        """Inpaint R in `image` (B, C, ...). Voxels outside R are returned unchanged.

        `available` (B, C) marks the contrasts given as input (default: all). Missing contrasts
        are still generated inside R, but without that contrast as context.

        `resample` > 1 adds RePaint resampling (Lugmayr et al., 2022), as used by MSRepaint: after
        each step and composition, the sample is noised back to the current level and the step
        is repeated, `resample` times in all, so the generated region can adapt to the composed
        context. 1 (default) is plain composition; sampling time grows `resample`-fold.
        """
        b = image.shape[0]
        if available is None:
            available = torch.ones(b, self.C, device=image.device)
        sched = DDIMScheduler(num_train_timesteps=self.T, **SCHEDULE)
        sched.set_timesteps(steps, device=image.device)
        acp = sched.alphas_cumprod.to(image.device)
        cond = self.condition(image, region, lesion, available, prior)
        x = torch.randn(image.shape, device=image.device, generator=generator)
        ts = list(sched.timesteps)
        for i, t in enumerate(ts):
            tb = torch.full((b,), int(t), device=image.device, dtype=torch.long)
            last = i == len(ts) - 1
            for u in range(1 if last else max(1, resample)):
                if u > 0:  # back from the next noise level to t: q(x_t | x_next)
                    ratio = acp[int(t)] / acp[int(ts[i + 1])]
                    noise = torch.randn(image.shape, device=image.device, generator=generator)
                    x = ratio.sqrt() * x + (1 - ratio).sqrt() * noise
                v = self.net(torch.cat([x, cond], 1), tb)
                x, _ = sched.step(v, int(t), x, eta=eta, generator=generator)
                if compose_every_step and not last:  # known context at the next noise level
                    tn = torch.full((b,), int(ts[i + 1]), device=image.device, dtype=torch.long)
                    noise = torch.randn(image.shape, device=image.device, generator=generator)
                    x = region * x + (1 - region) * sched.add_noise(image, noise, tn)
        return region * x + (1 - region) * image


def build_model(contrasts: int = 2, channels: tuple[int, ...] = (64, 128, 256, 256),
                attention: tuple[bool, ...] = (False, False, False, True),
                num_res_blocks: int = 2, timesteps: int = 1000, p_drop: float = 0.3,
                norm_groups: int = 32, head_channels: int = 32,
                min_snr: float | None = None, prior_channels: int = 0) -> InpaintDiffusion:
    """MONAI 3D diffusion U-Net; input = noisy image + conditioning, output = v."""
    net = DiffusionModelUNet(
        spatial_dims=3, in_channels=contrasts + n_cond(contrasts) + prior_channels,
        out_channels=contrasts,
        channels=tuple(channels), attention_levels=tuple(attention),
        num_res_blocks=num_res_blocks, norm_num_groups=norm_groups,
        num_head_channels=head_channels, use_flash_attention=torch.cuda.is_available())
    return InpaintDiffusion(net, contrasts, timesteps, p_drop=p_drop, min_snr=min_snr,
                            n_prior=prior_channels)


def build_from_config(m: dict) -> InpaintDiffusion:
    """`build_model` from the `model:` section of configs/inpaint3d.yaml."""
    return build_model(contrasts=m["contrasts"], channels=tuple(m["channels"]),
                       attention=tuple(m["attention"]), num_res_blocks=m["num_res_blocks"],
                       timesteps=m["timesteps"], p_drop=m.get("p_drop", 0.3),
                       norm_groups=m.get("norm_groups", 32),
                       head_channels=m.get("head_channels", 32),
                       min_snr=m.get("min_snr"), prior_channels=m.get("prior_channels", 0))


def expand_input_channels(state: dict, n_new: int, key: str = "net.conv_in.conv.weight"
                          ) -> dict:
    """Copy of a state dict whose first convolution takes `n_new` more input channels, with
    zero weights for them: the expanded network computes exactly what the original did until
    training moves those weights (used to add temporal conditioning to a trained model)."""
    out = dict(state)
    w = state[key]
    extra = torch.zeros((w.shape[0], n_new, *w.shape[2:]), dtype=w.dtype, device=w.device)
    out[key] = torch.cat([w, extra], dim=1)
    return out


def ema_update(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters(), strict=True):
            pe.lerp_(pm, 1 - decay)
        for be, bm in zip(ema.buffers(), model.buffers(), strict=True):
            be.copy_(bm)
