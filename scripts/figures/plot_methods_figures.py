"""The two Materials-and-methods figures, from figures/methods_figdata.npz (make_methods_figdata.py)
and figures/pipeline_overview.npz (plot_pipeline.py).

  <out>/diffusion_method.pdf    training and inference of the 3D inpainting model (panels a-d)
  <out>/synthetic_datasets.pdf  synthetic training data: healthy, MS and longitudinal branches

Layout is placed in inches from the top-left corner of each figure, so no element depends on
fractions of an unrelated axis.

    uv run --extra viz python -I scripts/figures/plot_methods_figures.py --out figures
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

RCOL, LCOL, OLD, NEWC = "#e41a1c", "#00b894", "#00bcd4", "#f5c518"
BOX_FC, BOX_EC, INK = "#f3f6fa", "#4a6a8a", "#4a6a8a"
FS, FSS = 6.2, 5.4  # label and small-label font sizes


class Canvas:
    """A figure with elements placed in inches from the top-left corner."""

    def __init__(self, w: float, h: float):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w, h))
        plt.rcParams.update({"font.size": 6.5, "font.family": "DejaVu Sans"})

    def fx(self, x):
        return x / self.w

    def fy(self, y):
        return 1 - y / self.h

    def axes(self, x, y, w, h):
        return self.fig.add_axes([self.fx(x), self.fy(y + h), w / self.w, h / self.h])

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", FS)
        kw.setdefault("va", "top")
        return self.fig.text(self.fx(x), self.fy(y), s, **kw)

    def box(self, x, y, w, h, title):
        self.fig.patches.append(FancyBboxPatch(
            (self.fx(x), self.fy(y + h)), w / self.w, h / self.h,
            boxstyle="round,pad=0,rounding_size=0.008", transform=self.fig.transFigure,
            fc=BOX_FC, ec=BOX_EC, lw=0.7, zorder=-5))
        if title:
            self.text(x + 0.08, y + 0.07, title, fontsize=7, fontweight="bold")

    def arrow(self, p0, p1, color=INK, rad=0.0, ls="-", lw=0.8):
        self.fig.patches.append(FancyArrowPatch(
            (self.fx(p0[0]), self.fy(p0[1])), (self.fx(p1[0]), self.fy(p1[1])),
            transform=self.fig.transFigure, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw,
            ls=ls, connectionstyle=f"arc3,rad={rad}"))

    def line(self, p0, p1, color=INK, lw=0.8):
        self.fig.lines.append(plt.Line2D([self.fx(p0[0]), self.fx(p1[0])],
                                         [self.fy(p0[1]), self.fy(p1[1])],
                                         transform=self.fig.transFigure, color=color, lw=lw))

    def poly(self, pts, **kw):
        self.fig.patches.append(Polygon([(self.fx(a), self.fy(b)) for a, b in pts], closed=True,
                                        transform=self.fig.transFigure, **kw))

    def save(self, out: Path):
        for ext in ("pdf", "png"):
            self.fig.savefig(f"{out}.{ext}", dpi=300)
        plt.close(self.fig)


def sq(a, c, half):
    """Square crop of a 2D array around centre c (row, col). The window is shifted to stay inside
    the array when it can; zero padding is used only if the array is smaller than the window."""
    r = int(np.clip(c[0], half, max(a.shape[0] - half, half)))
    k = int(np.clip(c[1], half, max(a.shape[1] - half, half)))
    p = np.pad(a, half)
    return p[r:r + 2 * half, k:k + 2 * half]


def window(img):
    v = img[img != 0]
    return np.percentile(v, [1, 99.7]) if v.size else (0, 1)


def img_ax(cv, x, y, s, img, lim, title=None, sub=None, contours=(), fs=FSS):
    ax = cv.axes(x, y, s, s)
    ax.imshow(img, cmap="gray", vmin=lim[0], vmax=lim[1], origin="lower", interpolation="nearest")
    for m, col in contours:
        if m.any():
            ax.contour(m.astype(float), levels=[0.5], colors=col, linewidths=0.7, origin="lower")
    _frame(ax)
    if title:
        cv.text(x + s / 2, y - 0.03, title, fontsize=fs, ha="center", va="bottom")
    if sub:
        cv.text(x + s / 2, y + s + 0.03, sub, fontsize=fs, ha="center")
    return ax


def mask_ax(cv, x, y, s, m, color, title=None, sub=None, fs=FSS):
    ax = cv.axes(x, y, s, s)
    rgb = np.zeros((*m.shape, 3)) + 0.08
    rgb[m.astype(bool)] = plt.matplotlib.colors.to_rgb(color)
    ax.imshow(rgb, origin="lower", interpolation="nearest")
    _frame(ax)
    if title:
        cv.text(x + s / 2, y - 0.03, title, fontsize=fs, ha="center", va="bottom")
    if sub:
        cv.text(x + s / 2, y + s + 0.03, sub, fontsize=fs, ha="center")


def tile_ax(cv, x, y, s, label):
    ax = cv.axes(x, y, s, s)
    ax.imshow(np.ones((4, 4)), cmap="gray", vmin=0, vmax=1, origin="lower")
    _frame(ax)
    cv.text(x + s / 2, y + s / 2, label, fontsize=4.6, ha="center", va="center")


def _frame(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)


def unet(cv, x, y, w, h):
    cv.poly([(x, y), (x + w * 0.38, y + h * 0.3), (x + w * 0.38, y + h * 0.7), (x, y + h)],
            fc="#d9d9d9", ec="#555555", lw=0.6)
    cv.poly([(x + w, y), (x + w * 0.62, y + h * 0.3), (x + w * 0.62, y + h * 0.7), (x + w, y + h)],
            fc="#d9d9d9", ec="#555555", lw=0.6)
    cv.poly([(x + w * 0.38, y + h * 0.3), (x + w * 0.62, y + h * 0.3), (x + w * 0.62, y + h * 0.7),
             (x + w * 0.38, y + h * 0.7)], fc="#d9d9d9", ec="#555555", lw=0.6)


def zslice(m):
    return int(np.argmax(m.reshape(-1, m.shape[-1]).sum(0)))


def centre(m2):
    return np.round(np.argwhere(m2).mean(0)).astype(int)


# ============================================================================ figure 1
def fig_diffusion(d, out: Path) -> None:
    cv = Canvas(7.2, 8.95)
    S = 0.86  # standard image side (in)
    s2 = 0.6  # small image side
    half = 28  # crop half-size (voxels)

    les = d["train_lesion_lesion"][0].astype(bool)
    reg = d["train_lesion_region"][0].astype(bool)
    x0 = d["train_lesion_image"]
    z = zslice(les)
    c = centre(les[:, :, z].T)  # (row, col) in the displayed (transposed) slice
    lim = window(x0[0])
    lim1 = window(x0[1])

    def view(vol, zz=z, cc=c, h=half):
        return sq(vol[:, :, zz].T, cc, h)

    # ------------------------------------------------------------ (a)
    ya = 0.1
    cv.box(0.1, ya, 7.0, 1.65, "(a) Training data: a real ImaginEM patch and the forward diffusion process")
    yi = ya + 0.55
    mask_ax(cv, 0.35, yi, S, view(les.astype(float)) > 0.5, "white", title="lesion mask $M$",
            sub="validated, per pair")
    img_ax(cv, 1.9, yi, S, view(x0[0]), lim, title="$x_0$", sub="$96^3$ patch (FLAIR, T1)")
    xs = [3.7, 4.85, 6.05]
    names = ["$x_{t-1}$", "$x_t$", "$x_T$"]
    subs = [f"t = {int(d['fwd_t'][1]) + 1}", f"t = {int(d['fwd_t'][2]) + 1}", f"t = {int(d['fwd_t'][3]) + 1}"]
    for k, (x, nm, sb) in enumerate(zip(xs, names, subs), start=1):
        img_ax(cv, x, yi, S, view(d["fwd"][k]), lim, title=nm, sub=sb)
    cv.arrow((2.82, yi + S / 2), (3.67, yi + S / 2))
    cv.text(3.25, yi + S / 2 - 0.05, "· · ·", ha="center", va="bottom", fontsize=8, color=INK)
    cv.arrow((4.6, yi + S / 2), (4.82, yi + S / 2))
    cv.arrow((5.75, yi + S / 2), (6.02, yi + S / 2))
    cv.text(5.9, yi + S / 2 - 0.05, "", ha="center")
    cv.text(2.7, ya + 0.3, r"forward process $q(x_t\mid x_{t-1})$, cosine schedule, $T=1000$",
            fontsize=FS, color=INK, ha="left")

    # ------------------------------------------------------------ (b)
    yb = ya + 1.75
    cv.box(0.1, yb, 7.0, 2.7, "(b) Training with region and lesion guidance")
    yi = yb + 0.6
    xt = d["fwd"][2]
    masked = x0 * ~reg
    gap = s2 + 0.2
    items = [("$x_t$\n(noisy)", view(xt), lim, None), ("FLAIR\n$R$ blanked", view(masked[0]), lim, None),
             ("T1\n$R$ blanked", view(masked[1]), lim1, None)]
    xx = 0.3
    for t_, im, lm, _ in items:
        img_ax(cv, xx, yi, s2, im, lm, title=t_, fs=FSS)
        xx += gap
    mask_ax(cv, xx, yi, s2, view(reg.astype(float)) > 0.5, RCOL, title="region $R$")
    xx += gap
    mask_ax(cv, xx, yi, s2, view(les.astype(float)) > 0.5, LCOL, title="lesion $L\\subseteq R$")
    xx += gap
    tile_ax(cv, xx, yi, 0.3, "FLAIR")
    tile_ax(cv, xx, yi + 0.36, 0.3, "T1")
    cv.text(xx + 0.15, yi - 0.03, "available?", fontsize=FSS, ha="center", va="bottom")
    cv.text(0.3, yi + s2 + 0.07, "8 input channels; contrast dropout hides one contrast in 30 % of samples",
            fontsize=FSS, color="#333333")
    ux = xx + 0.62
    cv.arrow((xx + 0.34, yi + s2 / 2), (ux - 0.04, yi + s2 / 2))
    unet(cv, ux, yi - 0.05, 0.85, s2 + 0.1)
    cv.text(ux + 0.425, yi + s2 + 0.1, "3D U-Net (68.6 M)", fontsize=FSS, ha="center")
    cv.text(ux + 0.425, yi - 0.3, "$t$", fontsize=FS, ha="center", va="bottom")
    cv.arrow((ux + 0.425, yi - 0.16), (ux + 0.425, yi - 0.02))
    cv.arrow((ux + 0.88, yi + s2 / 2), (ux + 1.05, yi + s2 / 2))
    cv.text(ux + 1.08, yi + s2 / 2, r"$\hat v_\theta$", fontsize=7, va="center")
    cv.text(ux - 1.05, yi + s2 + 0.35,
            r"loss $=\sum_x w(x)\,(\hat v_\theta - v)^2$,  $w=1$ inside $R$, $0.1$ outside",
            fontsize=FSS, color="#333333")
    # training region kinds
    yk = yb + 1.6
    cv.text(0.3, yk - 0.07, "One region kind is drawn for every training patch:", fontsize=FSS,
            color="#333333")
    kinds = [("lesion", "whole lesion + 1–3 voxels\n($L$ = lesion), p = 0.40"),
             ("rim", "lesion shell, core visible\n($L = R$), p = 0.35"),
             ("healthy", "healthy blob\n($L=\\emptyset$), p = 0.25")]
    for i, (k, lab) in enumerate(kinds):
        im = d[f"train_{k}_image"]
        r = d[f"train_{k}_region"][0].astype(bool)
        lm = d[f"train_{k}_lesion"][0].astype(bool)
        ref = lm if lm.any() else r
        zk = zslice(ref)
        ck = centre(ref[:, :, zk].T)
        xk = 0.3 + i * 2.3
        img_ax(cv, xk, yk + 0.12, 0.58, sq(im[0][:, :, zk].T, ck, 22), window(im[0]),
               contours=[(sq(r[:, :, zk].T, ck, 22), RCOL), (sq(lm[:, :, zk].T, ck, 22), LCOL)])
        cv.text(xk + 0.66, yk + 0.12 + 0.29, lab, fontsize=FSS, va="center")

    # ------------------------------------------------------------ (c)
    yc = yb + 2.8
    cv.box(0.1, yc, 7.0, 2.7, "(c) Inference: DDIM sampling; only the region $R$ is generated")
    tl = d["test_lesion"].astype(bool)
    tr_ = d["task_new_region"].astype(bool)
    timg = d["test_image"]
    zt = zslice(tr_)
    ct = centre(tr_[:, :, zt].T)
    limt = window(timg[0])

    def tv(vol, h=20):
        return sq(vol[:, :, zt].T, ct, h)

    t = int(d["inf_t"])
    sc = 0.78
    y1, y2 = yc + 0.55, yc + 1.55
    img_ax(cv, 0.3, y1 + 0.25, sc, tv(d["inf_x_t"][0]), limt, title=f"$x_t$ ($t={t + 1}$)",
           contours=[(tv(tr_.astype(float)) > 0.5, RCOL)])
    unet(cv, 1.5, y1 + 0.35, 0.75, 0.66)
    cv.arrow((0.3 + sc + 0.04, y1 + 0.25 + sc / 2), (1.46, y1 + 0.25 + sc / 2))
    img_ax(cv, 2.75, y1, sc, tv(d["inf_x_prev"][0]), limt, title="$\\hat x_{t-1}$ (network)",
           contours=[(tv(tr_.astype(float)) > 0.5, RCOL)])
    img_ax(cv, 2.75, y2, sc, tv(d["inf_known_prev"][0]), limt, title="known image noised to $t-1$",
           contours=[(tv(tr_.astype(float)) > 0.5, RCOL)])
    cv.arrow((2.28, y1 + 0.25 + sc / 2), (2.72, y1 + sc / 2))
    # composition node
    nx, ny = 4.2, yc + 1.4
    cv.fig.patches.append(Circle((cv.fx(nx), cv.fy(ny)), 0.2 / cv.h, transform=cv.fig.transFigure,
                                 fc="white", ec=INK, lw=0.8))
    cv.text(nx, ny, r"$R$", fontsize=7, ha="center", va="center")
    cv.arrow((2.75 + sc + 0.04, y1 + sc / 2), (nx - 0.18, ny - 0.08))
    cv.arrow((2.75 + sc + 0.04, y2 + sc / 2), (nx - 0.18, ny + 0.08))
    cv.text(nx + 0.2, ny + 0.3, r"$R\odot\hat x_{t-1}+(1-R)\odot x^{\rm known}_{t-1}$", fontsize=FSS,
            ha="center", va="top")
    img_ax(cv, 4.95, y1 + 0.25, sc, tv(d["inf_composed"][0]), limt, title="$x_{t-1}$ (composed)",
           contours=[(tv(tr_.astype(float)) > 0.5, RCOL)])
    cv.arrow((nx + 0.22, ny), (4.92, y1 + 0.25 + sc / 2))
    img_ax(cv, 6.1, y1 + 0.25, sc, tv(d["task_new_out"][0]), limt, title="after 100 steps",
           sub="outside $R$ copied exactly", contours=[(tv(tr_.astype(float)) > 0.5, RCOL)])
    cv.arrow((4.95 + sc + 0.04, y1 + 0.25 + sc / 2), (6.07, y1 + 0.25 + sc / 2))
    cv.text(5.95, y1 + 0.25 + sc / 2 - 0.04, "· · ·", fontsize=8, ha="center", va="bottom")
    # loop back to the next DDIM step, drawn below the images
    yl = yc + 2.55
    cv.line((5.4, y1 + 0.25 + sc + 0.04), (5.4, yl), color=RCOL)
    cv.line((5.4, yl), (0.75, yl), color=RCOL)
    cv.arrow((0.75, yl), (0.75, y1 + 0.25 + sc + 0.04), color=RCOL)
    cv.text(3.05, yl - 0.04, "repeat for the next of the 100 DDIM steps", fontsize=FSS, color=RCOL,
            ha="center", va="bottom")

    # ------------------------------------------------------------ (d)
    yd = yc + 2.8
    cv.box(0.1, yd, 7.0, 1.55, "(d) One model, three tasks (held-out test patch)")
    tasks = [("new", "New lesion ($L$ = lesion)"), ("grow", "Growth shell ($L=R$)"),
             ("fill", "Filling ($L=\\emptyset$)")]
    for i, (k, lab) in enumerate(tasks):
        r = d[f"task_{k}_region"].astype(bool)
        lm = d[f"task_{k}_lesion"].astype(bool)
        zk = zslice(r)
        ck = centre(r[:, :, zk].T)
        x = 0.3 + i * 2.3
        cv.text(x, yd + 0.33, lab, fontsize=FS, fontweight="bold")
        yi = yd + 0.72
        rv = sq(r[:, :, zk].T, ck, 22)
        img_ax(cv, x, yi, s2, sq((timg[0] * ~r)[:, :, zk].T, ck, 22), limt, title="input",
               contours=[(rv, RCOL)])
        mask = rv | sq(lm[:, :, zk].T, ck, 22)
        rgb_ax = cv.axes(x + s2 + 0.07, yi, s2, s2)
        rgb = np.zeros((*rv.shape, 3)) + 0.08
        rgb[rv] = plt.matplotlib.colors.to_rgb(RCOL)
        rgb[sq(lm[:, :, zk].T, ck, 22)] = plt.matplotlib.colors.to_rgb(LCOL)
        rgb_ax.imshow(rgb, origin="lower", interpolation="nearest")
        _frame(rgb_ax)
        cv.text(x + s2 + 0.07 + s2 / 2, yi - 0.03, "$R$ (red), $L$ (green)", fontsize=FSS, ha="center", va="bottom")
        img_ax(cv, x + 2 * (s2 + 0.07), yi, s2, sq(d[f"task_{k}_out"][0][:, :, zk].T, ck, 22), limt,
               title="output", contours=[(sq(tl[:, :, zk].T, ck, 22), OLD)] if k != "new" else [])
        del mask
    cv.save(out / "diffusion_method")


# ============================================================================ figure 2
def square_brain(img2):
    xs, ys = np.where(img2 != 0)
    c = np.array([(xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2])
    half = int(max(xs.max() - xs.min(), ys.max() - ys.min()) // 2 + 4)
    return c, half


def fig_datasets(d, po, out: Path) -> None:
    cv = Canvas(7.2, 6.4)
    S = 1.0
    gx = 0.16
    # lesion bank
    cv.box(0.1, 2.15, 1.25, 2.3, "Lesion bank")
    cv.text(0.2, 2.62, "real lesions of the\nImaginEM training\nsplit (15–400 mm³),\nstored with a margin.\nEach new lesion takes\nthe shape of one.",
            fontsize=FSS)
    bus_x = 1.55
    cv.line((1.35, 3.3), (bus_x, 3.3))
    rows_y = [0.25, 2.25, 4.25]
    titles = ["(1) Healthy brain (LEMON, FLAIR only)", "(2) MS brain (ImaginEM test baseline)",
              "(3) Longitudinal (ImaginEM baseline)"]
    outs = ["{image, mask}\ncross-sectional,\nhealthy brains", "{image, mask}\ncross-sectional,\nMS brains",
            "{baseline, follow-ups,\nmasks, changes.json}\nlongitudinal"]
    cv.line((bus_x, rows_y[0] + 1.2), (bus_x, rows_y[2] + 1.2))
    for k, y in enumerate(rows_y):
        cv.arrow((bus_x, y + 1.2), (1.78, y + 1.2))
        cv.box(1.8, y, 4.1, 1.9, titles[k])
        yi = y + 0.5
        if k < 2:
            tag = ["healthy", "ms"][k]
            before, after = d[f"ds_{tag}_before"], d[f"ds_{tag}_after"]
            new, old = d[f"ds_{tag}_new"].astype(bool), d[f"ds_{tag}_old"].astype(bool)
            c, half = square_brain(before)
            lim = window(before)
            v = lambda a: sq(a.T, (c[1], c[0]), half)  # noqa: E731
            img_ax(cv, 1.95, yi, S, v(before), lim, sub="recipient",
                   contours=[(v(old), OLD)] if old.any() else [])
            mask_ax(cv, 1.95 + S + gx, yi, S, v(new), NEWC, sub="placed lesion masks")
            img_ax(cv, 1.95 + 2 * (S + gx), yi, S, v(after), lim, sub="diffusion output",
                   contours=[(v(new), NEWC)])
            ys, xs = np.where(v(new))
            cz = (int(ys.mean()), int(xs.mean())) if len(ys) else (half, half)
            zh = 14
            img_ax(cv, 1.95 + 3 * (S + gx), yi, S, sq(v(after), cz, zh), lim, sub="zoom on the lesion",
                   contours=[(sq(v(new), cz, zh), NEWC)])
            cv.arrow((1.95 + S + 0.02, yi + S / 2), (1.95 + S + gx - 0.02, yi + S / 2))
            cv.arrow((1.95 + 2 * S + gx + 0.02, yi + S / 2), (1.95 + 2 * S + 2 * gx - 0.02, yi + S / 2))
            cv.text(1.95 + 2 * S + 1.5 * gx, yi + S / 2 - 0.05, "inpaint", fontsize=4.6, ha="center",
                    va="bottom", color=INK)
        else:
            imgs, labels = po["images"], po["labels"]
            target = int(po["target"])
            changes = json.loads(str(po["changes"]))
            new_ids = sorted({c["lesion"] for c in changes if c["kind"] == "new"})
            last = labels[-1]
            score = ((last == target).sum((0, 1)) > 0) * (np.isin(last, new_ids).sum((0, 1)) > 0)
            score = score * ((last == target) | np.isin(last, new_ids)).sum((0, 1))
            zz = int(score.argmax())
            lim = window(imgs[0, 0])
            half = 36
            cc = (48, 48)

            def v(a):
                return sq(a[:, :, zz].T, cc, half)

            img_ax(cv, 1.95, yi, S, v(imgs[0, 0]), lim, sub="$t_0$ (real)",
                   contours=[(v(labels[0] > 0), OLD)])
            mask_ax(cv, 1.95 + S + gx, yi, S, v((labels[-1] > 0) & ~(labels[0] > 0)), NEWC,
                    sub="evolved masks (new, growth)")
            img_ax(cv, 1.95 + 2 * (S + gx), yi, S, v(imgs[-1, 0]), lim,
                   sub=f"$t_{len(imgs) - 1}$ (synthetic)",
                   contours=[(v(labels[-1] > 0), NEWC), (v(labels[0] > 0), OLD)])
            cv.arrow((1.95 + S + 0.02, yi + S / 2), (1.95 + S + gx - 0.02, yi + S / 2))
            cv.arrow((1.95 + 2 * S + gx + 0.02, yi + S / 2), (1.95 + 2 * S + 2 * gx - 0.02, yi + S / 2))
            cv.text(1.95 + 2 * S + 1.5 * gx, yi + S / 2 - 0.05, "render", fontsize=4.6, ha="center",
                    va="bottom", color=INK)
        cv.arrow((5.92, y + 1.0), (6.18, y + 1.0))
        cv.text(6.22, y + 1.0, outs[k], fontsize=FSS, va="center")
    cv.text(0.1, 0.06, "cyan: lesions already in the scan;  yellow: inserted or changed lesions", fontsize=FSS)
    cv.text(6.22, 0.3, "Synthetic training\nsets for lesion\nsegmentation\n(renderer: heuristic,\nCarveMix or diffusion)",
            fontsize=FS, fontweight="bold")
    cv.save(out / "synthetic_datasets")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("figures/methods_figdata.npz"))
    ap.add_argument("--pipeline", type=Path, default=Path("figures/pipeline_overview.npz"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    a = ap.parse_args()
    d = dict(np.load(a.data, allow_pickle=True))
    po = dict(np.load(a.pipeline, allow_pickle=True))
    fig_diffusion(d, a.out)
    fig_datasets(d, po, a.out)
    print("saved", a.out / "diffusion_method.pdf", a.out / "synthetic_datasets.pdf")


if __name__ == "__main__":
    main()
