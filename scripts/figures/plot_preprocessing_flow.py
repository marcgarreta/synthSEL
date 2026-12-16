"""Overview figure of the preprocessing common to all datasets (Materials and methods, Preprocessing).

One MSSEG-2 follow-up FLAIR (top row) and its new-lesion mask (bottom row) through the five
steps: reorient, skull strip, resample to 1 mm, z-score inside the brain, crop to the brain with
a 4-voxel margin. Dashed step boxes are applied only where a dataset needs them (see the
per-dataset table in the appendix). Same code path and parameters as `make_msseg2` in
`scripts/synthesis/make_newlesion_cases.py`: linear interpolation for the images, linear + threshold 0.5
for the masks, brain = union of the HD-BET masks of the two time points, lesion mask restricted
to the brain.

Panels are drawn in voxel order (first array axis to the right), so the reorientation appears as
a left-right flip; R/L markers give the patient side.

    uv run --extra viz --with scikit-image python -I scripts/figures/plot_preprocessing_flow.py --patient 039 \
        --out figures/preprocessing_flow
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.patches import FancyArrowPatch
from matplotlib.transforms import Affine2D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import label, zoom

from synthsel.data.imaginem import brain_bbox, zscore


def fmt(shape, spacing) -> str:
    dims = "×".join(str(int(s)) for s in shape)
    if np.allclose(spacing, spacing[0]):
        return f"{dims}\n{float(spacing[0]):g} mm isotropic"
    sp = "×".join(f"{float(s):.2f}" for s in spacing)
    return f"{dims}\n{sp} mm"


def axial(vol: np.ndarray, k: int) -> np.ndarray:
    """Axial slice in voxel order: first axis to the right, second axis up."""
    return vol[:, :, k].T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=Path("data/raw/msseg2_longitudinal"))
    ap.add_argument("--masks", type=Path, default=Path("data/interim/msseg2_hdbet"))
    ap.add_argument("--patient", default="039")
    ap.add_argument("--voxel", type=float, default=1.0)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--out", type=Path, default=Path("figures/preprocessing_flow"))
    args = ap.parse_args()

    folder = args.raw / args.patient
    # ------------------------------------------------------------------ 0. as delivered
    img_d = nib.load(folder / "flair_time02_on_middle_space.nii.gz")
    gt_d_img = nib.load(folder / "ground_truth.nii.gz")
    code_d = "".join(nib.aff2axcodes(img_d.affine))
    f_d = np.asanyarray(img_d.dataobj).astype(np.float32)
    gt_d = np.asanyarray(gt_d_img.dataobj) > 0
    sp_d = img_d.header.get_zooms()[:3]

    # ------------------------------------------------------------------ 1. reorient
    img_c = nib.as_closest_canonical(img_d)
    code_c = "".join(nib.aff2axcodes(img_c.affine))
    f_c = np.asanyarray(img_c.dataobj).astype(np.float32)
    gt_c = np.asanyarray(nib.as_closest_canonical(gt_d_img).dataobj) > 0
    sp_c = np.asarray(img_c.header.get_zooms()[:3], float)

    # ------------------------------------------------------------------ 2. skull strip (HD-BET)
    def canon(path: Path) -> np.ndarray:
        return np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj).astype(np.float32)

    bet = {tp: canon(args.masks / f"{args.patient}_{tp}_bet.nii.gz") > 0.5
           for tp in ("time01", "time02")}
    brain_c = bet["time01"] | bet["time02"]

    # ------------------------------------------------------------------ 3. resample to 1 mm
    factor = sp_c / args.voxel
    f_r = zoom(f_c, factor, order=1)
    gt_r = zoom(gt_c.astype(np.float32), factor, order=1) > 0.5
    brain_r = np.zeros(f_r.shape, bool)
    for tp in ("time01", "time02"):
        brain_r |= zoom(bet[tp].astype(np.float32), factor, order=1) > 0.5
    gt_r &= brain_r

    # ------------------------------------------------------------------ 4. z-score, 5. crop
    z_r, _, _ = zscore(f_r, brain_r)
    box = brain_bbox(brain_r)
    z_x, gt_x = z_r[box], gt_r[box]
    # display only: voxels outside the brain are 0 after the z-score (the mean of the brain), which
    # a window of (-3, 4) draws as grey; they are shown at the bottom of the window (black)
    zlim_bg = -3.0
    zd_r = np.where(brain_r, z_r, zlim_bg).astype(np.float32)
    zd_x = zd_r[box]

    # slices: the axial section with most lesion voxels, at each grid
    k_c = int(np.argmax(gt_c.sum((0, 1))))
    k_d = k_c if code_d[2] == code_c[2] else gt_d.shape[2] - 1 - k_c
    k_r = int(np.argmax(gt_r.sum((0, 1))))
    k_x = k_r - box[2].start

    vmax = float(np.percentile(f_c[brain_c], 99.5))
    zlim = (-3.0, 4.0)

    def r_left(code: str) -> bool:
        """True if the patient's right is on the left of the panel (first axis goes to L)."""
        return code[0] == "L"

    # ------------------------------------------------------------------ 6. a 96^3 patch
    # as `synthsel.diffusion.patches`: a cube centred on the region to paint (here the lesion
    # with most voxels on the shown slice, without the training jitter), zero-padded at edges
    size = args.patch
    lab, _ = label(gt_x, structure=np.ones((3, 3, 3)))
    on_slice = np.bincount(lab[:, :, k_x].ravel(), minlength=lab.max() + 1)
    on_slice[0] = 0
    comp = int(np.argmax(on_slice))
    cx, cy, _ = np.argwhere(lab == comp).mean(0).round().astype(int)
    centre = np.array([cx, cy, k_x])

    def cube(a: np.ndarray, fill: float = 0.0) -> np.ndarray:
        out = np.full((size,) * 3, fill, a.dtype)
        lo = centre - size // 2
        src = tuple(slice(max(l, 0), min(l + size, n)) for l, n in zip(lo, a.shape, strict=True))
        dst = tuple(slice(sl.start - l, sl.stop - l) for sl, l in zip(src, lo, strict=True))
        out[dst] = a[src]
        return out

    z_p, gt_p = cube(zd_x, zlim_bg), cube(gt_x)

    sp_n = (float(sp_c[0]), float(sp_c[1]))  # in-plane spacing at the delivered grid
    sp_1 = (args.voxel, args.voxel)
    mm1 = (args.voxel,) * 3
    # each column: title, style, image, mask, window, in-plane spacing, text, R on the left
    cols = [
        ("0. 3D volume", None, None, (0, vmax), sp_d, fmt(f_d.shape, sp_d), None),
        ("1. Reorient", axial(f_c, k_c), axial(gt_c, k_c).astype(float),
         (0, vmax), sp_n, fmt(f_c.shape, sp_c), r_left(code_c)),
        ("2. Skull strip", axial(f_c * brain_c, k_c),
         np.maximum(axial(brain_c, k_c) * 0.35, axial(gt_c, k_c)), (0, vmax),
         sp_n, fmt(f_c.shape, sp_c), r_left(code_c)),
        ("3. Resample", axial(f_r * brain_r, k_r),
         axial(gt_r, k_r).astype(float), (0, vmax), sp_1, fmt(f_r.shape, mm1), r_left(code_c)),
        ("4. Z-score", axial(zd_r, k_r), None, zlim, sp_1, fmt(z_r.shape, mm1),
         r_left(code_c)),
        ("5. Crop", axial(zd_x, k_x), axial(gt_x, k_x).astype(float), zlim, sp_1,
         fmt(z_x.shape, mm1), r_left(code_c)),
        (f"6. {size}\u00b3 patch", "patch", None, zlim, sp_1, fmt(z_p.shape, mm1), None),
    ]
    # common field of view in mm, so that every 2D panel has the same scale
    fov_w = max(c[1].shape[1] * c[4][0] for c in cols if isinstance(c[1], np.ndarray))
    fov_h = max(c[1].shape[0] * c[4][1] for c in cols if isinstance(c[1], np.ndarray))

    n = len(cols)
    fig_w = 6.3  # LaTeX text width, so fonts print at their nominal size
    left, right, gap = 0.045, 0.998, 0.016
    w = (right - left - gap * (n - 1)) / n
    panel_in = w * fig_w * fov_h / fov_w  # panel height in inches
    top_in, text_in, bottom_in = 0.32, 0.30, 0.04
    fig_h = top_in + 2 * panel_in + text_in + bottom_in
    fig = plt.figure(figsize=(fig_w, fig_h))
    h = panel_in / fig_h
    y_mask = bottom_in / fig_h
    y_img = y_mask + h + text_in / fig_h
    y_box = 1 - 0.15 / fig_h

    def draw(ax, img, win, sp):
        ny, nx = img.shape
        ex, ey = nx * sp[0], ny * sp[1]
        x0, y0 = (fov_w - ex) / 2, (fov_h - ey) / 2
        ax.imshow(img, cmap="gray", origin="lower", vmin=win[0], vmax=win[1],
                  interpolation="nearest", extent=(x0, x0 + ex, y0, y0 + ey))
        ax.set_xlim(0, fov_w)
        ax.set_ylim(0, fov_h)
        ax.set_aspect("equal")
        return x0, y0, ex, ey

    light = np.array([-0.4, -0.7, 0.6])
    light /= np.linalg.norm(light)

    def mesh(ax, vol: np.ndarray, spacing, colour, alpha: float, step: int = 1) -> None:
        """Shaded iso-surface of a binary volume (marching cubes), in mm."""
        from skimage.measure import marching_cubes

        if not vol.any():
            return
        v = np.pad(vol.astype(np.float32), 1)
        verts, faces, _, _ = marching_cubes(v, 0.5, spacing=tuple(float(s_) for s_ in spacing),
                                            step_size=step)
        verts -= np.asarray(spacing, float)  # undo the padding
        tri = verts[faces]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        shade = 0.45 + 0.55 * np.abs(nrm @ light)
        rgb = np.asarray(plt.matplotlib.colors.to_rgb(colour))
        fc = np.concatenate([np.clip(shade[:, None] * rgb, 0, 1),
                             np.full((len(tri), 1), alpha)], axis=1)
        ax.add_collection3d(Poly3DCollection(tri, facecolors=fc, edgecolors="none"))

    def box3d(ax, ext, colour="0.45", lw=0.5) -> None:
        for a_ in (0, ext[0]):
            for b_ in (0, ext[1]):
                ax.plot([a_, a_], [b_, b_], [0, ext[2]], color=colour, lw=lw)
        for c_ in (0, ext[2]):
            ax.plot([0, ext[0], ext[0], 0, 0], [0, 0, ext[1], ext[1], 0], [c_] * 5,
                    color=colour, lw=lw)

    def setup3d(ax, ext) -> None:
        ax.set_xlim(0, ext[0])
        ax.set_ylim(0, ext[1])
        ax.set_zlim(0, ext[2])
        ax.set_box_aspect(ext)
        ax.view_init(elev=24, azim=-50)
        ax.set_axis_off()
        ax.set_proj_type("ortho")

    brain_d = np.asanyarray(nib.load(args.masks / f"{args.patient}_time02_bet.nii.gz").dataobj) > 0

    def volume_3d(rect, kind: str):
        """Delivered volume in 3D (voxel order, mm): brain surface and lesions (image row) or
        the lesions alone (mask row)."""
        ax = fig.add_axes(rect, projection="3d")
        ext = np.asarray(f_d.shape) * np.asarray(sp_d, float)
        if kind == "image":
            mesh(ax, brain_d, sp_d, "#4fb8c9", 0.35, step=3)
        mesh(ax, gt_d, sp_d, "#d62728", 1.0)
        box3d(ax, ext)
        setup3d(ax, ext)

    def patch_3d(rect, kind: str):
        """The 96^3 patch in 3D: its three visible outer faces (image row) or
        its lesions (mask row)."""
        ax = fig.add_axes(rect, projection="3d")
        ext = np.array([size, size, size], float) * args.voxel
        c = size // 2
        if kind == "image":  # the three outer faces seen from the viewpoint: a block of tissue
            cmap, norm = plt.get_cmap("gray"), plt.Normalize(*zlim)
            g = np.arange(size + 1) * args.voxel
            A, B = np.meshgrid(g, g, indexing="ij")
            top, front, side = (np.full_like(A, size * args.voxel), np.zeros_like(A),
                                np.full_like(A, size * args.voxel))
            for X, Y, Z, sl in ((A, B, top, z_p[:, :, -1]), (A, front, B, z_p[:, 0, :]),
                                (side, A, B, z_p[-1, :, :])):
                ax.plot_surface(X, Y, Z, facecolors=cmap(norm(sl)), rstride=1, cstride=1,
                                shade=False, antialiased=False, linewidth=0)
        else:
            mesh(ax, gt_p, (args.voxel,) * 3, "#d62728", 1.0)
        box3d(ax, ext)
        setup3d(ax, ext)

    def mark(a, text, x, y, ha="center", va="center"):
        a.text(x, y, text, color="yellow", fontsize=5, transform=a.transAxes, ha=ha, va=va)

    for i, (title, im, mk, win, sp, info, rl) in enumerate(cols):
        x0 = left + i * (w + gap)
        pad = 0.06 * w
        if im is None:  # the 3D volume
            volume_3d([x0 - pad, y_img, w + 2 * pad, h], "image")
            volume_3d([x0 - pad, y_mask, w + 2 * pad, h], "mask")
        elif isinstance(im, str):  # the 3D patch
            patch_3d([x0 - pad, y_img, w + 2 * pad, h], "image")
            patch_3d([x0 - pad, y_mask, w + 2 * pad, h], "mask")
        else:
            a1 = fig.add_axes([x0, y_img, w, h])
            a2 = fig.add_axes([x0, y_mask, w, h])
            panels = [(a1, im, win)] + ([(a2, mk, (0, 1))] if mk is not None else [])
            for a, img, wn in panels:
                px, py, ex, ey = draw(a, img, wn, sp)
                mark(a, "R" if rl else "L", (px + 3) / fov_w, 0.5, ha="left")
                mark(a, "L" if rl else "R", (px + ex - 3) / fov_w, 0.5, ha="right")
                # second array axis points anterior in both LAS and RAS: anterior is up
                mark(a, "A", 0.5, (py + ey - 3) / fov_h, va="top")
                mark(a, "P", 0.5, (py + 3) / fov_h, va="bottom")
            if mk is None:
                a2.text(0.5, 0.5, "not applied", ha="center", va="center", fontsize=6,
                        color="0.4", transform=a2.transAxes)
            for a in (a1, a2):
                a.axis("off")
        fig.text(x0 + w / 2, y_img - 0.01, info, ha="center", va="top", fontsize=5.6,
                 linespacing=1.15)
        fig.text(x0 + w / 2, y_box, title, ha="center", va="center", fontsize=7,
                 fontweight="bold")
        if i < n - 1:
            xa, xb = x0 + w - 0.003, x0 + w + gap + 0.003
            for yy in (y_img + h / 2, y_mask + h / 2):
                fig.patches.append(FancyArrowPatch(
                    (xa, yy), (xb, yy), transform=fig.transFigure, arrowstyle="-|>",
                    mutation_scale=7, color="0.3", lw=1.0))
    fig.text(0.016, y_img + h / 2, "FLAIR", rotation=90, ha="center", va="center",
             fontsize=7, fontweight="bold")
    fig.text(0.016, y_mask + h / 2, "Lesion mask", rotation=90, ha="center", va="center",
             fontsize=7, fontweight="bold")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=300)
    print(f"slices: delivered {k_d}, canonical {k_c}, 1 mm {k_r}, cropped {k_x}; "
          f"{code_d} -> {code_c}; lesion voxels {int(gt_c.sum())} -> {int(gt_r.sum())}; "
          f"crop {z_x.shape}; patch centre {centre.tolist()}")


if __name__ == "__main__":
    main()
