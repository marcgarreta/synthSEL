"""Model card of the inpainting model as one figure, after Fig. 2 of Mitchell et al. (2019).

Left: the sections of the card (model details, intended use, factors, metrics, data, ethical
considerations). Right: quantitative analyses, disaggregated by the factors, as dots with 95 %
bootstrap intervals (10,000 resamples of the cases). Bottom: caveats and recommendations. All
numbers come from the result files of this repository.

    uv run --extra viz python -I scripts/figures/plot_model_card.py

Writes TFM_marcgarretabasora_M3/figures/model_card.pdf (and a PNG in figures/).
"""

import csv
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "TFM_marcgarretabasora_M3" / "figures"
BLUE, GREY, ORANGE, GREEN = "#1f5fa8", "#8c8c8c", "#e08a1e", "#2a9d5c"
rng = np.random.default_rng(0)


def ci(x: list[float], n: int = 10_000) -> tuple[float, float, float]:
    """Mean and 95 % bootstrap interval of the mean."""
    a = np.asarray([v for v in x if v == v], float)
    boots = rng.choice(a, (n, len(a))).mean(1)
    return float(a.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def rows(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path)))


def region_mae(folder: str, kind: str, method: str) -> list[float]:
    return [float(r["mae_c0"]) for r in rows(RES / folder / "per_region.csv")
            if r["kind"] == kind and r["method"] == method]


def filling_rmse(sset: str, methods: list[str], contrast: str) -> dict[str, list[float]]:
    """RMSE per case of each method, on the cases that every method has (MSSEG-2 is still
    running, so some methods cover only part of it)."""
    per = {m: {r["case"]: float(r["rmse"]) for r in rows(RES / "filling" / sset / m /
                                                         "per_case.csv")
               if r["contrast"] == contrast} for m in methods}
    common = sorted(set.intersection(*(set(v) for v in per.values())))
    return {m: [per[m][c] for c in common] for m in methods}


def msr_dice(arm: str, test: str = "openms") -> list[float]:
    """Dice per test case, averaged over the three training seeds (as Figure 4.2)."""
    per: dict[str, list[float]] = {}
    for seed in range(3):
        for r in rows(RES / "msr" / f"{arm}_s{seed}" / test / "per_case.csv"):
            per.setdefault(r["case"], []).append(float(r["dice"]))
    return [float(np.mean(v)) for v in per.values()]


def enlarging_detected(folder: str, renderer: str) -> dict[str, list[float]]:
    """Per baseline pair, 1/0 for each truly enlarging lesion-step (inserted change > 10 % of
    the baseline volume) found by the Jacobian (measured change > 10 %)."""
    out: dict[str, list[float]] = {}
    for r in rows(RES / folder / "per_lesion.csv"):
        v = float(r["volume_before_mm3"])
        if r["renderer"] != renderer or v <= 0 or float(r["inserted_change_mm3"]) / v <= 0.10:
            continue
        out.setdefault(r["pair"], []).append(float(float(r["measured_change_jac_mm3"]) / v > 0.10))
    return out


def ci_pooled(groups: dict[str, list[float]], n: int = 10_000) -> tuple[float, float, float]:
    """Pooled proportion with a 95 % bootstrap interval that resamples baseline pairs."""
    keys = list(groups)
    tot = float(np.mean([x for k in keys for x in groups[k]]))
    boots = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        vals = [x for i in pick for x in groups[keys[i]]]
        boots.append(np.mean(vals))
    return tot, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def dotplot(ax, labels, series, title, xlabel, ncol=None):
    """series: list of (colour, name, [values per label]); each value a list of samples or a
    precomputed (mean, low, high) tuple."""
    ys = np.arange(len(labels))[::-1]
    off = np.linspace(-0.18, 0.18, len(series)) if len(series) > 1 else [0.0]
    for (col, name, vals), o in zip(series, off, strict=True):
        for y, v in zip(ys, vals, strict=True):
            if v is None:
                continue
            m, lo, hi = v if isinstance(v, tuple) else ci(v)
            ax.errorbar(m, y + o, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=3.2,
                        elinewidth=0.9, capsize=1.5, label=name if y == ys[0] else None)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=6)
    ncol = ncol or len(series)
    rows_leg = -(-len(series) // ncol) if len(series) > 1 else 0
    ax.figure.text(0.62, ax.get_position().y1 + 0.012 + 0.022 * rows_leg, title,
                   fontsize=6.8, fontweight="bold", ha="left", va="bottom")
    ax.tick_params(axis="x", labelsize=6, length=2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_facecolor("#f6f6f6")
    if len(series) > 1:
        ax.legend(fontsize=5.6, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                  ncol=ncol, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.1)


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    W, H = 6.3, 8.0
    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.set_axis_off()
    bg.add_patch(Rectangle((0.008, 0.125), 0.984, 0.867, fill=False, lw=0.8, ec="0.2"))
    bg.text(0.5, 0.968, "Model Card – Lesion Inpainting for Multiple Sclerosis MRI",
            ha="center", va="center", fontsize=9, fontweight="bold")

    lh = 0.0136  # line height (figure fraction)

    def block(x, y, title, bullets, width=62, fs=6.5):
        bg.text(x, y, title, ha="left", va="top", fontsize=7.2, fontweight="bold")
        y -= lh * 1.25
        for b in bullets:
            lines = textwrap.wrap(b, width)
            bg.text(x, y, "•", ha="left", va="top", fontsize=fs)
            for k, ln in enumerate(lines):
                bg.text(x + 0.016, y, ln, ha="left", va="top", fontsize=fs)
                y -= lh
        return y - lh * 0.55

    x0, y = 0.03, 0.935
    y = block(x0, y, "Model Details", [
        "Developed for this thesis, December 2026, v1 (120,000 steps).",
        "3D denoising diffusion model that repaints a region of a real scan.",
        "MONAI U-Net, 68.6 M parameters, 96³ patches, FLAIR and T1, v-prediction, "
        "100 DDIM steps.",
        "Code: github.com/marcgarreta/synthSEL. Weights not published."])
    y = block(x0, y, "Intended Use", [
        "Research on MS: lesion filling, insertion of lesions into one scan, and simulated "
        "lesion change with a known size per lesion.",
        "Not for clinical use, diagnosis, or claims about slowly expanding lesions."])
    y = block(x0, y, "Factors", [
        "Contrast available (FLAIR, T1 or both), scanner and resolution.",
        "Kind of region: healthy tissue, lesion, shell. One sample or the mean of 8."])
    y = block(x0, y, "Metrics", [
        "Error and SSIM inside the repainted region; filling RMSE against a lesion-free "
        "reference.",
        "Dice of a segmenter trained only on synthetic scans, tested on real ones.",
        "Jacobian recovery of the inserted change. 95% intervals by bootstrap."])
    ytop = y
    y1 = block(x0, ytop, "Training Data", [
        "ImaginEM, private: 241 pairs, one centre."], width=30)
    block(0.33, ytop, "Evaluation Data", [
        "ImaginEM test (77 pairs), MSSEG-2, Open MS, MSLesSeg, ISBI 2015, BrainWeb, LEMON."],
        width=30)
    y = block(x0, y1, "Ethical Considerations", [
        "Patient data that cannot be shared.",
        "Synthetic images can be mistaken for real ones and should be labelled as such.",
        "No expert reviewed the realism of the lesions."])
    y = block(x0, y, "Caveats and Recommendations", [
        "Filling: NiftySeg is more accurate on ImaginEM and LEMON; the model is better only "
        "on MSSEG-2 (FLAIR alone). The mean of 8 samples matches FSL and FastSurfer-LIT.",
        "With T1 alone the filling fails on an unseen sequence (LEMON MP2RAGE).",
        "Grown shells are painted faintly: the Jacobian finds half of the enlarging lesions, "
        "and little of sub-voxel growth.",
        "Synthetic follow-ups gave no significant gain in new-lesion segmentation. The "
        "CarveMix arm was built without intensity harmonisation, which handicaps it.",
        "Trained on one centre at its native grid. 46 s per volume on a GPU (one sample)."])

    # ------------------------------------------------------------------ quantitative analyses
    bg.text(0.62, 0.935, "Quantitative Analyses", ha="left", va="top", fontsize=7.2,
            fontweight="bold")
    ax_x, ax_w, ax_h = 0.775, 0.205, 0.10

    ax = fig.add_axes([ax_x, 0.805, ax_w, 0.06])
    kinds = ["healthy", "lesion", "rim"]
    dotplot(ax, ["healthy", "lesion", "shell"],
            [(GREY, "naive fill", [region_mae("inpainting_final120k", k, "naive") for k in kinds]),
             (BLUE, "model", [region_mae("inpainting_final120k", k, "diffusion")
                              for k in kinds])],
            "Repainting error by region (FLAIR MAE)", "")

    ax = fig.add_axes([ax_x, 0.655, ax_w, 0.07])
    sets = [("ImaginEM", "inpainting_final120k"), ("MSLesSeg", "inpainting_final120k_mslesseg"),
            ("Open MS", "inpainting_final120k_openms")]
    dotplot(ax, [s for s, _ in sets],
            [(GREY, "naive fill", [region_mae(f, "rim", "naive") for _, f in sets]),
             (BLUE, "model", [region_mae(f, "rim", "diffusion") for _, f in sets])],
            "Shell repainting by test set (FLAIR MAE)", "")

    ax = fig.add_axes([ax_x, 0.465, ax_w, 0.10])
    meths = ["unfilled", "niftyseg", "synthsel", "synthsel_mean"]
    fills = [filling_rmse("imaginem", meths, "t1"), filling_rmse("lemon", meths, "t1"),
             filling_rmse("msseg2", meths, "flair")]
    n_ms = len(fills[2]["synthsel"])
    dotplot(ax, ["ImaginEM (T1)", "LEMON (T1)", f"MSSEG-2 (FLAIR,\n{n_ms} cases)"],
            [(GREY, "unfilled", [f["unfilled"] for f in fills]),
             (GREEN, "NiftySeg", [f["niftyseg"] for f in fills]),
             (BLUE, "model", [f["synthsel"] for f in fills]),
             (ORANGE, "model, mean of 8", [f["synthsel_mean"] for f in fills])],
            "Filling error by test set (RMSE)", "", ncol=2)

    ax = fig.add_axes([ax_x, 0.315, ax_w, 0.085])
    arms = [("real ISBI", "isbi"), ("CarveMix", "carvemix"), ("model, CarveMix\nmasks",
                                                             "synth_carve"),
            ("model, lesion\ndictionaries", "synth_dict")]
    dotplot(ax, [a for a, _ in arms], [(BLUE, "", [msr_dice(k) for _, k in arms])],
            "Open MS Dice, segmenter trained per set", "")

    ax = fig.add_axes([ax_x, 0.185, ax_w, 0.07])
    rec = [("rule-based", "followup_final120k_grow05", "heuristic"),
           ("published", "followup_baselines", "published"),
           ("model", "followup_final120k_grow05", "diffusion")]
    dotplot(ax, [r for r, _, _ in rec],
            [(BLUE, "", [ci_pooled(enlarging_detected(f, k)) for _, f, k in rec])],
            "Enlarging lesions found by the Jacobian", "")

    OUT.mkdir(exist_ok=True)
    from matplotlib.transforms import Bbox

    crop = Bbox.from_extents(0, 0.12 * H, W, H)
    fig.savefig(OUT / "model_card.pdf", bbox_inches=crop)
    fig.savefig(ROOT / "figures" / "model_card.png", dpi=200, bbox_inches=crop)
    print("wrote", OUT / "model_card.pdf")


if __name__ == "__main__":
    main()
