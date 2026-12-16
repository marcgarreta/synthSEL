"""Figures of the Results chapter and Appendix of the M3 document, built from results/.

Every figure is drawn at the text width of the thesis (17 cm) with 8 pt text, so it is included
at width=\\textwidth without rescaling, and uses one colour per method in every figure:
diffusion blue, heuristic orange, CarveMix aqua, real data near-black, baselines grey.

    uv run --extra viz python -I scripts/figures/plot_results.py            # all figures
    uv run --extra viz python -I scripts/figures/plot_results.py --only recovery newlesion
    uv run --extra viz python -I scripts/figures/plot_results.py --results results_1mm --runs <1 mm run dir>

Writes PDF figures to TFM_marcgarretabasora_M3/figures/ and prints the numbers it derives
(AUCs, bootstrap intervals) so they can be checked against the text.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
RUNS = ROOT / "runs" / "inpaint3d"
OUT = ROOT / "TFM_marcgarretabasora_M3" / "figures"

TEXTWIDTH = 17 / 2.54  # inches
C = {
    "diffusion": "#257de0",
    "heuristic": "#f47230",
    "published": "#00b894",  # CarveMix
    "real": "#191919",
    "naive": "#9c9c9c",
    "unchanged": "#9c9c9c",
}
LABEL = {
    "diffusion": "Diffusion",
    "heuristic": "Heuristic",
    "published": "CarveMix",
    "real": "Real",
    "naive": "Naive fill",
    "unchanged": "Unchanged",
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


def rows(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def load(path: Path):
    with open(path) as f:
        return json.load(f)


def panel(ax, letter: str) -> None:
    ax.text(
        -0.16,
        1.04,
        letter,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        color=INK,
    )


def titled(ax, letter: str, title: str) -> None:
    """Panel letter and title on one left-aligned line (for panels placed side by side)."""
    ax.set_title(rf"$\bf{{{letter}}}$   {title}", loc="left")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf")


def boxes(ax, data, pos, colors, width=0.22):
    """Thin box plots without outliers: median line, IQR box, whiskers at 5th-95th percentile."""
    b = ax.boxplot(
        data,
        positions=pos,
        widths=width,
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "white", "linewidth": 1.2},
        whiskerprops={"linewidth": 0.7},
        capprops={"linewidth": 0},
    )
    for patch, w1, w2, col in zip(
        b["boxes"], b["whiskers"][::2], b["whiskers"][1::2], colors, strict=False
    ):
        patch.set(facecolor=col, edgecolor=col, linewidth=0.6)
        w1.set_color(col)
        w2.set_color(col)
    return b


# --------------------------------------------------------------------------------------------
def fig_training() -> None:
    r = rows(RUNS / "log.csv")
    step = np.array([float(x["step"]) for x in r])
    loss = np.array([float(x["loss"]) for x in r])
    val = [(float(x["step"]), float(x["val_loss"])) for x in r if x["val_loss"]]
    k = 25
    smooth = np.convolve(loss, np.ones(k) / k, mode="valid")
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.2))
    ax.plot(step, loss, color=C["naive"], lw=0.4, alpha=0.5, label="Training (every 100 steps)")
    ax.plot(
        step[k - 1 :], smooth, color=INK, lw=1.0, label="Training (moving average, 2,500 steps)"
    )
    vs, vl = zip(*val, strict=False)
    ax.plot(vs, vl, color=C["diffusion"], lw=1.4, marker="o", ms=2.5, label="Validation")
    for s in (60_000, 120_000):
        ax.axvline(s, color=INK2, lw=0.6, ls=":")
        ax.text(
            s,
            0.9,
            f"{s // 1000}k",
            transform=ax.get_xaxis_transform(),
            ha="right",
            va="top",
            fontsize=7,
            color=INK2,
        )
    ax.set_yscale("log")
    ax.set_xlim(0, 123_000)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss (v-prediction MSE)")
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{int(v / 1000)}k"))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "inpaint_training")


# --------------------------------------------------------------------------------------------
KINDS = [("lesion", "New lesion"), ("rim", "Lesion shell"), ("healthy", "Healthy tissue")]


def fig_inpainting() -> None:
    r = rows(RES / "inpainting_final120k" / "per_region.csv")
    g = defaultdict(list)
    for x in r:
        g[(x["kind"], x["method"])].append(x)
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 3.9), sharex=True)
    for j, (ch, chname) in enumerate([("c0", "FLAIR"), ("c1", "T1")]):
        for i, (metric, ylab) in enumerate(
            [("mae", "MAE (z-units), lower is better"), ("ssim", "SSIM, higher is better")]
        ):
            ax = axes[i, j]
            for m, off in [("naive", -0.14), ("diffusion", 0.14)]:
                data = [[float(x[f"{metric}_{ch}"]) for x in g[(k, m)]] for k, _ in KINDS]
                boxes(ax, data, np.arange(3) + off, [C[m]] * 3)
            ax.set_xticks(range(3), [n for _, n in KINDS])
            ax.set_ylabel(ylab)
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(chname, fontweight="bold")
            if metric == "ssim":
                ax.set_ylim(0, 1)
            panel(ax, "ABCD"[2 * i + j])
    handles = [mpl.patches.Patch(color=C[m], label=LABEL[m]) for m in ("naive", "diffusion")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "inpaint_accuracy")


# --------------------------------------------------------------------------------------------
def roc(y: np.ndarray, s: np.ndarray):
    """ROC with tied scores grouped (one point per distinct threshold), so AUC equals the
    Mann-Whitney estimate with ties counted as one half."""
    thr = np.unique(s)[::-1]
    tpr = np.concatenate([[0], [(s[y] >= t).mean() for t in thr]])
    fpr = np.concatenate([[0], [(s[~y] >= t).mean() for t in thr]])
    return fpr, tpr, float(np.trapezoid(tpr, fpr))


def lesion_changes(path: Path):
    out = {}
    for ren, xs in _group(rows(path), "renderer").items():
        xs = [x for x in xs if x["kind"] != "new"]
        v0 = np.array([float(x["volume_before_mm3"]) for x in xs])
        out[ren] = {
            "kind": np.array([x["kind"] for x in xs]),
            "ins": 100 * np.array([float(x["inserted_change_mm3"]) for x in xs]) / v0,
            "thr": 100 * np.array([float(x["measured_change_thr_mm3"]) for x in xs]) / v0,
            "jac": 100 * np.array([float(x["measured_change_jac_mm3"]) for x in xs]) / v0,
        }
    return out


def _group(rs, key):
    g = defaultdict(list)
    for x in rs:
        g[x[key]].append(x)
    return g


def _roc_axes(ax, sets, rens, title, letter):
    """ROC curves for the detection of enlarging lesions (> 10 % inserted): Jacobian solid,
    intensity threshold dashed. Prints the AUCs so they can be checked against the tables."""
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.6, ls="--")
    print(title)
    for ren in rens:
        y = sets[ren]["ins"] > 10
        for meas, ls in [("jac", "-"), ("thr", (0, (3, 1.5)))]:
            fpr, tpr, auc = roc(y, sets[ren][meas])
            ax.plot(fpr, tpr, color=C[ren], lw=1.3 if meas == "jac" else 0.9, ls=ls)
            print(f"  {ren:9s} {meas}: AUC {auc:.3f} (n={len(y)}, enlarging={int(y.sum())})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("1 \u2212 specificity")
    ax.set_ylabel("Sensitivity")
    titled(ax, letter, title)


def _recovery_legend(fig, rens, y=1.0):
    handles = [mpl.lines.Line2D([], [], color=C[r], lw=1.6, label=LABEL[r]) for r in rens]
    handles += [
        mpl.lines.Line2D([], [], color=INK2, lw=1.3, label="Jacobian"),
        mpl.lines.Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 1.5)), label="Threshold"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, y))


def fig_recovery() -> None:
    """Main text: partial-volume growth (realistic range). Appendix: binary growth."""
    binary = lesion_changes(RES / "followup_final120k_grow05" / "per_lesion.csv")
    binary["published"] = lesion_changes(RES / "followup_baselines" / "per_lesion.csv")["published"]
    pv = lesion_changes(RES / "followup_final120k_pv" / "per_lesion.csv")

    # main figure: ROC and inserted vs measured growth, partial-volume growth
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.9), gridspec_kw={"wspace": 0.35})
    _roc_axes(axes[0], pv, ["heuristic", "diffusion"], "ROC, enlarging lesions", "A")
    ax = axes[1]
    for ren in ["heuristic", "diffusion"]:
        d = pv[ren]
        m = d["kind"] == "grow"
        ax.scatter(d["ins"][m], d["jac"][m], s=3, lw=0, color=C[ren], alpha=0.45, rasterized=True)
        ratio = np.median(d["jac"][m] / d["ins"][m])
        print(f"  pv {ren}: median measured/inserted for growing lesions {ratio:.3f}")
    ax.plot([0, 22], [0, 22], color=INK2, lw=0.6, ls="--")
    ax.axhline(10, color=INK2, lw=0.5, ls=":")
    ax.set_xlim(0, 22)
    ax.set_ylim(-4, 22)
    ax.set_xlabel("Inserted growth (%)")
    ax.set_ylabel("Measured growth, Jacobian (%)")
    titled(ax, "B", "Growing lesions")
    _recovery_legend(fig, ["heuristic", "diffusion"], y=1.08)
    save(fig, "change_recovery")

    # appendix figure: binary growth, 3 scatters and the ROC
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 5.4), gridspec_kw={"hspace": 0.45})
    lim = (-105, 400)
    for ax, ren, letter in zip(
        axes.flat[:3], ["heuristic", "published", "diffusion"], "ABC", strict=True
    ):
        d = binary[ren]
        ax.plot(lim, lim, color=INK2, lw=0.6, ls="--", zorder=1)
        ax.axhline(10, color=INK2, lw=0.5, ls=":")
        ax.axvline(10, color=INK2, lw=0.5, ls=":")
        ax.scatter(
            np.clip(d["ins"], *lim),
            np.clip(d["jac"], *lim),
            s=3,
            lw=0,
            color=C[ren],
            alpha=0.35,
            rasterized=True,
        )
        ax.set_xlim(lim)
        ax.set_ylim(-105, 250)
        ax.set_xlabel("Inserted change (%)")
        ax.set_ylabel("Measured change, Jacobian (%)")
        titled(ax, letter, LABEL[ren])
    _roc_axes(
        axes[1, 1], binary, ["heuristic", "published", "diffusion"], "ROC, enlarging lesions", "D"
    )
    _recovery_legend(fig, ["heuristic", "published", "diffusion"], y=1.03)
    save(fig, "change_recovery_binary")


# --------------------------------------------------------------------------------------------
def fig_paired() -> None:
    sets = [
        ("imaginem", "new", "ImaginEM test\nnew lesions"),
        ("openms", "new", "Open MS long.\nnew lesions"),
        ("openms", "decrease", "Open MS long.\nshrinking"),
        ("openms", "enlarging", "Open MS long.\nenlarging"),
    ]
    data = {}
    for ds, kind, _ in sets:
        rs = [
            x
            for x in rows(RES / "real_change_step_120000" / ds / "per_region.csv")
            if x["kind"] == kind and x["channel"] == "flair"
        ]
        g = _group(rs, "renderer")
        data[(ds, kind)] = {
            ren: {
                "mae": np.array([float(x["mae"]) for x in g[ren]]),
                "contrast": np.array([float(x["contrast_synth"]) for x in g[ren]]),
            }
            for ren in ("unchanged", "heuristic", "diffusion")
        }
        data[(ds, kind)]["floor"] = np.array([float(x["mae_floor"]) for x in g["heuristic"]])
        data[(ds, kind)]["real_contrast"] = np.array(
            [float(x["contrast_real"]) for x in g["heuristic"]]
        )

    fig, axes = plt.subplots(2, 1, figsize=(TEXTWIDTH, 4.2))
    rens = ["unchanged", "heuristic", "diffusion"]
    ax = axes[0]
    for i, (ds, kind, _) in enumerate(sets):
        d = data[(ds, kind)]
        boxes(ax, [d[r]["mae"] for r in rens], i + np.array([-0.25, 0, 0.25]), [C[r] for r in rens])
        f = np.median(d["floor"])
        ax.hlines(f, i - 0.4, i + 0.4, color=INK, lw=0.9, ls=(0, (2, 1.5)))
        ax.text(i + 0.41, f, "floor", fontsize=6, color=INK2, va="center")
    ax.set_xticks(range(4), [s[2] for s in sets])
    ax.set_ylabel("FLAIR MAE in region\n(z-units), lower is better")
    ax.set_ylim(0, 2.0)
    ax.grid(axis="x", visible=False)
    panel(ax, "A")

    ax = axes[1]
    crens = ["real", "heuristic", "diffusion"]
    for i, (ds, kind, _) in enumerate(sets):
        d = data[(ds, kind)]
        vals = [d["real_contrast"], d["heuristic"]["contrast"], d["diffusion"]["contrast"]]
        boxes(ax, vals, i + np.array([-0.25, 0, 0.25]), [C[r] for r in crens])
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(range(4), [s[2] for s in sets])
    ax.set_ylabel("FLAIR contrast vs.\nsurrounding ring (z-units)")
    ax.grid(axis="x", visible=False)
    panel(ax, "B")

    handles = [
        mpl.patches.Patch(color=C[r], label=LABEL[r])
        for r in ("unchanged", "real", "heuristic", "diffusion")
    ]
    handles[0].set_label("Unchanged (baseline copied)")
    handles[1].set_label("Real follow-up")
    handles.append(
        mpl.lines.Line2D(
            [], [], color=INK, lw=0.9, ls=(0, (2, 1.5)), label="Floor (two real scans)"
        )
    )
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.2)
    save(fig, "paired_realism")


# --------------------------------------------------------------------------------------------
ARMS = [
    ("real", "real (241)"),
    ("real25", "real25 (54)"),
    ("real25_heuristic", "real25 + heuristic"),
    ("real25_carvemix", "real25 + CarveMix"),
    ("real25_diffusion", "real25 + diffusion"),
    ("heuristic", "heuristic only"),
    ("carvemix", "CarveMix only"),
    ("diffusion", "diffusion only"),
]
ARM_COLOR = {
    "real": C["real"],
    "real25": C["naive"],
    "real25_heuristic": C["heuristic"],
    "heuristic": C["heuristic"],
    "real25_carvemix": C["published"],
    "carvemix": C["published"],
    "real25_diffusion": C["diffusion"],
    "diffusion": C["diffusion"],
}
TESTS = [("real_test", "ImaginEM test (77 pairs)"), ("msseg2", "MSSEG-2 (40 patients)")]


def _counts(path: Path) -> dict[str, np.ndarray]:
    return {
        x["case"]: np.array([float(x[k]) for k in ("tp_gt", "n_gt", "tp_pred", "n_pred")])
        for x in rows(path)
    }


def _pooled_f1(c: np.ndarray) -> np.ndarray:
    """c: (..., 4) summed counts -> pooled lesion-wise F1."""
    sens = c[..., 0] / np.maximum(c[..., 1], 1)
    prec = c[..., 2] / np.maximum(c[..., 3], 1)
    return np.where(sens + prec > 0, 2 * sens * prec / np.maximum(sens + prec, 1e-12), 0)


def fig_newlesion(n_boot: int = 5000) -> None:
    fig, axes = plt.subplots(
        1, 3, figsize=(TEXTWIDTH, 2.9), gridspec_kw={"width_ratios": [1, 1, 1.05], "wspace": 0.14}
    )
    ypos = np.arange(len(ARMS))[::-1].astype(float)
    ypos[5:] -= 0.5  # gap between the real/mixed and the synthetic-only arms
    for j, (test, title) in enumerate(TESTS):
        ax = axes[j]
        for (arm, _), y in zip(ARMS, ypos, strict=False):
            vals = []
            for sfx in ("", "_s1", "_s2"):
                p = RES / "newlesion" / f"{arm}{sfx}" / test / "summary.json"
                if p.exists():
                    vals.append(load(p)["pooled_f1"])
            col = ARM_COLOR[arm]
            ax.scatter(vals, [y] * len(vals), s=14, color=col, lw=0, alpha=0.55, zorder=3)
            if len(vals) > 1:
                m, sd = np.mean(vals), np.std(vals, ddof=1)
                ax.errorbar(
                    m, y, xerr=sd, fmt="none", ecolor=col, elinewidth=1.0, capsize=0, zorder=2
                )
                ax.scatter(
                    [m], [y], s=34, marker="D", color=col, edgecolor="white", lw=0.8, zorder=4
                )
        ax.set_xlim(0, 0.8)
        ax.set_xticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
        ax.set_ylim(ypos.min() - 0.7, ypos.max() + 0.7)
        ax.set_yticks(ypos, [a[1] for a in ARMS] if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Lesion-wise F1 (pooled)")
        titled(ax, "AB"[j], title)

    # C: paired bootstrap of the F1 gain over real25 (first seed), both test sets
    ax = axes[2]
    comp = ["real", "real25_heuristic", "real25_carvemix", "real25_diffusion"]
    rng = np.random.default_rng(0)
    yc = np.arange(len(comp))[::-1].astype(float)
    print("Paired bootstrap, F1 gain over real25 (seed 0):")
    for k, (test, _title) in enumerate(TESTS):
        base = _counts(RES / "newlesion" / "real25" / test / "per_case.csv")
        cases = sorted(base)
        idx = rng.integers(0, len(cases), size=(n_boot, len(cases)))
        B = np.stack([base[c] for c in cases])
        fb = _pooled_f1(B[idx].sum(1))
        for arm, y in zip(comp, yc, strict=False):
            other = _counts(RES / "newlesion" / arm / test / "per_case.csv")
            A = np.stack([other[c] for c in cases])
            delta = _pooled_f1(A.sum(0)) - _pooled_f1(B.sum(0))
            dist = _pooled_f1(A[idx].sum(1)) - fb
            lo, hi = np.percentile(dist, [2.5, 97.5])
            print(f"  {test:9s} {arm:17s} {delta:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            yy = y + (0.15 if k == 0 else -0.15)
            mk = "o" if k == 0 else "s"
            ax.errorbar(
                delta,
                yy,
                xerr=[[delta - lo], [hi - delta]],
                fmt=mk,
                ms=4,
                color=ARM_COLOR[arm],
                mfc=ARM_COLOR[arm] if k == 0 else "white",
                mew=1.0,
                elinewidth=1.0,
                capsize=0,
            )
    ax.axvline(0, color=INK2, lw=0.7)
    ax.set_yticks(yc, ["real (all)", "+ heuristic", "+ CarveMix", "+ diffusion"])
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(comp) - 0.4)
    ax.set_xlabel("ΔF1 vs. real25 (95 % CI)")
    titled(ax, "C", "Gain over real25, first seed")
    fig.legend(
        handles=[
            mpl.lines.Line2D(
                [], [], marker="o", ls="", color=INK2, alpha=0.55, ms=4, label="single seed"
            ),
            mpl.lines.Line2D(
                [],
                [],
                marker="D",
                ls="-",
                color=INK2,
                ms=5,
                mec="white",
                label="mean ± SD (3 seeds)",
            ),
            mpl.lines.Line2D([], [], marker="o", ls="", color=INK2, ms=4, label="ΔF1 on ImaginEM"),
            mpl.lines.Line2D(
                [], [], marker="s", ls="", color=INK2, mfc="white", ms=4, label="ΔF1 on MSSEG-2"
            ),
        ],
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.07),
    )
    save(fig, "newlesion_arms")


# --------------------------------------------------------------------------------------------
def fig_crosssec() -> None:
    arms = ARMS[:5]
    tests = [
        ("real_test", "ImaginEM test (77)"),
        ("mslesseg", "MSLesSeg test (22)"),
        ("openms", "Open MS (30)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 1.9), gridspec_kw={"wspace": 0.12})
    y = np.arange(len(arms))[::-1]
    for j, (test, title) in enumerate(tests):
        ax = axes[j]
        for (arm, _), yy in zip(arms, y, strict=False):
            vals = [
                load(RES / "crosssec" / f"xs_{arm}_s{s}" / test / "summary.json")["dice_mean"]
                for s in range(3)
            ]
            col = ARM_COLOR[arm]
            ax.scatter(vals, [yy] * 3, s=14, color=col, lw=0, alpha=0.55, zorder=3)
            ax.scatter(
                [np.mean(vals)],
                [yy],
                s=34,
                marker="D",
                color=col,
                edgecolor="white",
                lw=0.8,
                zorder=4,
            )
        ax.set_yticks(
            y, [a[1].replace(" (54)", "").replace(" (241)", "") for a in arms] if j == 0 else []
        )
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        titled(ax, "ABC"[j], title)
        ax.set_xlabel("Dice (mean per case)")
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    save(fig, "crosssec_arms")


FIGS = {
    "training": fig_training,
    "inpainting": fig_inpainting,
    "recovery": fig_recovery,
    "paired": fig_paired,
    "newlesion": fig_newlesion,
    "crosssec": fig_crosssec,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=list(FIGS), default=list(FIGS))
    ap.add_argument(
        "--results",
        type=Path,
        default=RES,
        help="results folder (e.g. results_1mm for the 1 mm rerun)",
    )
    ap.add_argument(
        "--runs",
        type=Path,
        default=ROOT / "runs" / "inpaint3d",
        help="generator run folder with log.csv (training figure)",
    )
    args = ap.parse_args()
    RES, RUNS = args.results, args.runs
    for name in args.only:
        FIGS[name]()
