"""Write the LaTeX tables of the Results chapter and of the appendix from the result files.

Every number in these tables is computed here from `results/` (or another results folder); none
is typed by hand, so the tables of the thesis can be regenerated after any rerun:

    uv run python -I scripts/make_tables.py                      # native-resolution results
    uv run python -I scripts/make_tables.py --results results_1mm --tag final1mm \
        --published results_1mm/followup_final1mm_grow05_published \
        --out TFM_marcgarretabasora_M3/tables_1mm
    uv run python -I scripts/make_tables.py --diff TFM_marcgarretabasora_M3/tables_native

`--diff DIR` compares the generated tables with those in DIR cell by cell and lists the cells that
changed, i.e. the places of the text that quote numbers and must be re-read.

Conventions (stated in the captions, so the reader can check them):
  * central values are medians over regions or lesions, except where "mean +- SD over seeds";
  * bold marks the best value of a column among the compared methods at the displayed precision
    and implies no significance; it is omitted when all values tie;
  * $p$-values are two-sided and unadjusted; KS: two-sample Kolmogorov-Smirnov;
  * every table has a provenance record (source files and their SHA-256) in
    <out>/provenance.json, and the consistency checks at the end of the run must all pass.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

from synthsel.evaluation import longitudinal as ev

ROOT = Path(__file__).resolve().parents[1]

_USED: set[Path] = set()
CHECKS: list[tuple[bool, str]] = []


def check(ok: bool, msg: str) -> None:
    CHECKS.append((bool(ok), msg))


def J(path: Path):
    _USED.add(path)
    with open(path) as f:
        return json.load(f)


def R(path: Path) -> list[dict]:
    _USED.add(path)
    with open(path) as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ number formatting
def neg(s: str, x: float) -> str:
    """Typeset a negative number with a proper minus sign (not for -0.00)."""
    return (
        f"${s}$" if s.startswith("-") and float(s) != 0 else s.lstrip("-") if float(s) == 0 else s
    )


def fd(x: float, d: int = 2) -> str:
    s = f"{x:.{d}f}"
    if float(s) == 0:
        return s.lstrip("-")
    return f"${s}$" if s.startswith("-") else s


def fx(x: float) -> str:
    """Adaptive precision for proportions: three decimals when two would hide a non-zero value
    (< 0.005) or round a value below 1 up to 1.00."""
    r2 = round(x, 2)
    if (x != 0 and r2 == 0) or (abs(x) < 1 and abs(r2) == 1):
        return fd(x, 3)
    return fd(x, 2)


def fp(p: float) -> str:
    if p < 1e-3:
        return f"$<10^{{{-math.floor(-math.log10(p))}}}$"
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def pmax(p: float) -> str:
    """Upper bound for a family of p-values: 'p < 10^-k'."""
    return f"$p<10^{{{-math.floor(-math.log10(p))}}}$" if p < 1e-3 else f"$p={p:.3f}$"


def bold(s: str, on: bool) -> str:
    return rf"\underline{{{s}}}" if on else s


def best_flags(vals: list[float], higher: bool, d: int = 2) -> list[bool]:
    """Flags of the best value at the displayed precision; none when every value ties."""
    shown = [round(v, d) for v in vals]
    if len(set(shown)) == 1:
        return [False] * len(vals)
    b = max(shown) if higher else min(shown)
    return [s == b for s in shown]


def med(xs) -> float:
    return float(np.median(np.asarray(list(xs), float)))


def auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(mannwhitneyu(s[y], s[~y]).statistic / (y.sum() * (~y).sum()))


SHORT = {
    "tab:inpaint": "Inpainting accuracy on the test split",
    "tab:recovery": "Change recovery, binary growth",
    "tab:realism": "Realism of synthetic new lesions",
    "tab:pv": "Change recovery, partial-volume growth",
    "tab:paired": "Paired realism inside real change regions",
    "tab:newlesion": "New-lesion segmentation on real data (first seed)",
    "tab:seeds": "New-lesion segmentation with scarce real data (three seeds)",
    "tab:realism-diff": "Realism of new lesions on 30 pairs (rule-based and synthSEL)",
    "tab:fill": "Filling healthy tissue: comparison with established methods",
    "tab:resample": "Effect of RePaint resampling",
    "tab:coherence": "3D coherence of the repainted regions",
    "tab:multisite": "Inpainting accuracy after multi-site fine-tuning",
    "tab:crosssec": "Cross-sectional lesion segmentation",
    "tab:tests": "Paired tests between segmentation arms",
    "tab:filling": "Lesion filling against a lesion-free reference",
}


def table(caption: str, label: str, colspec: str, body: list[str], resize: bool = False) -> str:
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering\small",
        rf"\caption[{SHORT[label]}]{{{caption}}}",
        rf"\label{{{label}}}",
    ]
    if resize:
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(rf"\begin{{tabular}}{{{colspec}}}")
    lines += [r"\toprule", *body, r"\bottomrule", r"\end{tabular}" + ("}" if resize else "")]
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ sources
class Src:
    def __init__(self, a: argparse.Namespace):
        self.res = a.results
        self.tag = a.tag
        self.steps = a.steps
        self.growth = a.growth
        self.pv = a.pv
        self.published = a.published
        self.paired = a.paired

    def d(self, name: str) -> Path:
        p = self.res / name
        if not p.exists():
            raise SystemExit(f"missing results folder: {p}")
        return p

    def first(self, *names: str) -> Path:
        for n in names:
            if (self.res / n).exists():
                return self.res / n
        raise SystemExit(f"none of these results folders exists in {self.res}: {names}")


KINDS = [("lesion", "New lesion"), ("rim", "Lesion shell"), ("healthy", "Healthy tissue")]


def by_kind_method(rows: list[dict]) -> dict:
    g: dict = defaultdict(list)
    for r in rows:
        g[(r["kind"], r["method"])].append(r)
    return g


# ------------------------------------------------------------------ tables
def t_inpaint(s: Src) -> str:
    rows = R(s.d(f"inpainting_{s.tag}") / "per_region.csv")
    g = by_kind_method(rows)
    mets = [("mae", False), ("psnr", True), ("ssim", True)]
    ps, allbetter, n = [], True, {len(g[(k, "diffusion")]) for k, _ in KINDS}
    body = [
        r"& & \multicolumn{3}{c}{FLAIR} & \multicolumn{3}{c}{T1} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Region & Method & MAE $\downarrow$ & PSNR $\uparrow$ & SSIM $\uparrow$ & "
        r"MAE $\downarrow$ & PSNR $\uparrow$ & SSIM $\uparrow$ \\",
        r"\midrule",
    ]
    for i, (k, name) in enumerate(KINDS):
        a, b = g[(k, "diffusion")], g[(k, "naive")]
        check(
            [x["voxels"] for x in a] == [x["voxels"] for x in b],
            f"inpaint {k}: diffusion and naive rows refer to the same regions",
        )
        med_d, med_n = {}, {}
        for c in ("c0", "c1"):
            for m, hi in mets:
                key = f"{m}_{c}"
                x = np.array([float(r[key]) for r in a])
                y = np.array([float(r[key]) for r in b])
                med_d[key], med_n[key] = float(np.median(x)), float(np.median(y))
                ps.append(float(wilcoxon(x, y).pvalue))
                allbetter &= med_d[key] > med_n[key] if hi else med_d[key] < med_n[key]
        keys = [f"{m}_{c}" for c in ("c0", "c1") for m, _ in mets]
        for meth, md, lab in (("naive", med_n, "Naive"), ("diffusion", med_d, "synthSEL")):
            cells = []
            for key in keys:
                hi = not key.startswith("mae")
                fl = best_flags([med_n[key], med_d[key]], hi)
                cells.append(
                    bold(
                        fd(md[key], 1 if key.startswith("psnr") else 2),
                        fl[1 if meth == "diffusion" else 0],
                    )
                )
            first = rf"\multirow{{2}}{{*}}{{{name}}}" if meth == "naive" else ""
            body.append(f"{first} & {lab} & " + " & ".join(cells) + r" \\")
        if i < 2:
            body.append(r"\midrule")
    check(allbetter, "inpaint: diffusion better than naive in every kind, contrast and metric")
    claim = (
        "synthSEL beats the naive fill in every cell "
        f"(Wilcoxon, largest {pmax(max(ps))}, {len(ps)} tests)."
        if allbetter
        else "The diffusion model is NOT better in every cell (see the table)."
    )
    cap = (
        f"Inpainting accuracy in the repainted region, test split ({n.pop()} regions per kind, "
        f"final model). Median over regions; MAE in z-units. Underlined: best of the two. {claim}"
    )
    return table(cap, "tab:inpaint", r"@{}ll ccc ccc@{}", body)


def t_fill(s: Src) -> str:
    """Healthy tissue filled by four methods (known answer) and real lesions removed (no answer)."""
    rows = R(s.d(f"inpainting_{s.tag}_fill") / "per_region.csv")
    meths = [("naive", "Naive"), ("heuristic", "Rule-based"), ("niftyseg", "NiftySeg"),
             ("diffusion", "synthSEL")]
    for kind in ("healthy", "removal"):
        have = {r["method"] for r in rows if r["kind"] == kind}
        check(
            {m for m, _ in meths} <= have,
            f"fill {kind}: all four methods present (found {sorted(have)})",
        )

    def per_item(kind: str, m: str) -> dict:
        return {r["item"]: r for r in rows if r["kind"] == kind and r["method"] == m}

    body = [
        r"& \multicolumn{2}{c}{FLAIR} & \multicolumn{2}{c}{T1} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Method & MAE $\downarrow$ & SSIM $\uparrow$ & MAE $\downarrow$ & SSIM $\uparrow$ \\",
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Healthy tissue (real image known)}} \\",
    ]
    items = set.intersection(*[set(per_item("healthy", m)) for m, _ in meths])
    n_h = len(items)
    keys = ["mae_c0", "ssim_c0", "mae_c1", "ssim_c1"]
    vals = {m: {k: [float(per_item("healthy", m)[i][k]) for i in sorted(items)] for k in keys}
            for m, _ in meths}
    med_h = {m: [med(vals[m][k]) for k in keys] for m, _ in meths}
    flags = [best_flags([med_h[m][j] for m, _ in meths], not keys[j].startswith("mae"))
             for j in range(4)]
    ps = []
    for i, (m, lab) in enumerate(meths):
        body.append(
            lab + " & " + " & ".join(bold(fd(med_h[m][j]), flags[j][i]) for j in range(4)) + r" \\"
        )
        if m != "diffusion":
            ps += [float(wilcoxon(vals["diffusion"][k], vals[m][k]).pvalue) for k in keys]
    better = all(
        (med_h["diffusion"][j] < min(med_h[m][j] for m, _ in meths if m != "diffusion"))
        if keys[j].startswith("mae")
        else (med_h["diffusion"][j] > max(med_h[m][j] for m, _ in meths if m != "diffusion"))
        for j in range(4)
    )
    check(True, "fill: diffusion best in every healthy cell" if better else
          "fill: NOTE diffusion is not best in every healthy cell (text must say so)")
    ritems = set.intersection(*[set(per_item("removal", m)) for m, _ in meths])
    n_r = len(ritems)
    rk = ["residual_contrast_flair", "texture_ratio_flair", "residual_contrast_t1",
          "texture_ratio_t1"]
    rmed = {m: [med([float(per_item("removal", m)[i][k]) for i in sorted(ritems)]) for k in rk]
            for m, _ in meths}
    real_c = [med([float(per_item("removal", "naive")[i][f"lesion_contrast_{c}"])
                   for i in sorted(ritems)]) for c in ("flair", "t1")]
    body += [
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Real lesions removed (target: no residual contrast, "
        r"texture ratio 1)}} \\",
        r"& \multicolumn{2}{c}{FLAIR} & \multicolumn{2}{c}{T1} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Method & Residual & Texture & Residual & Texture \\",
    ]
    rflags = []
    for j in range(4):
        v = [rmed[m][j] for m, _ in meths]
        tgt = [abs(x) if j % 2 == 0 else abs(x - 1) for x in v]
        rflags.append(best_flags(tgt, False))
    for i, (m, lab) in enumerate(meths):
        body.append(
            lab + " & " + " & ".join(bold(fd(rmed[m][j]), rflags[j][i]) for j in range(4)) + r" \\"
        )
    cap = (
        f"Filling healthy tissue and removing lesions: synthSEL against three fills "
        f"(naive, rule-based, NiftySeg~\\cite{{prados2016}}). Top: {n_h} healthy test regions, MAE "
        f"in z-units (synthSEL vs.\\ each: Wilcoxon, largest {pmax(max(ps))}). Bottom: {n_r} real "
        f"lesions replaced, with no true answer: difference from the surrounding ring (lesions: "
        f"{fd(real_c[0])} FLAIR, {fd(real_c[1])} T1) and spread ratio inside/outside. "
        f"Underlined: best."
    )
    return table(cap, "tab:fill", r"@{}l cc cc@{}", body)


def same_stable_txt(same: bool, who: str) -> str:
    who = "both renderers" if who == "both" else f"the {who} renderers"
    if same:
        return f"same lesion-steps for {who}"
    return (
        f"the growing and shrinking lesions are the same for {who}; the stable "
        f"controls (up to 15 per pair and step) are independent random samples for each "
        f"renderer"
    )


def lesion_changes(path: Path) -> dict:
    """Per renderer: lesion-steps keyed by (pair, step, lesion), the enlarging truth (inserted
    change > 10 % of the baseline volume) and the statistics recomputed from per_lesion.csv with
    the evaluator's own functions (summary.json files written by older versions of the evaluator
    are not trusted; they are only compared)."""
    out = {}
    g: dict = defaultdict(list)
    for r in R(path):
        g[r["renderer"]].append(r)
    for ren, xs in g.items():
        xs = [x for x in xs if x["kind"] != "new"]
        v0 = np.array([float(x["volume_before_mm3"]) for x in xs])
        ins = np.array([float(x["inserted_change_mm3"]) for x in xs])
        meas = {
            m: np.array([float(x[f"measured_change_{m}_mm3"]) for x in xs]) for m in ("thr", "jac")
        }
        out[ren] = {
            "pairs": len({x["pair"] for x in xs}),
            "n": len(xs),
            "y": ins > 0.10 * v0,
            "key": {
                (x["pair"], x["step"], x["lesion"]): (
                    x["kind"],
                    round(float(x["volume_before_mm3"]), 6),
                    round(float(x["inserted_change_mm3"]), 6),
                )
                for x in xs
            },
            "rel": {m: meas[m] / v0 for m in meas},
            "agreement": {m: ev.change_agreement(ins, meas[m]) for m in meas},
            "detection": {m: ev.detection_table(ins, meas[m], v0) for m in meas},
        }
    return out


def changing(c: dict) -> dict:
    return {k: v for k, v in c["key"].items() if v[0] != "stable"}


def stable(c: dict) -> dict:
    return {k: v for k, v in c["key"].items() if v[0] == "stable"}


def compare_summary(ch: dict, summ: dict, where: str) -> None:
    """Compare statistics recomputed from per_lesion.csv with those stored in summary.json."""
    for ren, sm in summ.items():
        if ren not in ch:
            continue
        ok = all(
            abs(ch[ren]["agreement"][m][k] - sm[f"agreement_{m}"][k]) < 1e-6
            for m in ("thr", "jac")
            for k in ("bias_mm3", "slope", "pearson_r")
        ) and all(
            abs(ch[ren]["detection"][m][k] - sm[f"detection_{m}"][k]) < 1e-9
            for m in ("thr", "jac")
            for k in ("sensitivity", "specificity", "kappa")
        )
        if ok:
            check(True, f"{where}/{ren}: summary.json agrees with per_lesion.csv")
        else:
            print(
                f"NOTE: {where}/{ren}: summary.json is stale (written by an older evaluator); "
                f"statistics recomputed from per_lesion.csv"
            )


def recovery_rows(ch: dict, ren: str, name: str, multirow: bool) -> list[str]:
    rows = []
    for j, (m, lab) in enumerate((("thr", "Threshold"), ("jac", "Jacobian"))):
        a, d = ch[ren]["agreement"][m], ch[ren]["detection"][m]
        cells = [
            fd(a["bias_mm3"], 1),
            f"{fd(a['loa_low_mm3'], 0)} to {fd(a['loa_high_mm3'], 0)}",
            fx(a["slope"]),
            fx(a["pearson_r"]),
            fx(d["sensitivity"]),
            fx(d["specificity"]),
            fx(d["kappa"]),
            fx(auc(ch[ren]["y"], ch[ren]["rel"][m])),
        ]
        first = rf"\multirow{{2}}{{*}}{{{name}}}" if j == 0 and multirow else ""
        rows.append(f"{first} & {lab} & " + " & ".join(cells) + r" \\")
    return rows


REC_HEAD = [
    r"Renderer & Measurement & Bias (mm$^3$) & LoA (mm$^3$) & Slope & $r$ & Sens. & Spec. "
    r"& $\kappa$ & AUC \\",
    r"\midrule",
]


def t_recovery(s: Src) -> str:
    own = s.d(f"followup_{s.tag}_grow05")
    ch = lesion_changes(own / "per_lesion.csv")
    compare_summary(ch, J(own / "summary.json"), "recovery/own")
    pub_dir = Path(s.published) if s.published else s.d("followup_baselines")
    if not pub_dir.exists():
        raise SystemExit(f"missing CarveMix follow-ups results: {pub_dir} (use --published)")
    pch = lesion_changes(pub_dir / "per_lesion.csv")
    compare_summary(pch, J(pub_dir / "summary.json"), "recovery/published")
    ch["published"] = pch["published"]
    # the changing lesions must not depend on the renderer; stable controls may be sampled apart
    for r in ("diffusion", "published"):
        check(
            changing(ch[r]) == changing(ch["heuristic"]),
            f"recovery: {r} and heuristic growing and shrinking lesion-steps are identical",
        )
        check(
            Counter(k[:2] for k in stable(ch[r]))
            == Counter(k[:2] for k in stable(ch["heuristic"])),
            f"recovery: {r} and heuristic have as many stable controls per pair and step",
        )
    same_stable = all(stable(ch[r]) == stable(ch["heuristic"]) for r in ("diffusion", "published"))
    check(
        all(
            abs(pch["heuristic"]["agreement"][m][k] - ch["heuristic"]["agreement"][m][k]) < 1e-6
            for m in ("thr", "jac")
            for k in ("bias_mm3", "slope", "pearson_r")
        ),
        "recovery: heuristic results identical in the two independent runs",
    )
    body = list(REC_HEAD)
    for i, (ren, name) in enumerate(
        (("heuristic", "Rule-based"), ("published", "Published"), ("diffusion", "synthSEL"))
    ):
        body += recovery_rows(ch, ren, name, True)
        if i < 2:
            body.append(r"\midrule")
    n, npair, ne = ch["heuristic"]["n"], ch["heuristic"]["pairs"], int(ch["heuristic"]["y"].sum())
    nn = f"{n:,}".replace(",", "{,}")
    cap = (
        f"Inserted against measured per-lesion volume change ({nn} lesion-steps on {npair} test "
        f"baselines, growth {s.growth}\\,mm/step). Bias, limits of agreement (LoA), slope and $r$: "
        f"measured against inserted change. Sensitivity, specificity, $\\kappa$ and AUC: "
        f"detection of enlarging lesions (inserted change $>$10\\,\\%; {ne} lesion-steps)."
    )
    return table(cap, "tab:recovery", r"@{}ll cccc cccc@{}", body)


def t_pv(s: Src) -> str:
    own = s.d(f"followup_{s.tag}_pv")
    ch = lesion_changes(own / "per_lesion.csv")
    compare_summary(ch, J(own / "summary.json"), "pv")
    check(
        changing(ch["heuristic"]) == changing(ch["diffusion"]),
        "pv: same growing and shrinking lesion-steps for both renderers",
    )
    check(
        Counter(k[:2] for k in stable(ch["heuristic"]))
        == Counter(k[:2] for k in stable(ch["diffusion"])),
        "pv: same number of stable controls per pair and step",
    )
    same_stable = stable(ch["heuristic"]) == stable(ch["diffusion"])
    body = list(REC_HEAD)
    for i, (ren, name) in enumerate((("heuristic", "Rule-based"), ("diffusion", "synthSEL"))):
        body += recovery_rows(ch, ren, name, True)
        if i == 0:
            body.append(r"\midrule")
    n, npair, ne = ch["heuristic"]["n"], ch["heuristic"]["pairs"], int(ch["heuristic"]["y"].sum())
    nn = f"{n:,}".replace(",", "{,}")
    cap = (
        f"Change recovery with partial-volume growth ({s.pv}\\,\\% per step; {nn} lesion-steps on "
        f"{npair} test baselines per renderer, {ne} enlarging). Columns as in "
        f"Table~\\ref{{tab:recovery}}."
    )
    return table(cap, "tab:pv", r"@{}ll cccc cccc@{}", body)


DESC = [
    ("flair_contrast", "FLAIR contrast", 2),
    ("t1_contrast", "T1 contrast", 2),
    ("flair_cv", r"FLAIR coeff.\ of variation", 2),
    ("edge_sharpness", "Edge sharpness", 2),
    ("volume_mm3", r"Volume (mm$^3$)", 0),
]


def realism_cells(summs: list[dict], star: bool) -> tuple[list[str], int, int]:
    """Rows of a realism table: real median, then (median, KS) per renderer."""
    rows = []
    n_real = n_syn = None
    for key, lab, dec in DESC:
        recs = [sm["realism_new_lesions"][key] for sm in summs]
        check(
            len({round(r["real_median"], 9) for r in recs}) == 1
            and len({r["n_real"] for r in recs}) == 1,
            f"realism {key}: same real reference for every renderer",
        )
        n_real, n_syn = recs[0]["n_real"], recs[0]["n_synth"]
        fl = best_flags([r["ks"] for r in recs], False)
        cells = [fd(recs[0]["real_median"], dec)]
        for r, f in zip(recs, fl, strict=True):
            mark = "$^{*}$" if star and r["ks_p"] < 0.01 else ""
            cells += [fd(r["synth_median"], dec), bold(fd(r["ks"], 2), f) + mark]
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    return rows, n_real, n_syn


def t_realism(s: Src) -> str:
    own = J(s.d(f"followup_{s.tag}_grow05") / "summary.json")
    pub = Path(s.published) if s.published else s.d("followup_baselines")
    ps = J(pub / "summary.json")
    # CarveMix only as comparator (the published method); the rule-based renderer is in the
    # appendix table realism-diff
    rows, n_real, n_syn = realism_cells([ps["published"], own["diffusion"]], True)
    body = [
        r"& Real & \multicolumn{2}{c}{CarveMix} & \multicolumn{2}{c}{synthSEL} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"Descriptor & median & median & KS & median & KS \\",
        r"\midrule",
        *rows,
    ]
    cap = (
        f"Realism of synthetic new lesions against real ones in the same ImaginEM test pairs: "
        f"medians and Kolmogorov--Smirnov statistic (KS); {n_syn} synthetic lesions per "
        f"renderer, {n_real} real. Contrasts in z-units against a surrounding ring. Underlined: "
        f"lowest KS; $^{{*}}$ $p<0.01$."
    )
    return table(cap, "tab:realism", r"@{}l c cc cc@{}", body)


def t_realism_diff(s: Src) -> str:
    d = s.first(f"followup_{s.tag}_grow01", f"followup_{s.tag}")
    summ = J(d / "summary.json")
    rows, n_real, n_syn = realism_cells([summ["heuristic"], summ["diffusion"]], False)
    allsig = all(
        summ[r]["realism_new_lesions"][k]["ks_p"] < 0.01
        for r in ("heuristic", "diffusion")
        for k, _, _ in DESC
    )
    if not allsig:
        rows, n_real, n_syn = realism_cells([summ["heuristic"], summ["diffusion"]], True)
    npair = len({r["pair"] for r in R(d / "per_lesion.csv")})
    body = [
        r"& Real & \multicolumn{2}{c}{Rule-based} & \multicolumn{2}{c}{synthSEL} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"Descriptor & median & median & KS & median & KS \\",
        r"\midrule",
        *rows,
    ]
    tail = r" All KS tests $p<0.01$." if allsig else r" $^{*}$ $p<0.01$."
    cap = (
        f"Realism of new lesions by the rule-based renderer and synthSEL on the same masks, "
        f"against real ones ({npair} pairs; {n_syn} synthetic, {n_real} real lesions). Median "
        f"and KS; bold: lowest KS.{tail}"
    )
    return table(cap, "tab:realism-diff", r"@{}l c cc cc@{}", body)


def t_paired(s: Src) -> str:
    base = s.paired if s.paired else s.first(f"real_change_{s.tag}", "real_change_step_120000")
    sets = [
        ("imaginem", "new", "ImaginEM test", "New lesion"),
        ("openms", "new", "Open MS long.", "New lesion"),
        ("openms", "decrease", None, "Shrinking"),
        ("openms", "enlarging", None, "Enlarging"),
    ]
    body = [
        r"& & & \multicolumn{5}{c}{FLAIR MAE $\downarrow$} & \multicolumn{3}{c}{FLAIR contrast} \\",
        r"\cmidrule(lr){4-8}\cmidrule(lr){9-11}",
        r"Dataset & Change & $n$ & Unchanged & Rule-based & synthSEL & Floor & $p$ & Real "
        r"& Rule-based & synthSEL \\",
        r"\midrule",
    ]
    cache: dict = {}
    for i, (ds, kind, dsname, chname) in enumerate(sets):
        sm = cache.setdefault(ds, J(Path(base) / ds / "summary.json"))[f"{kind}/flair"]
        mh, md = sm["heuristic"]["mae_median"], sm["diffusion"]["mae_median"]
        ch, cd, cr = (
            sm["heuristic"]["contrast_synth_median"],
            sm["diffusion"]["contrast_synth_median"],
            sm["contrast_real_median"],
        )
        fm = best_flags([mh, md], False)
        fc = [abs(ch - cr) < abs(cd - cr), abs(cd - cr) < abs(ch - cr)]
        if round(ch, 2) == round(cd, 2):
            fc = [False, False]
        if i == 0:
            first = dsname
        elif i == 1:
            first = rf"\multirow{{3}}{{*}}{{{dsname}}}"
        else:
            first = ""
        cells = [
            fd(sm["unchanged"]["mae_median"]),
            bold(fd(mh), fm[0]),
            bold(fd(md), fm[1]),
            fd(sm["mae_floor_median"]),
            fp(sm["wilcoxon_mae_diffusion_vs_heuristic_p"]),
            fd(cr),
            bold(fd(ch), fc[0]),
            bold(fd(cd), fc[1]),
        ]
        body.append(f"{first} & {chname} & {sm['regions']} & " + " & ".join(cells) + r" \\")
        if i == 0:
            body.append(r"\midrule")
    cap = (
        "Paired realism inside real change regions (FLAIR, z-units, medians over regions). Left: "
        "MAE between rendered and real follow-up; ``unchanged'' copies the baseline, ``floor'' is "
        "the real scan-to-scan difference. Right: contrast against a surrounding ring. $p$: "
        "Wilcoxon, synthSEL vs.\\ rule-based. Underlined: best of the two renderers."
    )
    return table(cap, "tab:paired", r"@{}l l r ccccc ccc@{}", body, resize=True)


ARMS = [
    ("real", "real"),
    ("real25", "real25"),
    ("real25_heuristic", "real25 + rule-based"),
    ("real25_carvemix", "real25 + CarveMix"),
    ("real25_diffusion", "real25 + synthSEL"),
    ("heuristic", "rule-based only"),
    ("carvemix", "CarveMix only"),
    ("diffusion", "synthSEL only"),
]
TESTS = [("real_test", "ImaginEM test", "pairs"), ("msseg2", "MSSEG-2", "patients")]


def t_newlesion(s: Src) -> str:
    nl = s.d("newlesion")
    data = {a: {t: J(nl / a / t / "summary.json") for t, _, _ in TESTS} for a, _ in ARMS}
    ncase = {a: data[a]["real_test"]["arm"]["n_cases"] for a, _ in ARMS}
    ntest = {t: int(data["real"][t]["cases"]) for t, _, _ in TESTS}
    f1 = {t: best_flags([data[a][t]["pooled_f1"] for a, _ in ARMS], True) for t, _, _ in TESTS}
    dc = {t: best_flags([data[a][t]["dice_mean"] for a, _ in ARMS], True) for t, _, _ in TESTS}
    body = [
        r"& "
        + " & ".join(rf"\multicolumn{{5}}{{c}}{{{n} ({ntest[t]} {u})}}" for t, n, u in TESTS)
        + r" \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
        "Arm & " + " & ".join(["F1 & Sens. & Prec. & Dice & FP"] * 2) + r" \\",
        r"\midrule",
    ]
    for i, (a, lab) in enumerate(ARMS):
        cells = []
        for t, _, _ in TESTS:
            d = data[a][t]
            cells += [
                bold(fd(d["pooled_f1"]), f1[t][i]),
                fd(d["pooled_sensitivity"]),
                fd(d["pooled_precision"]),
                bold(fd(d["dice_mean"]), dc[t][i]),
                fd(d["fp_mean"], 1),
            ]
        body.append(f"{lab} ({int(ncase[a])}) & " + " & ".join(cells) + r" \\")
        if i == 4:
            body.append(r"\midrule")
    cap = (
        "New-lesion segmentation on real data (first seed). F1, sensitivity and precision are "
        "lesion-wise, pooled over cases; Dice is per case; FP: false-positive lesions per case. "
        "Training cases in brackets. Underlined: best F1 and Dice per test set."
    )
    return table(cap, "tab:newlesion", r"@{}l ccccc ccccc@{}", body)


def over_seeds(base: Path, arm: str, test: str, key: str, prefix: str = "") -> np.ndarray:
    v = [J(base / f"{prefix}{arm}{sfx}" / test / "summary.json")[key] for sfx in ("", "_s1", "_s2")]
    return np.array(v)


def t_seeds(s: Src) -> str:
    nl = s.d("newlesion")
    arms = ARMS[:5]
    st = {
        (a, t, k): over_seeds(nl, a, t, k)
        for a, _ in arms
        for t, _, _ in TESTS
        for k in ("pooled_f1", "dice_mean")
    }
    check(all(len(v) == 3 for v in st.values()), "seeds: three seeds for each of the five arms")
    body = [
        r"& \multicolumn{2}{c}{ImaginEM test ("
        + str(int(J(nl / "real/real_test/summary.json")["cases"]))
        + r" pairs)} & \multicolumn{2}{c}{MSSEG-2 ("
        + str(int(J(nl / "real/msseg2/summary.json")["cases"]))
        + r" patients)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Arm & F1 & Dice & F1 & Dice \\",
        r"\midrule",
    ]
    cols = [(t, k) for t, _, _ in TESTS for k in ("pooled_f1", "dice_mean")]
    flags = {c: best_flags([st[(a, *c)].mean() for a, _ in arms], True, 3) for c in cols}
    for i, (a, lab) in enumerate(arms):
        cells = []
        for c in cols:
            v = st[(a, *c)]
            cells.append(bold(f"{v.mean():.3f}", flags[c][i]) + rf" $\pm$ {v.std(ddof=1):.3f}")
        body.append(f"{lab} & " + " & ".join(cells) + r" \\")
    cap = (
        "New-lesion segmentation with scarce real data: lesion-wise F1 and Dice, mean $\\pm$ SD "
        "over three seeds (the seed also picks the 25\\,\\% of patients). Underlined: highest "
        "mean."
    )
    return table(cap, "tab:seeds", r"@{}l cc cc@{}", body)


def t_resample(s: Src) -> str:
    base = by_kind_method(R(s.d(f"inpainting_{s.tag}") / "per_region.csv"))
    res = by_kind_method(R(s.d(f"inpainting_{s.tag}_resample2") / "per_region.csv"))
    n_tot = sum(len(base[(k, "diffusion")]) for k, _ in KINDS)
    check(
        n_tot == sum(len(res[(k, "diffusion")]) for k, _ in KINDS),
        "resample: same number of regions in both runs",
    )
    body = [
        r"& \multicolumn{2}{c}{New lesion} & \multicolumn{2}{c}{Lesion shell} & "
        r"\multicolumn{2}{c}{Healthy tissue} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Resampling & FLAIR & T1 & FLAIR & T1 & FLAIR & T1 \\",
        r"\midrule",
    ]
    mm = {}
    for tag, g in (("base", base), ("res", res)):
        for k, _ in KINDS:
            for c in ("c0", "c1"):
                mm[(tag, k, c)] = (
                    med([r[f"mae_{c}"] for r in g[(k, "diffusion")]]),
                    med([r[f"ssim_{c}"] for r in g[(k, "diffusion")]]),
                )
    for tag, lab in (("base", "None (main)"), ("res", "Two passes")):
        cells = []
        for k, _ in KINDS:
            for c in ("c0", "c1"):
                m, ss = mm[(tag, k, c)]
                om, os_ = mm[("res" if tag == "base" else "base", k, c)]
                fm = round(m, 2) < round(om, 2)
                fs = round(ss, 2) > round(os_, 2)
                cells.append(f"{bold(fd(m), fm)} / {bold(fd(ss), fs)}")
        body.append(f"{lab} & " + " & ".join(cells) + r" \\")
    cap = (
        f"Effect of RePaint resampling (two passes per denoising step) on inpainting accuracy, "
        f"same {n_tot} test regions as Table~\\ref{{tab:inpaint}}. Median MAE (z-units) / SSIM. "
        f"Underlined: strictly better at the displayed precision."
    )
    return table(cap, "tab:resample", r"@{}l cc cc cc@{}", body)


def coherence(rows: list[dict], kind: str, method: str) -> dict:
    rr = [r for r in rows if r["kind"] == kind and r["method"] == method]
    out: dict = {"n": len(rr), "cell": {}, "excess": [], "p": []}
    for c in (0, 1):
        for w in ("in", "bd"):
            q = np.array(
                [
                    [
                        float(r[f"{w}_{a}_c{c}"]) / max(float(r[f"real_{w}_{a}_c{c}"]), 1e-8)
                        for a in range(3)
                    ]
                    for r in rr
                ]
            )
            q = q[np.isfinite(q).all(1) & (q > 0).all(1)]
            if len(q) == 0:
                out["cell"][(c, w)] = (None, 0)
                continue
            out["cell"][(c, w)] = (float(np.median(q, 0).mean()), len(q))
            e = q[:, 2] / q[:, :2].mean(1)
            lx = np.log(e)
            out["excess"].append(float(np.median(e)))
            out["p"].append(float(wilcoxon(lx).pvalue) if np.any(lx != 0) else 1.0)
    return out


def t_coherence(s: Src) -> str:
    rows = R(s.d(f"inpainting_{s.tag}_coherence") / "per_region.csv")
    check("in_0_c0" in rows[0], "coherence: per-region axis steps present")
    body = [
        r"& & \multicolumn{2}{c}{FLAIR} & \multicolumn{2}{c}{T1} & Axial excess \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"Region & Method & Inside & Border & Inside & Border & (range) \\",
        r"\midrule",
    ]
    notes: set[tuple[int, int]] = set()
    dif_p, dif_e = [], []
    for i, (k, name) in enumerate(KINDS):
        for meth, lab in (("naive", "Naive"), ("diffusion", "synthSEL")):
            co = coherence(rows, k, meth)
            if meth == "diffusion":
                dif_p += co["p"]
                dif_e += co["excess"]
            cells = []
            for key in ((0, "in"), (0, "bd"), (1, "in"), (1, "bd")):
                v, n = co["cell"][key]
                if v is None:
                    cells.append("--")
                elif n < co["n"]:
                    notes.add((n, co["n"]))
                    cells.append(f"{v:.2f}$^{{a}}$")
                else:
                    cells.append(f"{v:.2f}")
            first = rf"\multirow{{2}}{{*}}{{{name}}}" if meth == "naive" else ""
            body.append(
                f"{first} & {lab} & "
                + " & ".join(cells)
                + rf" & {min(co['excess']):.2f}--{max(co['excess']):.2f} \\"
            )
        if i < 2:
            body.append(r"\midrule")
    sig = [(e, p) for e, p in zip(dif_e, dif_p, strict=True) if p < 0.05]
    nt = len(dif_p)
    below = sum(e < 1 for e, _ in sig)
    foot = ""
    if notes:
        txt = "; ".join(f"$n={a}$ of {b}" for a, b in sorted(notes))
        foot = (
            f" $^{{a}}$ Only the regions where the real and the repainted steps are non-zero "
            f"({txt}); the rest are constant inside."
        )
    cap = (
        f"3D coherence: mean intensity step between neighbouring voxels, repainted over real "
        f"(1 = as smooth as real tissue), median over regions. Inside: both voxels in the region; "
        f"border: one in, one out. Axial excess: inferior--superior ratio over the other two "
        f"axes; {len(sig)} of {nt} synthSEL values differ from 1 (unadjusted $p<0.05$), "
        f"{sum(p * nt < 0.05 for p in dif_p)} after Bonferroni.{foot}"
    )
    return table(cap, "tab:coherence", r"@{}ll cc cc c@{}", body)


MS_SETS = [
    ("", "ImaginEM test"),
    ("_mslesseg", "MSLesSeg test"),
    ("_openms", "Open MS cross-sect."),
]
MS_MODELS = [
    ("base", "Base"),
    ("ft_control", "Control"),
    ("ft_augment", "Augment"),
    ("ft_multisite", "Multi-site"),
]


def t_multisite(s: Src) -> str:
    def folder(model: str, sfx: str) -> Path:
        name = f"inpainting_{s.tag}{sfx}" if model == "base" else f"inpainting_{model}{sfx}"
        return s.d(name) / "per_region.csv"

    body = [r"Test set & Model & New lesion & Lesion shell & Healthy tissue \\", r"\midrule"]
    nreg = {}
    for si, (sfx, setname) in enumerate(MS_SETS):
        g = {m: by_kind_method(R(folder(m, sfx))) for m, _ in MS_MODELS}
        nreg[setname] = {len(g["base"][(k, "diffusion")]) for k, _ in KINDS}
        ssim = {
            (m, k, meth): (
                med([r["ssim_c0"] for r in g[m][(k, meth)]]),
                med([r["ssim_c1"] for r in g[m][(k, meth)]]),
            )
            for m, _ in MS_MODELS
            for k, _ in KINDS
            for meth in ("diffusion", "naive")
        }
        nv = [ssim[("base", k, "naive")] for k, _ in KINDS]
        for m, _ in MS_MODELS:
            check(
                all(
                    np.allclose(ssim[(m, k, "naive")], ssim[("base", k, "naive")], atol=1e-9)
                    for k, _ in KINDS
                ),
                f"multisite {setname}/{m}: naive-fill medians equal those of the base run",
            )
        flags = {
            (k, ch): best_flags([ssim[(m, k, "diffusion")][ch] for m, _ in MS_MODELS], True)
            for k, _ in KINDS
            for ch in (0, 1)
        }
        rowlist = [("Naive fill", [f"{a:.2f} / {b:.2f}" for a, b in nv])]
        for mi, (m, lab) in enumerate(MS_MODELS):
            cells = []
            for k, _ in KINDS:
                f0, f1 = ssim[(m, k, "diffusion")]
                cells.append(
                    f"{bold(f'{f0:.2f}', flags[(k, 0)][mi])} / "
                    f"{bold(f'{f1:.2f}', flags[(k, 1)][mi])}"
                )
            rowlist.append(
                (lab + (r"$^\dagger$" if sfx == "_mslesseg" and m == "ft_multisite" else ""), cells)
            )
        for ri, (lab, cells) in enumerate(rowlist):
            first = rf"\multirow{{5}}{{*}}{{{setname}}}" if ri == 0 else ""
            body.append(f"{first} & {lab} & " + " & ".join(cells) + r" \\")
        if si < 2:
            body.append(r"\midrule")
    regs = ", ".join(f"{sorted(v)[0]} on {k.rstrip('.')}" for k, v in nreg.items())
    cap = (
        f"Inpainting accuracy after multi-site fine-tuning: median SSIM (FLAIR / T1) in the "
        f"repainted region. Base: the {s.steps}-step model; the arms add 40k steps. Regions per "
        f"kind: {regs}. Underlined: best diffusion model. $^\\dagger$In-domain for the "
        f"multi-site arm."
    )
    return table(cap, "tab:multisite", r"@{}ll ccc@{}", body)


def t_crosssec(s: Src) -> str:
    xs = s.d("crosssec")
    arms = ARMS[:5]
    tests = [("real_test", "ImaginEM test"), ("mslesseg", "MSLesSeg test"), ("openms", "Open MS")]
    st, ncase, ntest = {}, {}, {}
    for a, _ in arms:
        for t, _ in tests:
            ds = [J(xs / f"xs_{a}_s{k}" / t / "summary.json") for k in range(3)]
            st[(a, t, "dice")] = np.array([d["dice_mean"] for d in ds])
            st[(a, t, "f1")] = np.array([d["lesion_f1_mean"] for d in ds])
            ncase[a] = int(ds[0]["arm"]["n_cases"])
            ntest[t] = int(ds[0]["cases"])
    cols = [(t, k) for t, _ in tests for k in ("dice", "f1")]
    flags = {c: best_flags([st[(a, *c)].mean() for a, _ in arms], True, 3) for c in cols}
    body = [
        r"& "
        + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n} ({ntest[t]})}}" for t, n in tests)
        + r" \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        "Arm & " + " & ".join(["Dice & F1"] * 3) + r" \\",
        r"\midrule",
    ]

    def sd(v: np.ndarray) -> str:
        return f"{v.std(ddof=1):.3f}".lstrip("0")

    for i, (a, lab) in enumerate(arms):
        cells = [
            bold(f"{st[(a, *c)].mean():.3f}", flags[c][i]) + rf" $\pm$ {sd(st[(a, *c)])}"
            for c in cols
        ]
        body.append(f"{lab} ({ncase[a]}) & " + " & ".join(cells) + r" \\")
    cap = (
        "Cross-sectional lesion segmentation: mean Dice and lesion-wise F1, mean $\\pm$ SD over "
        "three seeds; training cases in brackets. Underlined: highest mean (no significance "
        "implied)."
    )
    return table(cap, "tab:crosssec", r"@{}l cc cc cc@{}", body, resize=True)


def per_case_over_seeds(dirs: list[Path], key: str, need_gt: bool) -> dict[str, float]:
    """Per-case `key`, averaged over the seeds' per_case.csv files (cases in every seed)."""
    vals: dict[str, list[float]] = defaultdict(list)
    for d in dirs:
        for r in R(d / "per_case.csv"):
            if need_gt and float(r["n_gt"]) == 0:
                continue
            v = float(r[key])
            vals[r["case"]].append(v if not math.isnan(v) else 0.0)
    return {c: float(np.mean(v)) for c, v in vals.items() if len(v) == len(dirs)}


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    out, run = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        out[i] = run
    return out


TEST_COMPARISONS = [
    ("real25_heuristic", "real25", "+ rule-based vs real25"),
    ("real25_carvemix", "real25", "+ CarveMix vs real25"),
    ("real25_diffusion", "real25", "+ synthSEL vs real25"),
    ("real25_diffusion", "real25_carvemix", "+ synthSEL vs + CarveMix"),
    ("real", "real25", "real vs real25"),
]


def t_tests(s: Src) -> str:
    """Paired Wilcoxon signed-rank tests per test case between training arms (both tasks)."""
    xs, nl = s.d("crosssec"), s.d("newlesion")
    blocks = [
        ("Cross-sect.", [("real_test", "ImaginEM"), ("mslesseg", "MSLesSeg"),
                             ("openms", "Open MS")],
         lambda a, t: [xs / f"xs_{a}_s{k}" / t for k in range(3)], False),
        ("New lesions", [("real_test", "ImaginEM"), ("msseg2", "MSSEG-2")],
         lambda a, t: [nl / f"{a}{sfx}" / t for sfx in ("", "_s1", "_s2")], True),
    ]
    metrics = [("dice", "Dice"), ("lesion_f1", "F1")]
    rows, pvals = [], []
    for task, tests, dirs, need_gt in blocks:
        for t, tname in tests:
            for key, mname in metrics:
                cells = []
                ncases = set()
                for a, b, _ in TEST_COMPARISONS:
                    va = per_case_over_seeds(dirs(a, t), key, need_gt)
                    vb = per_case_over_seeds(dirs(b, t), key, need_gt)
                    cases = sorted(set(va) & set(vb))
                    check(len(cases) == len(va) == len(vb),
                          f"tests: same cases in {a} and {b} on {t}")
                    dlt = np.array([va[c] - vb[c] for c in cases])
                    p = float(wilcoxon(dlt).pvalue) if np.any(dlt != 0) else 1.0
                    cells.append((float(np.median(dlt)), float(dlt.mean()), len(pvals)))
                    pvals.append(p)
                    ncases.add(len(cases))
                check(len(ncases) == 1, f"tests: one case count per row ({task}, {t}, {key})")
                rows.append((task, f"{tname} ({ncases.pop()})", mname, cells))
    padj = holm(pvals)

    def cell(med_d: float, mean_d: float, i: int) -> str:
        p = padj[i]
        s_ = fd(mean_d, 3)
        if p < 0.05:
            s_ = r"\underline{" + s_ + "}"
        return s_ + r" {\scriptsize(" + (fp(p) if p < 1 else "1") + ")}"

    body = [
        r"& & & \multicolumn{3}{c}{real25 + synthetic vs real25} & synthSEL vs & real vs \\",
        r"\cmidrule(lr){4-6}",
        r"Task & Test set (cases) & & rule-based & CarveMix & synthSEL & CarveMix & real25 \\",
        r"\midrule",
    ]
    last, last_t = None, None
    for task, tname, mname, cells in rows:
        if last is not None and task != last:
            body.append(r"\midrule")
        body.append(
            f"{task if task != last else ''} & {tname if tname != last_t else ''} & {mname} & "
            + " & ".join(cell(*c) for c in cells) + r" \\"
        )
        last, last_t = task, tname
    check(len(pvals) == 50, "tests: 50 paired tests")
    cap = (
        "Paired comparison of segmentation arms on real test cases: mean per-case difference "
        "(first minus second arm) in Dice and lesion-wise F1, seeds averaged, with the "
        "Holm-adjusted Wilcoxon $p$ (50 tests) in brackets. New lesions: only cases with one. "
        "Underlined: $p<0.05$."
    )
    return table(cap, "tab:tests", r"@{}lll ccccc@{}", body, resize=True)


FILL_BRAINWEB = False  # BrainWeb columns in the filling table (left out of the thesis)
FILL_FLOOR_ROW = False  # session-difference row (its values are given in the text instead)
FILL_METHODS = [
    ("unfilled", "Not filled"),
    ("fsl", "FSL"),
    ("niftyseg", "NiftySeg"),
    ("lit", "FastSurfer-LIT"),
    ("synthsel_t1", "synthSEL (T1)"),
    ("synthsel", "synthSEL (FLAIR + T1)"),
    ("synthsel_t1_mean", "synthSEL (T1), mean of 8"),
    ("synthsel_mean", "synthSEL (FLAIR + T1), mean of 8"),
]


def fill_rows(base: Path, method: str) -> list[dict]:
    p = base / method / "per_case.csv"
    return R(p) if p.exists() else []


def t_filling(s: Src) -> str:
    """Lesion filling on ImaginEM new lesions, LEMON and MSSEG-2 (scripts/evaluate_filling.py).

    BrainWeb (FILL_BRAINWEB) is left out of the thesis table: one synthetic phantom whose errors
    sit on a noise floor (see the Results text of 2026-12-15)."""
    fb = s.d("filling")
    names = ("imaginem", "brainweb", "lemon", "msseg2") if FILL_BRAINWEB else (
        "imaginem", "lemon", "msseg2")
    sets = {k: fb / k for k in names
            if k != "msseg2" or (fb / k / "synthsel" / "per_case.csv").exists()}
    data = {(k, m): fill_rows(sets[k], m) for k in sets for m, _ in FILL_METHODS + [("floor", "")]}
    # MSSEG-2 (FLAIR only) may still be running: compare every method on the same cases only
    n_msseg2 = 0
    if "msseg2" in sets:
        have = [{r["case"] for r in data[("msseg2", m)]} for m, _ in FILL_METHODS + [("floor", "")]
                if data[("msseg2", m)]]
        common = set.intersection(*have)
        n_msseg2 = len(common)
        for m, _ in FILL_METHODS + [("floor", "")]:
            data[("msseg2", m)] = [r for r in data[("msseg2", m)] if r["case"] in common]

    def per_case(k, m, contrast, key):
        return {r["case"]: float(r[key]) for r in data[(k, m)] if r["contrast"] == contrast}

    ncase = {k: len(json.loads((sets[k] / "cases.json").read_text())["cases"])
             for k in sets if (sets[k] / "cases.json").exists()}
    J(sets["imaginem"] / "cases.json")
    gammas = sorted({r["case"] for r in data[("brainweb", "unfilled")]}) if "brainweb" in sets else []
    # paired Wilcoxon: synthSEL (T1) against the other, non-synthSEL T1 methods and (ImaginEM)
    # the session difference, ImaginEM and LEMON, Holm. The mean-of-8 tests are given in the text.
    tests, keys = [], []
    for k in ("imaginem", "lemon"):
        a = per_case(k, "synthsel_t1", "t1", "rmse")
        others = [m for m, _ in FILL_METHODS if not m.startswith("synthsel")]
        for m in others + (["floor"] if k == "imaginem" else []):
            b = per_case(k, m, "t1", "rmse")
            common = sorted(set(a) & set(b))
            if len(common) >= 5:
                d = np.array([a[c] - b[c] for c in common])
                tests.append(float(wilcoxon(d).pvalue))
                keys.append((k, m))
    padj = dict(zip(keys, holm(tests), strict=True)) if tests else {}

    cols = [("imaginem", "t1", "rmse"), ("imaginem", "t1", "ssim"), ("imaginem", "flair", "rmse")]
    cols += [("brainweb", g, "nrmse") for g in gammas]
    cols += [("lemon", "t1", "rmse"), ("lemon", "flair", "rmse")]
    if "msseg2" in sets:
        cols += [("msseg2", "flair", "rmse")]

    def value(m, col):
        k, c, key = col
        if k == "brainweb":  # one phantom: the value of the case itself
            v = [float(r[key]) for r in data[(k, m)] if r["case"] == c and r["contrast"] == "t1"]
            return v[0] if v else float("nan")
        v = list(per_case(k, m, c, key).values())
        return med(v) if v else float("nan")

    vals = {(m, col): value(m, col) for m, _ in FILL_METHODS for col in cols}
    flags = {}
    for col in cols:
        cand = [m for m, _ in FILL_METHODS if m != "unfilled" and not math.isnan(vals[(m, col)])]
        if cand:
            hi = col[2] == "ssim"
            best = (max if hi else min)(round(vals[(m, col)], 3) for m in cand)
            flags[col] = {m for m in cand if round(vals[(m, col)], 3) == best}

    def cell(m, col):
        v = vals[(m, col)]
        if math.isnan(v):
            return "--"
        txt = fd(v, 3)
        if m in flags.get(col, set()):
            txt = rf"\underline{{{txt}}}"
        k = col[0]
        if col[1] == "t1" and col[2] == "rmse" and (k, m) in padj and padj[(k, m)] < 0.05:
            txt += r"$^\ast$"
        return txt

    secs = {}
    for m, _ in FILL_METHODS:
        v = [float(r["seconds"]) for k in sets for r in data[(k, m)] if r["contrast"] == "t1"]
        secs[m] = med(v) if v else float("nan")
    gam = [g.split("_g")[-1].rstrip("0").rstrip(".") for g in gammas]
    groups = [(f"ImaginEM new lesions ({ncase.get('imaginem', 0)})", 3)]
    if gammas:
        groups.append(("BrainWeb, T1 nRMSE", len(gammas)))
    groups.append((f"LEMON ({ncase.get('lemon', 0)})", 2))
    if "msseg2" in sets:
        n_tot = ncase.get("msseg2")
        groups.append((f"MSSEG-2 ({n_msseg2 if n_msseg2 == n_tot else f'{n_msseg2} of {n_tot}'})", 1))
    head, rules, col = [], [], 2
    for title, width in groups:
        head.append(rf"\multicolumn{{{width}}}{{c}}{{{title}}}")
        rules.append(rf"\cmidrule(lr){{{col}-{col + width - 1}}}")
        col += width
    body = [
        "& " + " & ".join(head) + r" & Time \\",
        "".join(rules),
        "Method & T1 RMSE & T1 SSIM & FLAIR RMSE"
        + "".join(rf" & $\gamma={g}$" for g in gam)
        + r" & T1 RMSE & FLAIR RMSE"
        + (r" & FLAIR RMSE" if "msseg2" in sets else "") + r" & (s) \\",
        r"\midrule",
    ]
    for m, lab in FILL_METHODS:
        t = "--" if math.isnan(secs[m]) or m == "unfilled" else f"{secs[m]:.0f}"
        body.append(f"{lab} & " + " & ".join(cell(m, c) for c in cols) + f" & {t} \\\\")
    fl = per_case("imaginem", "floor", "t1", "rmse")
    ff = per_case("imaginem", "floor", "flair", "rmse")
    if fl and FILL_FLOOR_ROW:
        body.append(r"\midrule")
        body.append(
            r"\emph{Session difference} & " + fd(med(fl.values()), 3)
            + (r"$^\ast$" if padj.get(("imaginem", "floor"), 1.0) < 0.05 else "") + " & -- & "
            + fd(med(ff.values()), 3) + " & " + " & ".join(["--"] * (len(gammas) + 2))
            + (" & " + fd(med(per_case("msseg2", "floor", "flair", "rmse").values()), 3)
               if "msseg2" in sets else "")
            + r" & -- \\"
        )
    for k in ("imaginem", "lemon"):
        for m, _ in FILL_METHODS:
            if data[(k, m)]:
                check(len({r["case"] for r in data[(k, m)]}) == ncase[k],
                      f"filling: {m} has every {k} case")
    cap = (
        "Lesion filling against the lesion-free reference of the same brain, inside the filled "
        "voxels: RMSE and SSIM in z-units, median over cases. ImaginEM: real new lesions; LEMON: "
        "transplanted lesions; MSSEG-2: FLAIR only, so without FSL and FastSurfer-LIT (T1 only). "
        "Underlined: best per column; $^\\ast$: differs from synthSEL (T1) (Holm-adjusted "
        "Wilcoxon, $p<0.05$). Mean of 8: average of 8 synthSEL samples. Time: seconds per volume."
    )
    return table(cap, "tab:filling", r"@{}l ccc " + "c" * len(gammas) + r" cc "
                 + ("c " if "msseg2" in sets else "") + r"c@{}", body,
                 resize=True)


TABLES = {
    "inpaint": t_inpaint,
    "fill": t_fill,
    "recovery": t_recovery,
    "realism": t_realism,
    "pv": t_pv,
    "paired": t_paired,
    "newlesion": t_newlesion,
    "seeds": t_seeds,
    "realism-diff": t_realism_diff,
    "resample": t_resample,
    "coherence": t_coherence,
    "multisite": t_multisite,
    "crosssec": t_crosssec,
    "tests": t_tests,
    "filling": t_filling,
}


# ------------------------------------------------------------------ diff
NUM = re.compile(r"(?<![A-Za-z\\])\$?-?\d+(?:\.\d+)?")


def cells_of(text: str) -> list[tuple[str, list[str]]]:
    """Body rows of a table: (row label, numbers of the data cells). Rows are the lines after the
    first \\midrule that contain '&' and no \\multicolumn; the label is the first cell, or for the
    continuation rows of a \\multirow the previous label plus the second cell."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if "\\midrule" in ln)
    out, last = [], ""
    for ln in lines[start + 1 :]:
        if "&" not in ln or "\\multicolumn" in ln:
            continue
        cells = ln.split("&")
        clean = [
            re.sub(r"\\multirow\{\d+\}\{\*\}|\\textbf|\\underline|[{}$*\\]|\\\\|\\dagger", "", c).strip()
            for c in cells
        ]
        first = clean[0]
        if first:
            last = first
            label = first
        else:
            label = f"{last} / {clean[1]}"
        nums = [n.replace("$", "") for n in NUM.findall("&".join(cells[1:]))]
        out.append((label, nums))
    return out


def diff_dirs(new: Path, old: Path) -> None:
    n_changed = 0
    for f in sorted(new.glob("*.tex")):
        o = old / f.name
        if not o.exists():
            print(f"{f.name}: not in {old}")
            continue
        a, b = cells_of(o.read_text()), cells_of(f.read_text())
        if len(a) != len(b):
            print(f"{f.name}: different number of rows ({len(a)} vs {len(b)})")
            continue
        for (_la, na), (lb, nb) in zip(a, b, strict=True):
            for i, (x, y) in enumerate(zip(na, nb, strict=False)):
                if x != y:
                    n_changed += 1
                    print(f"{f.stem:12s} {lb[:28]:28s} cell {i + 1:2d}: {x} -> {y}")
    print(f"{n_changed} cells differ")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--tag", default="final120k", help="run tag of the main model")
    ap.add_argument("--steps", default="120{,}000", help="training steps of the main model")
    ap.add_argument(
        "--published",
        default=None,
        help="folder with the CarveMix follow-up evaluation (default: "
        "<results>/followup_baselines)",
    )
    ap.add_argument("--paired", type=Path, default=None, help="paired-realism results folder")
    ap.add_argument("--growth", default="0.5--2.0", help="growth of the binary run, mm/step")
    ap.add_argument("--pv", default="2--20", help="partial-volume growth range, %% per step")
    ap.add_argument("--out", type=Path, default=ROOT / "TFM_marcgarretabasora_M3" / "tables")
    ap.add_argument("--only", nargs="+", choices=list(TABLES), default=list(TABLES))
    ap.add_argument("--diff", type=Path, default=None, help="folder of tables to compare with")
    a = ap.parse_args()
    s = Src(a)
    a.out.mkdir(parents=True, exist_ok=True)
    # keep the provenance of tables not regenerated in this run (--only)
    pj = a.out / "provenance.json"
    prov = json.loads(pj.read_text()) if pj.exists() else {}
    for name in a.only:
        _USED.clear()
        text = TABLES[name](s)
        (a.out / f"{name}.tex").write_text(text)
        prov[name] = {
            str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()[:16]
            for p in sorted(_USED)
        }
        print(f"wrote {a.out / name}.tex ({len(_USED)} source files)")
    (a.out / "provenance.json").write_text(json.dumps(prov, indent=1))
    bad = [m for ok, m in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(bad)}/{len(CHECKS)} consistency checks passed")
    for m in bad:
        print("  FAILED:", m)
    if a.diff:
        print()
        diff_dirs(a.out, a.diff)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
