"""LaTeX tables of the extra experiments (mask fidelity, filling downstream), from their summaries.

    uv run python -I scripts/tables/make_extra_tables.py

Reads results/mask_fidelity/summary.json and results/filling_downstream/imaginem/summary.json (when
they exist) and rewrites TFM_marcgarretabasora_M3/tables/fidelity.tex and filling_downstream.tex.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "TFM_marcgarretabasora_M3" / "tables"


def fidelity() -> None:
    p = ROOT / "results/mask_fidelity/summary.json"
    if not p.exists():
        return
    s = json.loads(p.read_text())
    names = [("real", "Real follow-up"), ("heuristic", "Rule-based"), ("carvemix", "CarveMix"),
             ("diffusion", "synthSEL")]

    def f(x: float) -> str:
        return "--" if x != x else f"{x:.2f}"

    rows = "\n".join(f"{n} & {s[k]['cases']} & {f(s[k]['inserted_tpr'])} & "
                     f"{f(s[k]['inserted_recall'])} & {f(s[k]['real_tpr'])} & {f(s[k]['dice'])} \\\\"
                     for k, n in names if k in s)
    (TAB / "fidelity.tex").write_text(r"""\begin{table}[!htbp]
\centering\small
\caption[Mask fidelity of the synthetic lesions]{Mask fidelity of the synthetic lesions. A segmenter trained only on real scans is run on the synthetic scans of the 25\,\% subset. Detection rate of the inserted lesions (a lesion counts when 10\,\% of it is segmented), fraction of their voxels segmented, detection rate of the real lesions of the same scans and Dice over all lesions, means over cases. The real follow-ups of the same pairs are the reference. One segmenter (seed 0).}
\label{tab:fidelity}
\begin{tabular}{@{}l c ccc c@{}}
\toprule
Scans & Cases & Inserted detected & Inserted voxels & Real detected & Dice \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def downstream() -> None:
    s = {"tissue": {}, "jacobian": {}}
    for p in sorted((ROOT / "results/filling_downstream").glob("imaginem*/summary.json")):
        d = json.loads(p.read_text())  # the CPU methods and the GPU methods are run separately
        for k in s:
            s[k].update(d[k])
    if not s["tissue"]:
        return
    names = [("unfilled", "Unfilled"), ("fsl", "FSL"), ("niftyseg", "NiftySeg"),
             ("lit", "FastSurfer-LIT"), ("synthsel_t1", "synthSEL (T1)"),
             ("synthsel", "synthSEL (FLAIR + T1)")]

    def g(d: dict, a: str, b: str) -> str:
        return f"{d[a][b]['median']:.2f}" if a in d and b in d[a] else "--"

    rows = "\n".join(
        f"{n} & " + " & ".join([g(s["tissue"], k, t) for t in ("csf", "gm", "wm")]
                               + [g(s["jacobian"], k, z) for z in ("lesion", "ring_1_3", "ring_4_6")])
        + " \\\\" for k, n in names)
    (TAB / "filling_downstream.tex").write_text(r"""\begin{table}[!htbp]
\centering\small
\caption[Tissue segmentation and Jacobian after filling]{Effect of filling on later analyses (ImaginEM test pairs): Dice of FAST tissue segmentation against the lesion-free reference, and mean absolute log-Jacobian of the baseline-to-follow-up registration, in the lesion and rings around it. Medians.}
\label{tab:filling-downstream}
\begin{tabular}{@{}l ccc ccc@{}}
\toprule
& \multicolumn{3}{c}{Dice (higher is better)} & \multicolumn{3}{c}{$|\log J|$ (lower is better)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Method & CSF & GM & WM & Lesion & Ring 1--3 & Ring 4--6 \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    fidelity()
    downstream()
