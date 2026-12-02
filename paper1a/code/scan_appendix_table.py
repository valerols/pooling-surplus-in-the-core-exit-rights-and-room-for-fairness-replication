r"""scan_appendix_table.py: writes theory\scan-table.tex (Table of the glove scan for Appendix R3 (app:scan)) from
results\glove_scan.jsonl. Run from paper1a\code:  python scan_appendix_table.py   (seconds)

In the current version it also writes results/glove_scan_cells.json: per cell (model, n, T) the number of ventures,
the number and share of zero budgets (F < 1e-9) with the binomial standard error sqrt(p (1 - p) / k), the 95 percent
Wilson interval and the conservative bound 0.5 / sqrt(k), and the median F with a bootstrap standard error (2,000
resamples of the cell's ventures, seed default_rng([20261117, model, n, T]) with model 0 = glove, 1 = smooth; master
seed 20261117, written into each cell). The table it writes is unchanged; the figures Figure 6 (fig:threshold),
Figure 14 (fig:threshold-glove) and Figure 13 (fig:phase) use the cells with n >= 8 (make_threshold_tex.py)."""
import json
from pathlib import Path
import numpy as np
MASTER, BOOT, Z95 = 20261117, 2000, 1.959963984540054
HERE = Path(__file__).resolve().parent
best = {}
for line in open(HERE.parent / "results" / "glove_scan.jsonl"):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if r.get("ok"):
        best[(r["model"], r["het"], r["T"], r["n"], r["k"])] = r
R = list(best.values())
Ts, Ns = sorted({r["T"] for r in R}), sorted({r["n"] for r in R})
rows = []
for model, name in (("glove", "Glove markets"), ("smooth", "Smooth positions")):
    rows.append(r"\multicolumn{9}{l}{\emph{" + name + r"}} \\")
    for n in Ns:
        cells = []
        for T in Ts:
            g = [r for r in R if r["model"] == model and r["n"] == n and r["T"] == T]
            z = np.mean([r["F"] < 1e-9 for r in g]); m = np.median([r["F"] for r in g])
            cells.append(f"{z:.2f} & {m:.2f}")
        rows.append(f"{n} & " + " & ".join(cells) + r" \\")
head = " & ".join(rf"\multicolumn{{2}}{{c}}{{$T = {T}$}}" for T in Ts)
sub = " & ".join(r"$F = 0$ & med.\ $F$" for _ in Ts)
out = [r"\begin{tabular}{r" + "rr" * len(Ts) + "}", r"\toprule", r"$n$ & " + head + r" \\",
       " & " + sub + r" \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"]


def wilson(z, k, c=Z95):
    p = z / k
    mid, half = (p + c * c / (2 * k)) / (1 + c * c / k), c * np.sqrt(p * (1 - p) / k + c * c / (4 * k * k)) / (1 + c * c / k)
    return [float(max(0.0, mid - half)), float(min(1.0, mid + half))]


cells = []
for mi, model in enumerate(("glove", "smooth")):
    for n in Ns:
        for T in Ts:
            F = np.array([r["F"] for r in sorted(R, key=lambda r: (r["het"], r["k"]))
                          if r["model"] == model and r["n"] == n and r["T"] == T])
            if not len(F):
                continue
            k, z = len(F), int((F < 1e-9).sum())
            seed = [MASTER, mi, n, T]
            boot = np.median(F[np.random.default_rng(seed).integers(0, k, (BOOT, k))], axis=1)
            cells.append(dict(model=model, n=n, T=T, ventures=k, zero=z, share_zero=z / k,
                              se_share=float(np.sqrt(z / k * (1 - z / k) / k)), wilson95=wilson(z, k),
                              bound_half_over_sqrt_k=float(0.5 / np.sqrt(k)), median_F=float(np.median(F)),
                              se_median_F=float(boot.std(ddof=1)), boot=BOOT, seed=seed))
with open(HERE.parent / "results" / "glove_scan_cells.json", "w", newline="\n") as fh:
    json.dump(dict(source="scan_appendix_table.py on glove_scan.jsonl", master_seed=MASTER, cells=cells), fh, indent=1)
    fh.write("\n")
(HERE.parent / "theory" / "scan-table.tex").write_text("% written by code/scan_appendix_table.py\n" + "\n".join(out) + "\n")
def _se(x):
    import math
    d = 1 - math.floor(math.log10(abs(x)))
    return f"{x:.{max(0, d)}f}"
with open(HERE.parent / "theory" / "scan-data.tex", "w", newline="\n") as fh:
    fh.write("% written by code/scan_appendix_table.py from results/glove_scan_cells.json; do not edit\n")
    for k, v in (("scansharesemax", _se(max(c["se_share"] for c in cells))),
                 ("scanmedsemax", _se(max(c["se_median_F"] for c in cells))),
                 ("scanboundmax", _se(max(c["bound_half_over_sqrt_k"] for c in cells))),
                 ("scancellmin", str(min(c["ventures"] for c in cells))),
                 ("scancellmax", str(max(c["ventures"] for c in cells))),
                 ("scanboot", f"{BOOT:,}".replace(",", "{,}"))):
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(len(R), "instances")
