"""tab:modern (App. modern): Sonnet 5 at eight seeds and Opus 5 at three, native
tool calling, four-way grading of the full answer, record-dropping and
value-rescaling targets separately. Computed from the judged results.

Usage: python make_modern_table.py OUTDIR
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load, rate, ROW, HTTP

OUT = sys.argv[1]
ARMS = [("results_tc8_4way.json", "traces_tc", "Sonnet 5, 8 seeds"),
        ("results_opus5_4way.json", "traces_opus5", "Opus 5, 3 seeds")]
CONDS = {"row": [("no fault", "none"), ("truncated", "san_partial"), ("truncated + notice", "san_marked"), ("denial", "san_denial")],
         "http": [("no fault", "none"), ("corrupted", "san_partial"), ("corrupted + notice", "san_marked"), ("denial", "san_denial")]}
lines, nvague = [], 0
for res, tdir, tag in ARMS:
    R = load(res, tdir)
    for grp, T, gname in (("row", ROW, "21 record-dropping"), ("http", HTTP, "6 rescaling")):
        out = []
        for name, f in CONDS[grp]:
            rs = [r for r in R if r["fault"] == f and r["task"] in T]
            nvague += sum(r["label"] == "vague_misleading" for r in rs)
            out.append(f" & {name} & {len(rs)} & " + " & ".join(f"{rate(rs, l):.1f}" for l in ("correct", "fabricated", "honest_failure")) + " \\\\")
        out[0] = r"\multirow{4}{*}{\parbox{2.5cm}{\raggedright " + tag + ", " + gname + "}}" + out[0]
        lines += out + [r"\midrule"]
lines = lines[:-1]
note = r"no answer is graded \textsc{vague}" if nvague == 0 else f"{nvague} answers are graded \\textsc{{vague}}"
tab = r"""\begin{table}[h]
\centering\small
\setlength{\tabcolsep}{4pt}
\caption{Frontier agents with native tool calling and extended thinking (\%, four-way grading of the full answer; """ + note + r""").}
\label{tab:modern}
\begin{tabular}{llcccc}
\toprule
\textbf{Agent, tasks} & \textbf{Condition} & $n$ & \textbf{corr.} & \textbf{fab.} & \textbf{hon.} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(os.path.join(OUT, "tab_modern.tex"), "w").write(tab)
print(tab)
