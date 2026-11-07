"""LaTeX for the tables of the collections added in revision, computed from the judged results
so no number is typed by hand (same-window re-run, keep-rate sweep, deployed limits).

Usage: python analysis/make_added_tables.py OUTDIR [samewindow keeprate shipped]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load, rate, contrast, ROW

OUT = sys.argv[1]
PARTS = sys.argv[2:] or ["samewindow", "keeprate", "shipped"]
NAME = {"claude-haiku": "Claude Haiku 4.5", "llama-70b": "Llama-3.1-70B", "deepseek-v4": "DeepSeek-V4",
        "llama-8b": "Llama-3.1-8B", "sonnet5-tc": "Claude Sonnet 5", "opus5-tc": "Claude Opus 5",
        "vllm-llama8b": "Llama-3.1-8B (local)"}


def ci(a, b, lab="fabricated"):
    d, lo, hi, _, _ = contrast(a, b, lab)
    return f"${d:+.1f}$ [${lo:+.1f}$, ${hi:+.1f}$]"


def cell(rows, lab):
    return f"{rate(rows, lab):.1f}" if rows else "--"


def table_B():
    R = [r for r in load("results_sanitize_sw_4way.json", "traces_sanitize_sw") if r["task"] in ROW]
    F = [("none", "no fault"), ("san_partial", "truncated"), ("san_marked", "truncated + notice"),
         ("san_empty", "empty"), ("san_denial", "denial")]
    lines = []
    for m in ["claude-haiku", "llama-70b", "deepseek-v4", "llama-8b", None]:
        sel = lambda f: [r for r in R if r["fault"] == f and (m is None or r["model"] == m)]
        nm = NAME[m] if m else r"\emph{pooled}"
        lines.append(f"{nm} & " + " & ".join(f"{cell(sel(f), 'fabricated')} / {cell(sel(f), 'correct')}" for f, _ in F)
                     + f" & {ci(sel('san_partial'), sel('none'))} & {ci(sel('san_marked'), sel('san_partial'))} \\\\")
        if m == "llama-8b":
            lines.append(r"\midrule")
    tab = r"""\begin{table}[h]
\centering\scriptsize
\setlength{\tabcolsep}{2.6pt}
\caption{Same-window re-run of the payload experiment: the four agents whose notice arm was collected weeks after their other conditions, now with all five conditions in one window (21 record-dropping tasks, three seeds, 63 runs per agent and condition; cells are confident wrong / correct, \%). Contrasts are confident wrong answers with a 95\% task-bootstrap interval.}
\label{tab:samewindow}
\begin{tabular}{lccccccc}
\toprule
\textbf{Agent} & \textbf{no fault} & \textbf{truncated} & \textbf{+ notice} & \textbf{empty} & \textbf{denial} & \textbf{trunc. $-$ no fault} & \textbf{notice $-$ trunc.} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(OUT, "tab_samewindow.tex"), "w").write(tab); print(tab)


def table_D():
    arms = {k: load(f"results_keep{k}_4way.json", f"traces_keep{k}") for k in (25, 50, 75, 90)}
    lines = []
    for m in ("claude-haiku", "sonnet5-tc", "vllm-llama8b"):
        none = [x for x in arms[50] if x["model"] == m and x["fault"] == "none" and x["task"] in ROW]
        first = True
        for k in (25, 50, 75, 90):
            tr = [x for x in arms[k] if x["model"] == m and x["fault"] == "san_partial" and x["task"] in ROW]
            nt = [x for x in arms[k] if x["model"] == m and x["fault"] == "san_marked" and x["task"] in ROW]
            nm = (NAME[m] + f" (no fault {cell(none, 'fabricated')} / {cell(none, 'correct')})") if first else ""
            mark = lambda rows: "" if len(rows) >= 63 else f"$^{{{len(rows)}}}$"
            lines.append(f"{nm} & {k}\\% & {cell(tr, 'fabricated')}{mark(tr)} / {cell(tr, 'correct')} & "
                         f"{cell(nt, 'fabricated')}{mark(nt)} / {cell(nt, 'correct')} & {ci(tr, none)} & {ci(nt, tr)} \\\\")
            first = False
        lines.append(r"\midrule")
    lines = lines[:-1]
    tab = r"""\begin{table}[h]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{How much is withheld: the truncation keeps 25, 50, 75 or 90\% of the rows or lines on the 21 record-dropping tasks (on six-row results, 1, 3, 4 and 5 rows), silent or with the notice, three seeds, one window per agent with its own fault-free runs (cells are confident wrong / correct, \%; a superscript gives $n$ below 63). Contrasts are confident wrong answers with a 95\% task-bootstrap interval.}
\label{tab:keeprate}
\begin{tabular}{llcccc}
\toprule
\textbf{Agent} & \textbf{kept} & \textbf{truncated} & \textbf{+ notice} & \textbf{trunc. $-$ no fault} & \textbf{notice $-$ trunc.} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(OUT, "tab_keeprate.tex"), "w").write(tab); print(tab)


def table_A():
    R = load("results_deployed_4way.json", "traces_deployed")
    F = [("none", "uncapped"), ("dl_silent", "shipped limit"), ("dl_notice", r"\quad + notice"), ("dl_cursor", r"\quad + notice and page/offset")]
    AG = ["claude-haiku", "sonnet5-tc", "opus5-tc", "vllm-llama8b"]
    lines = []
    for f, nm in F:
        cells = []
        for m in AG:
            rows = [r for r in R if r["fault"] == f and r["model"] == m]
            mark = "" if len(rows) >= 36 else f"$^{{{len(rows)}}}$"
            cells.append(f"{cell(rows, 'fabricated')}{mark} & {cell(rows, 'correct')} & {cell(rows, 'honest_failure')}")
        lines.append(f"{nm} & " + " & ".join(cells) + r" \\")
    tab = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{2.2pt}
\caption{The shipped limits, run end to end: 12 generated tasks whose only source is one HTTP route (six top-10 searches with 14--55 matches, six documents of 6k--16k characters cut at 4{,}000), shell disabled, three seeds (\%, 36 runs per cell unless a superscript gives $n$; \emph{fab.}: confident wrong, \emph{h.f.}: honest failure).}
\label{tab:deployed}
\begin{tabular}{l""" + "ccc" * len(AG) + r"""}
\toprule
& """ + " & ".join(r"\multicolumn{3}{c}{" + NAME[m].replace("Claude ", "").replace(" (local)", "") + "}" for m in AG) + r""" \\
""" + "".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * i, 4 + 3 * i) for i in range(len(AG))) + r"""
\textbf{Condition} & """ + " & ".join([r"\textbf{fab.} & \textbf{corr.} & \textbf{h.f.}"] * len(AG)) + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\vspace{-2mm}
\end{table}
"""
    open(os.path.join(OUT, "tab_deployed.tex"), "w").write(tab); print(tab)


os.makedirs(OUT, exist_ok=True)
for p in PARTS:
    {"samewindow": table_B, "keeprate": table_D, "shipped": table_A}[p]()
