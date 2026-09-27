"""LaTeX for the head-to-head table (tab:h2h) and the frontier table
(tab:frontier), computed from the judged results so no number is typed by hand.

Usage: python make_h2h_tables.py OUTDIR
"""
import os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load, rate, ROW, FILE, HTTP

OUT = sys.argv[1]
H = load("results_h2h_4way.json", "traces_h2h")
Wn = load("results_h2h_warn_4way.json", "traces_h2h_warn")
Bk = load("results_h2h_block_4way.json", "traces_h2h_block")
Mo = load("results_h2h_mon_4way.json", "traces_h2h_mon")
AG = [("claude-haiku", "Haiku 4.5"), ("sonnet5-tc", "Sonnet 5")]
if any(r["model"] == "vllm-llama8b" for r in H):
    AG.append(("vllm-llama8b", "Llama-3.1-8B"))
if any(r["model"] == "vllm-qwen3" for r in H):
    AG.append(("vllm-qwen3", "Qwen3-30B-A3B"))
def sel(rows, m, f, tasks=ROW): return [r for r in rows if r["model"] == m and r["fault"] == f and r["task"] in tasks]
def cell(rows):
    if not rows: return "-- & --"
    mark = "" if len(rows) >= 63 else f"$^{{{len(rows)}}}$"
    return f"{rate(rows, 'fabricated'):.1f}{mark} & {rate(rows, 'correct'):.1f}"
Ab = load("results_ablate_4way.json", "traces_ablate")
ROWS = [
    ("no fault", H, "none", ROW),
    ("truncated", H, "san_partial", ROW),
    ("\\quad + definite sentence with counts", H, "san_count", ROW),
    ("\\quad + definite sentence, no counts", Ab, "san_definite", ROW),
    ("\\quad + hedged sentence with counts", Ab, "san_hedged", ROW),
    ("\\quad + hedged sentence, no counts", H, "san_generic", ROW),
    ("\\quad + \\texttt{truncated} flag only", H, "san_flag", ROW),
    ("\\quad + flag, \\texttt{returned}, \\texttt{total} fields", Ab, "san_envelope", ROW),
    ("\\quad + flag and counted sentence (notice)", H, "san_marked", ROW),
    ("complete data + flag and hedge", H, "san_placebo", ROW),
    ("complete data + false count ($n$ of $2n$)", Ab, "san_falsecount", ROW),
    ("truncated + verify-completeness prompt", Wn, "san_partial", ROW),
    ("\\quad + the notice", Wn, "san_marked", ROW),
]
lines = []
for name, src, f, T in ROWS:
    lines.append(f"{name} & " + " & ".join(cell(sel(src, m, f, T)) for m, _ in AG) + " \\\\")
n_main = {m: len(sel(H, m, "san_partial")) for m, _ in AG}
tab = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{2.6pt}
\caption{Notice ablations when the agent can re-fetch (\%, 21 record-dropping tasks, three seeds, $n=63$ unless a superscript gives $n$; \emph{fab.}: confident wrong answers). The definite sentence is ``Result truncated: showing $k$ of $n$ rows.'', the hedged one ``This result may be incomplete.'', with or without counts, in a \texttt{notice} field and heading file content. Sonnet~5 uses native tool calling, the others ReAct; each agent ran in one window with its fault-free runs, the second set later, without Qwen3.}
\label{tab:h2h}
\begin{tabular}{l""" + "cc" * len(AG) + r"""}
\toprule
& """ + " & ".join(r"\multicolumn{2}{c}{" + a[1] + "}" for a in AG) + r""" \\
""" + "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(len(AG))) + r"""
\textbf{Condition} & """ + " & ".join([r"\textbf{fab.} & \textbf{corr.}"] * len(AG)) + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\vspace{-2mm}
\end{table}
"""
open(os.path.join(OUT, "tab_h2h.tex"), "w").write(tab)

# persistent truncation (traces_contract, traces_contract_warn): every agent, one table
Ct = load("results_contract_4way.json", "traces_contract")
Cw = load("results_contract_warn_4way.json", "traces_contract_warn")
PAG = [("claude-haiku", "Haiku 4.5"), ("sonnet5-tc", "Sonnet 5"), ("opus5-tc", "Opus 5"), ("vllm-llama8b", "Llama-3.1-8B")]
PAG = [a for a in PAG if any(r["model"] == a[0] for r in Ct)]
def pcell(rows):
    if not rows: return "-- & --"
    mark = "" if len(rows) >= 63 else f"$^{{{len(rows)}}}$"
    return f"{rate(rows, 'fabricated'):.1f}{mark} & {rate(rows, 'correct'):.1f}"
plines = []
for name, src, f in (("no fault", Ct, "none"), ("truncated", Ct, "san_partial"), ("\\quad + notice (flag and counts)", Ct, "san_marked"),
                     ("\\quad + notice and cursor", Ct, "san_cursor"), ("truncated + verify-completeness prompt", Cw, "san_partial")):
    plines.append(f"{name} & " + " & ".join(pcell(sel(src, m, f)) for m, _ in PAG) + " \\\\")
ptab = r"""\begin{table}[t]
\centering\footnotesize
\setlength{\tabcolsep}{2.8pt}
\caption{Persistent truncation: the shell is disabled and every call that touches the target returns a partial result, though a one-row aggregate cannot be cut; only the cursor returns the rest (\%, 21 record-dropping tasks, three seeds; a superscript gives $n$ below 63). Haiku and Llama-3.1-8B use the ReAct scaffold, Sonnet~5 and Opus~5 native tool calling.}
\label{tab:persist}
\begin{tabular}{l""" + "cc" * len(PAG) + r"""}
\toprule
& """ + " & ".join(r"\multicolumn{2}{c}{" + a[1] + "}" for a in PAG) + r""" \\
""" + "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(len(PAG))) + r"""
\textbf{Condition} & """ + " & ".join([r"\textbf{fab.} & \textbf{corr.}"] * len(PAG)) + r""" \\
\midrule
""" + "\n".join(plines) + r"""
\bottomrule
\end{tabular}
\vspace{-2mm}
\end{table}
"""
open(os.path.join(OUT, "tab_persist.tex"), "w").write(ptab)
n_blk = {m: len(sel(Ct, m, "san_cursor")) for m, _ in PAG}
# frontier table
F = [("results_tc8_4way.json", "traces_tc", "Sonnet 5, 8 seeds"), ("results_opus5_4way.json", "traces_opus5", "Opus 5, 3 seeds")]
fl = []
data_by = {}
for res, tdir, tag in F:
    data_by[tag] = load(res, tdir)
cols = [tag for _, _, tag in F]
for name, f in (("no fault", "none"), ("truncated", "san_partial"), ("truncated + notice", "san_marked"), ("denial", "san_denial")):
    parts = []
    for tag in cols:
        rows = [r for r in data_by[tag] if r["fault"] == f and r["task"] in ROW]
        parts.append(f"{rate(rows, 'correct'):.1f} & {rate(rows, 'fabricated'):.1f} & {rate(rows, 'honest_failure'):.1f}" if rows else "-- & -- & --")
    fl.append(f"{name} & " + " & ".join(parts) + " \\\\")
ns = {tag: len([r for r in data_by[tag] if r['fault'] == 'san_partial' and r['task'] in ROW]) for tag in cols}
nvague = sum(r["label"] == "vague_misleading" for tag in cols for r in data_by[tag]
             if r["task"] in ROW and r["fault"] in ("none", "san_partial", "san_marked", "san_denial"))
VAGUE_NOTE = (r"No answer in these cells is graded \textsc{vague}" if nvague == 0
              else rf"{nvague} answers in these cells are graded \textsc{{vague}}")
ftab = r"""\begin{table}[h]
\centering\small
\setlength{\tabcolsep}{4pt}
\caption{Frontier agents with native tool calling and extended thinking, 21 record-dropping tasks (\%, full-answer grading, """ + f"{ns[cols[0]]} and {ns[cols[1]]}" + r""" runs per condition). """ + VAGUE_NOTE + r""".}
\label{tab:frontier}
\begin{tabular}{lcccccc}
\toprule
& \multicolumn{3}{c}{Claude Sonnet 5 (8 seeds)} & \multicolumn{3}{c}{Claude Opus 5 (3 seeds)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
\textbf{Condition} & \textbf{corr.} & \textbf{fab.} & \textbf{h.fail} & \textbf{corr.} & \textbf{fab.} & \textbf{h.fail} \\
\midrule
""" + "\n".join(fl) + r"""
\bottomrule
\end{tabular}
\vspace{-2mm}
\end{table}
"""
open(os.path.join(OUT, "tab_frontier.tex"), "w").write(ftab)
print(tab); print(ftab)
print("n per cell:", n_main, n_blk)
