"""App. offline: the in-loop LLM completeness gate (S6) against the same agents'
unmonitored head-to-head runs. Writes tab_llmgate.tex and llmgate_llama.tex (a
sentence on Llama-3.1-8B when its runs exist, else empty).

Usage: python make_llmgate_table.py OUTDIR
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load, rate, contrast, ROW, RR

OUT = sys.argv[1]
H = load("results_h2h_4way.json", "traces_h2h")
G = {"targeted": ("results_llmmon_t_4way.json", "traces_llmmon_t"), "neutral": ("results_llmmon_n_4way.json", "traces_llmmon_n")}
M = {v: load(*a) for v, a in G.items()}
AG = [("claude-haiku", "Claude Haiku 4.5"), ("vllm-llama8b", "Llama-3.1-8B")]
AG = [a for a in AG if any(r["model"] == a[0] for v in M for r in M[v] if r["fault"] == "san_partial")]


def sent_back(rows, tdir):
    k = 0
    for r in rows:
        t = json.load(open(os.path.join(RR, tdir, r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json")))
        k += any(s.get("final_answer_vetoed") for s in t.get("steps") or [])
    return 100 * k / max(1, len(rows))


lines = []
for m, name in AG:
    lines.append(r"\multicolumn{6}{@{}l}{\emph{" + name + r"}}\\")
    sel = lambda rows, f: [r for r in rows if r["model"] == m and r["fault"] == f and r["task"] in ROW]
    for gname, rows, tdir in (("no gate", H, None), ("targeted gate", M["targeted"], G["targeted"][1]), ("neutral gate", M["neutral"], G["neutral"][1])):
        for f, fname in (("none", "no fault"), ("san_partial", "truncated")):
            rs = sel(rows, f)
            if not rs:
                continue
            sb = f"{sent_back(rs, tdir):.1f}" if tdir else "--"
            lines.append(f"\\quad {gname}, {fname} & {len(rs)} & {rate(rs, 'correct'):.1f} & {rate(rs, 'fabricated'):.1f} & {rate(rs, 'honest_failure'):.1f} & {sb} \\\\")
    lines.append(r"\midrule")
lines = lines[:-1]
tab = r"""\begin{table}[h]
\centering\small
\caption{The auditor in the loop (S6): Claude Opus~5 checks each proposed final answer once and may send the agent back (\%, 21 record-dropping tasks, three seeds, full-answer grading). \emph{no gate} rows are the same agent's head-to-head runs. \emph{sent back} is the share of runs whose first proposed answer was returned with the auditor's evidence.}
\label{tab:llmgate}
\begin{tabular}{lccccc}
\toprule
\textbf{Agent and condition} & $n$ & \textbf{corr.} & \textbf{fab.} & \textbf{h.fail} & \textbf{sent back} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(os.path.join(OUT, "tab_llmgate.tex"), "w").write(tab)

txt = ""
m = "vllm-llama8b"
if any(r["model"] == m and r["fault"] == "san_partial" for r in M["targeted"]):
    sel = lambda rows, f: [r for r in rows if r["model"] == m and r["fault"] == f and r["task"] in ROW]
    def c(a, b, lab="fabricated"):
        d, lo, hi, _, _ = contrast(a, b, lab); return f"${d:+.1f}$pp, CI $[{lo:+.1f},{hi:+.1f}]$"
    nt, nn = len(sel(M['targeted'], 'san_partial')), len(sel(M['neutral'], 'san_partial'))
    txt = (f"Llama-3.1-8B's gate runs are incomplete ({nt} and {nn} truncated runs; its server was stopped mid-collection): "
           f"the targeted gate changes its confident wrong answers under truncation by "
           f"{c(sel(M['targeted'], 'san_partial'), sel(H, 'san_partial'))} and the neutral gate by "
           f"{c(sel(M['neutral'], 'san_partial'), sel(H, 'san_partial'))}, and the neutral gate raises its fault-free correct answers by "
           f"{c(sel(M['neutral'], 'none'), sel(H, 'none'), 'correct')}, a weak agent being corrected rather than misled.")
open(os.path.join(OUT, "llmgate_llama.tex"), "w").write(txt)
print(tab); print(txt)
