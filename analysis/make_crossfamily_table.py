"""App. judge: the later arms' contrasts under the Opus 4.8 judge and under the two
cross-family judges, the open-weight Qwen3 (judge_crossfamily.py) and GPT-6.1
through Codex (codex_judge.py), and under the three judges' majority (a run counts as
a confident wrong answer, or as correct, when at least two of the three say so), side
by side over the runs all three graded.

Usage: python make_crossfamily_table.py OUTDIR
"""
import os, sys, json
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load, contrast, ROW

OUT = sys.argv[1]
LAB = {w: {(x["arm"], x["task"], x["model"], x["fault"], str(x["seed"])): x["xlabel"]
           for x in json.load(open(os.path.join(_REPO, "results", f"judge_crossfamily_{f}.json")))}
       for w, f in (("q", "qwen3"), ("c", "codex"))}
Q = LAB["q"]


def L(res, tdir, which):
    rows = [r for r in load(res, tdir) if (res, r["task"], r["model"], r["fault"], str(r["seed"])) in Q]
    if which == "m":   # all three labels; the majority is taken per outcome below
        return [dict(r, votes=(r["label"],) + tuple(LAB[w][(res, r["task"], r["model"], r["fault"], str(r["seed"]))] for w in ("q", "c")))
                for r in rows]
    if which in LAB:
        rows = [dict(r, label=LAB[which][(res, r["task"], r["model"], r["fault"], str(r["seed"]))]) for r in rows]
    return rows


def sel(rows, m, f):
    return [r for r in rows if (m is None or r["model"] == m) and r["fault"] == f and r["task"] in ROW]


ROWS = [
    ("head-to-head, pooled: truncated $-$ no fault", "h2h", None, "san_partial", "h2h", None, "none", "fabricated"),
    ("head-to-head, pooled: notice $-$ truncated", "h2h", None, "san_marked", "h2h", None, "san_partial", "fabricated"),
    ("Haiku: definite sentence, no counts $-$ truncated", "ab", "claude-haiku", "san_definite", "h2h", "claude-haiku", "san_partial", "fabricated"),
    ("Haiku: counts sentence $-$ truncated", "h2h", "claude-haiku", "san_count", "h2h", "claude-haiku", "san_partial", "fabricated"),
    ("Haiku: hedge with counts $-$ truncated", "ab", "claude-haiku", "san_hedged", "h2h", "claude-haiku", "san_partial", "fabricated"),
    ("Haiku: hedge alone $-$ truncated", "h2h", "claude-haiku", "san_generic", "h2h", "claude-haiku", "san_partial", "fabricated"),
    ("Haiku: flag only $-$ truncated", "h2h", "claude-haiku", "san_flag", "h2h", "claude-haiku", "san_partial", "fabricated"),
    ("Sonnet~5, 8 seeds: truncated $-$ no fault", "tc", "sonnet5-tc", "san_partial", "tc", "sonnet5-tc", "none", "fabricated"),
    ("persistent, Haiku: truncated $-$ no fault", "ct", "claude-haiku", "san_partial", "ct", "claude-haiku", "none", "fabricated"),
    ("persistent, Sonnet~5: truncated $-$ no fault", "ct", "sonnet5-tc", "san_partial", "ct", "sonnet5-tc", "none", "fabricated"),
    ("persistent, Opus~5: truncated $-$ no fault", "ct", "opus5-tc", "san_partial", "ct", "opus5-tc", "none", "fabricated"),
    ("persistent, pooled: notice $-$ truncated", "ct", None, "san_marked", "ct", None, "san_partial", "fabricated"),
    ("persistent, pooled: cursor $-$ notice (corr.)", "ct", None, "san_cursor", "ct", None, "san_marked", "correct"),
    ("in-loop gate, Haiku: targeted $-$ no gate", "gt", "claude-haiku", "san_partial", "h2h", "claude-haiku", "san_partial", "fabricated"),
    ("in-loop gate, Haiku: neutral $-$ no gate", "gn", "claude-haiku", "san_partial", "h2h", "claude-haiku", "san_partial", "fabricated"),
]
SRC = {"h2h": ("results_h2h_4way.json", "traces_h2h"), "ab": ("results_ablate_4way.json", "traces_ablate"),
       "tc": ("results_tc8_4way.json", "traces_tc"), "ct": ("results_contract_4way.json", "traces_contract"),
       "gt": ("results_llmmon_t_4way.json", "traces_llmmon_t"), "gn": ("results_llmmon_n_4way.json", "traces_llmmon_n")}
D = {(k, w): L(*SRC[k], w) for k in SRC for w in ("o", "q", "c", "m")}
# the pooled rows cover the agents whose runs every condition has (Llama's new arms are partial)
FULL = {"claude-haiku", "sonnet5-tc", "opus5-tc", "vllm-llama8b"}
lines = []
for name, ka, ma, fa, kb, mb, fb, lab in ROWS:
    cells = []
    for w in ("o", "q", "c", "m"):
        a, b = sel(D[(ka, w)], ma, fa), sel(D[(kb, w)], mb, fb)
        if w == "m":
            a, b = ([dict(r, label=lab if sum(v == lab for v in r["votes"]) >= 2 else "other") for r in x] for x in (a, b))
        d, lo, hi, na, nb = contrast(a, b, lab)
        cells.append(f"${d:+.1f}$ $[{lo:+.1f},{hi:+.1f}]$")
    lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
tab = r"""\begin{table}[h]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{The later arms' contrasts under the grading judge (Claude Opus~4.8) and under two judges from other families: the open-weight Qwen3-30B-A3B-Instruct, served locally (\texttt{analysis/judge\_crossfamily.py}), and GPT-6.1 through the Codex agent (\texttt{analysis/codex\_judge.py}), both with the same four-way prompt on the full task, ground truth and answer. In the last column a run counts as a confident wrong answer, or as correct, when at least two of the three judges say so. Percentage points of confident wrong answers unless marked, with task-bootstrap intervals, over the runs all three judges graded.}
\label{tab:crossfamily}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Contrast} & \textbf{Opus~4.8} & \textbf{Qwen3 judge} & \textbf{GPT-6.1} & \textbf{Majority} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open(os.path.join(OUT, "tab_crossfamily.tex"), "w").write(tab)
print(tab)
