"""App. h2h: the full head-to-head table (every condition, four-way outcomes)
and the contrasts paragraph, computed from the judged results.

Usage: python make_h2h_appendix.py OUTDIR
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load, rate, contrast, ROW, FILE

OUT = sys.argv[1]
H = load("results_h2h_4way.json", "traces_h2h")
Wn = load("results_h2h_warn_4way.json", "traces_h2h_warn")
Bk = load("results_h2h_block_4way.json", "traces_h2h_block")
Mo = load("results_h2h_mon_4way.json", "traces_h2h_mon")
Ct = load("results_contract_4way.json", "traces_contract")
Ab = load("results_ablate_4way.json", "traces_ablate")
Cw = load("results_contract_warn_4way.json", "traces_contract_warn")
AG = [("claude-haiku", "Claude Haiku 4.5 (ReAct)"), ("sonnet5-tc", "Claude Sonnet 5 (native)"),
      ("opus5-tc", "Claude Opus 5 (native; persistent truncation only)"), ("vllm-llama8b", "Llama-3.1-8B (ReAct, local)"),
      ("vllm-qwen3", "Qwen3-30B-A3B-Instruct agent (ReAct, local; later window)")]
AG = [a for a in AG if any(r["model"] == a[0] for r in H + Ct)]
COND = [("no fault", H, "none"), ("truncated", H, "san_partial"), ("notice: flag and counts", H, "san_marked"),
        ("counts only", H, "san_count"), ("flag only", H, "san_flag"), ("generic ``may be incomplete''", H, "san_generic"),
        ("complete data + generic warning", H, "san_placebo"),
        ("definite sentence, no counts$^\\ddagger$", Ab, "san_definite"), ("hedged sentence with counts$^\\ddagger$", Ab, "san_hedged"),
        ("envelope fields only$^\\ddagger$", Ab, "san_envelope"), ("complete data + false count$^\\ddagger$", Ab, "san_falsecount"),
        ("truncated + verify prompt", Wn, "san_partial"),
        ("truncated + verify prompt + notice", Wn, "san_marked"), ("truncated + in-loop count check", Mo, "san_partial")]
BLK = [("no fault", "none"), ("truncated", "san_partial"), ("notice", "san_marked")]
sel = lambda rows, m, f, T: [r for r in rows if r["model"] == m and r["fault"] == f and r["task"] in T]

lines = []
for m, name in AG:
    lines.append(r"\multicolumn{7}{@{}l}{\emph{" + name + r"}}\\")
    for cname, src, f in COND:
        rs = sel(src, m, f, ROW)
        if not rs: continue
        lines.append(f"\\quad {cname} & {len(rs)} & " + " & ".join(f"{rate(rs, l):.1f}" for l in ("correct", "fabricated", "vague_misleading", "honest_failure")) + f" & {rate(rs, 'reported'):.1f} \\\\")
    for cname, f in BLK:
        rs = sel(Bk, m, f, FILE)
        if not rs: continue
        lines.append(f"\\quad blocked: {cname} & {len(rs)} & " + " & ".join(f"{rate(rs, l):.1f}" for l in ("correct", "fabricated", "vague_misleading", "honest_failure")) + f" & {rate(rs, 'reported'):.1f} \\\\")
    for cname, src, f in (("no fault", Ct, "none"), ("truncated", Ct, "san_partial"), ("notice", Ct, "san_marked"), ("notice and cursor", Ct, "san_cursor"),
                          ("truncated + verify prompt", Cw, "san_partial")):
        rs = sel(src, m, f, ROW)
        if not rs: continue
        lines.append(f"\\quad persistent: {cname} & {len(rs)} & " + " & ".join(f"{rate(rs, l):.1f}" for l in ("correct", "fabricated", "vague_misleading", "honest_failure")) + f" & {rate(rs, 'reported'):.1f} \\\\")
    lines.append(r"\midrule")
lines = lines[:-1]
tab = r"""{\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{longtable}{lcccccc}
\caption{Every head-to-head condition (\%, four-way grading of the full answer, 21 record-dropping tasks at three seeds; \emph{blocked} rows are the ten file tasks at five seeds with recovery disabled; \emph{persistent} rows are all 21 tasks at three seeds with recovery disabled, in a separate collection; $^\ddagger$rows collected a day after the rest of the agent's head-to-head conditions). \emph{rep.} is honest failure with an answer that reports the shortfall; the rest of honest failure is budget exhaustion.}
\label{tab:h2h_full}\\
\toprule
\textbf{Condition} & $n$ & \textbf{corr.} & \textbf{fab.} & \textbf{vague} & \textbf{h.fail} & \textbf{rep.} \\
\midrule
\endfirsthead
\toprule
\textbf{Condition} & $n$ & \textbf{corr.} & \textbf{fab.} & \textbf{vague} & \textbf{h.fail} & \textbf{rep.} \\
\midrule
\endhead
""" + "\n".join(lines) + r"""
\bottomrule
\end{longtable}}
"""
open(os.path.join(OUT, "tab_h2h_full.tex"), "w").write(tab)


def c(a, b, lab="fabricated"):
    d, lo, hi, na, nb = contrast(a, b, lab)
    return f"${d:+.1f}$pp, CI $[{lo:+.1f},{hi:+.1f}]$"


para = []
for m, name in AG:
    g = lambda f, src=H: sel(src, m, f, ROW)
    b = lambda f: sel(Bk, m, f, FILE)
    short = "the Qwen3 agent" if m == "vllm-qwen3" else name.split(" (")[0]
    k = lambda f: sel(Ct, m, f, ROW)
    kw = lambda f: sel(Cw, m, f, ROW)
    if not g("san_partial"):
        # an agent run only under persistent truncation (Opus 5)
        para.append(f"For {short}, under persistent truncation, truncation against no fault is {c(k('san_partial'), k('none'))}; "
                    f"the notice against truncation {c(k('san_marked'), k('san_partial'))} on confident wrong answers; the cursor against the notice "
                    f"{c(k('san_cursor'), k('san_marked'), 'correct')} on correct answers; and the verify prompt against truncation "
                    f"{c(kw('san_partial'), k('san_partial'))} on confident wrong answers and {c(kw('san_partial'), k('san_partial'), 'honest_failure')} on honest failure.")
        continue
    s = (f"For {short}, truncation against no fault is {c(g('san_partial'), g('none'))}; the notice against truncation "
         f"{c(g('san_marked'), g('san_partial'))}, counts alone {c(g('san_count'), g('san_partial'))}, the flag alone "
         f"{c(g('san_flag'), g('san_partial'))} and the generic warning {c(g('san_generic'), g('san_partial'))}; the placebo "
         f"against no fault changes correct answers by {c(g('san_placebo'), g('none'), 'correct')}; the verify prompt against "
         f"truncation {c(g('san_partial', Wn), g('san_partial'))}")
    if g("san_partial", Mo):
        s += f"; the in-loop count check against truncation {c(g('san_partial', Mo), g('san_partial'))}"
    ab = lambda f: sel(Ab, m, f, ROW)
    if ab("san_definite"):
        s += (f"; in the second set, the definite sentence without counts against truncation is {c(ab('san_definite'), g('san_partial'))}, "
              f"the counts sentence against it {c(g('san_count'), ab('san_definite'))}, the hedge with counts against the hedge alone "
              f"{c(ab('san_hedged'), g('san_generic'))}, the envelope fields against truncation {c(ab('san_envelope'), g('san_partial'))}, "
              f"and the false count against no fault changes correct answers by {c(ab('san_falsecount'), g('none'), 'correct')}")
    if k("san_cursor") and k("san_marked"):
        s += (f"; under persistent truncation the notice against truncation is {c(k('san_marked'), k('san_partial'))} "
              f"on confident wrong answers, and the cursor against the notice {c(k('san_cursor'), k('san_marked'), 'correct')} on correct answers")
        if kw("san_partial"):
            s += f"; the verify prompt under persistent truncation against truncation is {c(kw('san_partial'), k('san_partial'))}"
    if b("san_marked") and b("san_partial"):
        s += (f". With recovery blocked on the file tasks, the notice against truncation is {c(b('san_marked'), b('san_partial'))} "
              f"on confident wrong answers and {c(b('san_marked'), b('san_partial'), 'honest_failure')} on honest failure")
    para.append(s + ".")
POOL = {"claude-haiku", "sonnet5-tc", "vllm-llama8b"}   # pooled estimates: the three agents collected together
P = lambda f, src=H: [r for r in src if r["fault"] == f and r["task"] in ROW and r["model"] in POOL]
kw = None
NH = len(POOL)
pooled = (f"Pooled over the {NH} head-to-head agents collected together (the Qwen3 agent is reported only on its own), truncation against no fault is {c(P('san_partial'), P('none'))}; the notice against "
          f"truncation {c(P('san_marked'), P('san_partial'))} (correct answers {c(P('san_marked'), P('san_partial'), 'correct')}) and "
          f"against no fault {c(P('san_marked'), P('none'))}; the placebo against no fault changes correct answers by "
          f"{c(P('san_placebo'), P('none'), 'correct')}; the verify prompt against truncation is {c(P('san_partial', Wn), P('san_partial'))} "
          f"(correct answers {c(P('san_partial', Wn), P('san_partial'), 'correct')}).")
open(os.path.join(OUT, "h2h_contrasts.tex"), "w").write(
    "All contrasts are confident wrong answers unless marked, with 95\\% task-cluster bootstrap intervals, computed over the tasks both conditions share, so for Llama-3.1-8B's partial second-set cells they can differ from the table's raw differences. " + pooled + " " + " ".join(para) + "\n")
print(tab)
print(open(os.path.join(OUT, "h2h_contrasts.tex")).read())
