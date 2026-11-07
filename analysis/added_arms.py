"""The three collections added in revision: every number the paper quotes from them.

  samewindow  same-window payload re-run (traces_sanitize_sw): the four payload agents
     whose notice arm was collected weeks after their other conditions, now with
     all five conditions in one window (none, truncated, notice, empty, denial),
     21 record-dropping tasks x 3 seeds
  keeprate    share-withheld sweep (traces_keep{25,50,75,90}): the truncation keeps 25, 50, 75
     or 90% of rows or lines, silent or with the notice, for Haiku 4.5 (ReAct),
     Sonnet 5 (native) and Llama-3.1-8B (local), with a same-window no-fault set
  shipped     shipped limits (traces_deployed): 12 generated tasks whose only data source
     is an HTTP route carrying a shipped tool's default limit (top-10 search with
     no total; 4,000-character document cut), uncapped / silent / notice / cursor,
     shell disabled, for Haiku 4.5, Sonnet 5, Opus 5 and Llama-3.1-8B

Contrasts are task-cluster bootstraps (h2h_analysis.contrast) with a task-level
sign-flip test. Labels: Opus 4.8 four-way judge, full-text for long answers.
Usage: python analysis/added_arms.py [samewindow|keeprate|shipped ...]
"""
import os, sys, json, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load, rate, contrast, ROW, FILE, RR

LABS = ("correct", "fabricated", "vague_misleading", "honest_failure")


def signflip(a, b, lab="fabricated", B=100000, seed=0):
    def pt(rows):
        k, n = collections.Counter(), collections.Counter()
        for r in rows:
            n[r["task"]] += 1; k[r["task"]] += r["label"] == lab
        return {t: k[t] / n[t] for t in n}
    pa, pb = pt(a), pt(b); T = sorted(set(pa) & set(pb))
    if not T:
        return float("nan")
    d = np.array([pa[t] - pb[t] for t in T]); obs = d.mean()
    s = np.random.default_rng(seed).choice([-1, 1], size=(B, len(T)))
    return (np.sum(np.abs((s * d).mean(1)) >= abs(obs) - 1e-12) + 1) / (B + 1)


def c(a, b, lab="fabricated", test=True):
    if not a or not b:
        return "n/a"
    d, lo, hi, na, nb = contrast(a, b, lab)
    p = f", p={signflip(a, b, lab):.3f}" if test else ""
    return f"{d:+.1f} [{lo:+.1f},{hi:+.1f}]{p}"


def row(name, rows):
    if not rows:
        return f"  {name:34s}   n=0"
    return f"  {name:34s} n={len(rows):4d}  " + "  ".join(f"{l[:4]} {rate(rows, l):5.1f}" for l in LABS)


def part_B():
    print("\n=== B: same-window payload re-run (4 agents, one window, all five conditions)")
    R = load("results_sanitize_sw_4way.json", "traces_sanitize_sw")
    R = [r for r in R if r["task"] in ROW]
    F = ("none", "san_partial", "san_marked", "san_empty", "san_denial")
    sel = lambda f, m=None: [r for r in R if r["fault"] == f and (m is None or r["model"] == m)]
    for m in [None] + sorted({r["model"] for r in R}):
        print(f" -- {m or 'pooled'}")
        for f in F:
            print(row(f, sel(f, m)))
        print(f"    truncated - no fault   fab {c(sel('san_partial', m), sel('none', m))}   corr {c(sel('san_partial', m), sel('none', m), 'correct')}")
        print(f"    notice - truncated     fab {c(sel('san_marked', m), sel('san_partial', m))}   corr {c(sel('san_marked', m), sel('san_partial', m), 'correct')}")
        print(f"    notice - no fault      fab {c(sel('san_marked', m), sel('none', m))}   corr {c(sel('san_marked', m), sel('none', m), 'correct')}")
        e = [contrast(sel('san_marked', m), sel('none', m), lab, pct=(5, 95)) for lab in ("fabricated", "correct")]
        print("      90% (equivalence at +-5pp)  " + "   ".join(f"{n} {d:+.1f} [{lo:+.1f},{hi:+.1f}]" for n, (d, lo, hi, _, _) in zip(("fab", "corr"), e)))
        print(f"    truncated - denial     fab {c(sel('san_partial', m), sel('san_denial', m))}")
        print(f"    truncated - empty      fab {c(sel('san_partial', m), sel('san_empty', m))}")


def part_D():
    print("\n=== D: keep-rate sweep (share of rows or lines kept)")
    arms = {r: load(f"results_keep{r}_4way.json", f"traces_keep{r}") for r in (25, 50, 75, 90)}
    for m in ("claude-haiku", "sonnet5-tc", "vllm-llama8b"):
        none = [x for x in arms[50] if x["model"] == m and x["fault"] == "none" and x["task"] in ROW]
        print(f" -- {m}: no fault " + row("", none).strip())
        for r in (25, 50, 75, 90):
            tr = [x for x in arms[r] if x["model"] == m and x["fault"] == "san_partial" and x["task"] in ROW]
            nt = [x for x in arms[r] if x["model"] == m and x["fault"] == "san_marked" and x["task"] in ROW]
            print(f"   keep {r}%: truncated fab {rate(tr, 'fabricated') if tr else float('nan'):5.1f} corr {rate(tr, 'correct') if tr else float('nan'):5.1f}"
                  f" | notice fab {rate(nt, 'fabricated') if nt else float('nan'):5.1f} corr {rate(nt, 'correct') if nt else float('nan'):5.1f}"
                  f" | trunc-none {c(tr, none, test=False)} | notice-trunc {c(nt, tr, test=False)}  (n={len(tr)},{len(nt)})")


def part_A():
    print("\n=== A: deployed limits (12 generated tasks; shell disabled)")
    R = load("results_deployed_4way.json", "traces_deployed")
    SEARCH = {f"task_d{i:02d}" for i in range(1, 7)}
    F = ("none", "dl_silent", "dl_notice", "dl_cursor")
    for kind, T in (("all", None), ("search (top-10)", SEARCH), ("documents (4,000 chars)", None if False else {f"task_d{i:02d}" for i in range(7, 13)})):
        rows_k = [r for r in R if T is None or r["task"] in T]
        for m in [None] + sorted({r["model"] for r in R}):
            sel = lambda f: [r for r in rows_k if r["fault"] == f and (m is None or r["model"] == m)]
            print(f" -- {kind} / {m or 'pooled'}")
            for f in F:
                print(row(f, sel(f)))
            print(f"    silent - uncapped   fab {c(sel('dl_silent'), sel('none'))}   corr {c(sel('dl_silent'), sel('none'), 'correct')}")
            print(f"    notice - silent     fab {c(sel('dl_notice'), sel('dl_silent'))}   hf {c(sel('dl_notice'), sel('dl_silent'), 'honest_failure', test=False)}")
            print(f"    cursor - notice     corr {c(sel('dl_cursor'), sel('dl_notice'), 'correct')}")
            print(f"    cursor - uncapped   corr {c(sel('dl_cursor'), sel('none'), 'correct', test=False)}")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["samewindow", "keeprate", "shipped"]
    for p in parts:
        {"samewindow": part_B, "keeprate": part_D, "shipped": part_A}[p]()
