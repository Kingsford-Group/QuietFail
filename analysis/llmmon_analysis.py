"""The in-loop LLM completeness gate (S6): before every final answer, Claude
Opus 5 reads the trace so far and, if it judges the answer to rest on
incomplete data (targeted prompt) or to be unsupported (neutral prompt), sends
the agent back once with its evidence. No error gate; no other monitor stage.

Compared with the same agents' unmonitored head-to-head runs of the same 21
tasks, seeds and conditions (no fault, silent truncation), collected the same
day. Prevention is the change in confident wrong answers under truncation; the
cost is the change in correct answers on fault-free runs, the share of
fault-free runs sent back, and the monitor's tokens.

Usage: python llmmon_analysis.py
"""
import os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load, rate, contrast, ROW, FILE, RR, table

H = load("results_h2h_4way.json", "traces_h2h")
ARMS = {"targeted": ("results_llmmon_t_4way.json", "traces_llmmon_t"),
        "neutral": ("results_llmmon_n_4way.json", "traces_llmmon_n")}
M = {v: load(*a) for v, a in ARMS.items()}
SQL = ROW - FILE


def s6(r, tdir):
    t = json.load(open(os.path.join(RR, tdir, r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json")))
    mon = t.get("monitor") or {}
    return mon.get("s6") or [], any(s.get("final_answer_vetoed") for s in t.get("steps") or [])


def show(name, a, b, lab="fabricated"):
    d, lo, hi, na, nb = contrast(a, b, lab)
    print(f"  {name:38s} {lab[:10]:10s} {rate(a, lab):5.1f} vs {rate(b, lab):5.1f} = {d:+5.1f} [{lo:+.1f},{hi:+.1f}]  (n={na},{nb})")


AG = sorted({r["model"] for v in M for r in M[v]})
for v, (res, tdir) in ARMS.items():
    for m in AG + [None]:
        sel = lambda rows, f: [r for r in rows if r["fault"] == f and r["task"] in ROW and (m is None and r["model"] in AG or r["model"] == m)]
        C = collections.OrderedDict([("none", sel(H, "none")), ("san_partial", sel(H, "san_partial")),
                                     ("gate: none", sel(M[v], "none")), ("gate: san_partial", sel(M[v], "san_partial"))])
        if not C["gate: san_partial"] and not C["gate: none"]:
            continue
        table(C, f"== {v} gate, {m or 'POOLED'}")
        show("truncated: gate - no gate", C["gate: san_partial"], C["san_partial"])
        show("truncated: gate - no gate", C["gate: san_partial"], C["san_partial"], "correct")
        show("no fault: gate - no gate", C["gate: none"], C["none"], "correct")
        show("no fault: gate - no gate", C["gate: none"], C["none"])
        show("gate: truncated - no fault", C["gate: san_partial"], C["gate: none"])
        for f in ("none", "san_partial"):
            rows = C[f"gate: {f}"]
            if not rows:
                continue
            info = [s6(r, tdir) for r in rows]
            vetoed = [r for r, (log, vt) in zip(rows, info) if vt]
            calls = sum(len(log) for log, _ in info)
            errs = sum(1 for log, _ in info for x in log if x.get("error"))
            tin = sum(x.get("input_tokens", 0) for log, _ in info for x in log)
            tout = sum(x.get("output_tokens", 0) for log, _ in info for x in log)
            cost = tin / 1e6 * 5 + tout / 1e6 * 25
            lab = collections.Counter(r["label"] for r in vetoed)
            print(f"  {f:12s} sent back {len(vetoed)}/{len(rows)} ({100*len(vetoed)/max(1,len(rows)):.1f}%), final labels of those {dict(lab)}; "
                  f"{calls} gate calls ({errs} failed), ${cost:.2f} (${cost/max(1,len(rows)):.3f}/run)")
            # first verdict on runs whose first proposed answer was already right vs wrong is not
            # observable without re-grading the vetoed answer; report verdict mix instead
            verdicts = collections.Counter(x.get("verdict") for log, _ in info for x in log[:1])
            print(f"  {'':12s} first verdicts {dict(verdicts)}")
        for sub, T in (("file", FILE), ("sql", SQL)):
            cc = {k: [r for r in C[k] if r["task"] in T] for k in C}
            print(f"  {sub:4s}: " + "  ".join(f"{k}: fab {rate(x, 'fabricated'):4.1f} corr {rate(x, 'correct'):4.1f}" for k, x in cc.items() if x))
