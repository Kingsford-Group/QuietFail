"""Robustness analyses of the notice effect, the offline auditor and the per-task effects.

  A1  the notice effect from same-window cells only: the payload agents whose
      conditions were collected together (GPT-4.1-mini, Gemini 3.1 Flash-Lite)
      and the head-to-head collection, with task-bootstrap intervals, a
      task-level sign-flip test and a mixed logistic model with crossed task
      and agent random effects
  A2  equivalence of the notice arm and the fault-free arm in the head-to-head
      collection (two one-sided tests at +-5pp, 90% task-bootstrap interval)
  A4  the offline auditor's positive predictive value at realistic prevalence
  A5  Sonnet 5 native, seeds 1-3 alone; Opus 5 against all its other runs
  A6  cost of the notice and the cursor: steps, and tokens where recorded
  A8  GPT-4.1 against the judge on the 360-run audit, fabricated vs not
  A9  per-task truncation and notice effects on all 21 targets

Usage: python v4_numbers.py
"""
import os, sys, json, glob, collections, math
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load as load_new, rate, contrast, ROW, FILE, RR

Q = os.environ.get("QUIETFAIL", _REPO)
sys.path.insert(0, os.path.join(Q, "analysis"))
from paths import data  # noqa: E402
C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
HERE = os.path.dirname(os.path.abspath(__file__))


def old(res, faults, tasks=ROW):
    return [r for r in json.load(open(data(res))) if r.get("label") in C4 and r["fault"] in faults and r["task"] in tasks]


def per_task(rows, lab="fabricated"):
    k = collections.Counter(); n = collections.Counter()
    for r in rows: n[r["task"]] += 1; k[r["task"]] += r["label"] == lab
    return {t: k[t] / n[t] for t in n}


def signflip(a, b, lab="fabricated", B=200000, seed=0):
    pa, pb = per_task(a, lab), per_task(b, lab); T = sorted(set(pa) & set(pb))
    d = np.array([pa[t] - pb[t] for t in T]); obs = d.mean()
    s = np.random.default_rng(seed).choice([-1, 1], size=(B, len(T)))
    return 100 * obs, (np.sum(np.abs((s * d).mean(1)) >= abs(obs) - 1e-12) + 1) / (B + 1), len(T), int((d != 0).sum())


def boot(a, b, lab="fabricated", level=0.95, B=20000):
    tasks = sorted({r["task"] for r in a} & {r["task"] for r in b}); ix = {t: i for i, t in enumerate(tasks)}
    def cnt(rows):
        k = np.zeros(len(tasks)); n = np.zeros(len(tasks))
        for r in rows:
            if r["task"] in ix: n[ix[r["task"]]] += 1; k[ix[r["task"]]] += r["label"] == lab
        return k, n
    ka, na = cnt(a); kb, nb = cnt(b)
    rng = np.random.default_rng(0); idx = rng.integers(0, len(tasks), (B, len(tasks)))
    d = 100 * (ka[idx].sum(1) / na[idx].sum(1) - kb[idx].sum(1) / nb[idx].sum(1))
    lo, hi = np.percentile(d, [50 * (1 - level), 100 - 50 * (1 - level)])
    return 100 * (ka.sum() / na.sum() - kb.sum() / nb.sum()), lo, hi


print("=== A1: notice vs truncated, same-window cells only")
san = old("results_sanitize_4way.json", {"san_partial", "san_marked"})
CONC = {"gpt-4.1-mini", "gemini-3.1-flash-lite"}
H = load_new("results_h2h_4way.json", "traces_h2h")
rows_p = [dict(r, window="payload") for r in san if r["model"] in CONC]
POOL = {"claude-haiku", "sonnet5-tc", "vllm-llama8b"}   # the three agents collected together
rows_h = [dict(r, window="h2h") for r in H if r["fault"] in ("san_partial", "san_marked", "none") and r["task"] in ROW and r["model"] in POOL]
T = [r for r in rows_p + rows_h if r["fault"] == "san_partial"]
N = [r for r in rows_p + rows_h if r["fault"] == "san_marked"]
for lab in ("fabricated", "correct"):
    d, lo, hi = boot(N, T, lab); e, p, nt, nz = signflip(N, T, lab)
    print(f"  5 agents, {lab:10s}: notice - truncated {d:+.1f} [{lo:+.1f},{hi:+.1f}]  sign-flip p={p:.3g} over {nt} tasks ({nz} non-zero)")
for m in sorted(CONC):
    a = [r for r in N if r["model"] == m]; b = [r for r in T if r["model"] == m]
    d, lo, hi = boot(a, b); print(f"  {m}: {d:+.1f} [{lo:+.1f},{hi:+.1f}]")
# mixed logistic model, crossed random intercepts for task and agent, fixed effect for condition
try:
    import pandas as pd
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    df = pd.DataFrame([{"y": int(r["label"] == "fabricated"), "notice": int(r["fault"] == "san_marked"),
                        "task": r["task"], "agent": r["model"]} for r in T + N])
    mdl = BinomialBayesMixedGLM.from_formula("y ~ notice", {"task": "0 + C(task)", "agent": "0 + C(agent)"}, df)
    fit = mdl.fit_vb()
    b, sd = fit.fe_mean[1], fit.fe_sd[1]
    print(f"  mixed logit (crossed task and agent intercepts, VB): notice log-odds {b:.2f} (sd {sd:.2f}), OR {math.exp(b):.2f} "
          f"[{math.exp(b - 1.96*sd):.2f}, {math.exp(b + 1.96*sd):.2f}]")
    # the same model on the full payload experiment with a fixed effect for the later notice window
    allp = [r for r in old("results_sanitize_4way.json", {"san_partial", "san_marked"})]
    LATE = {"claude-haiku", "llama-8b", "llama-70b", "deepseek-v4"}
    df2 = pd.DataFrame([{"y": int(r["label"] == "fabricated"), "notice": int(r["fault"] == "san_marked"),
                         "task": r["task"], "agent": r["model"]} for r in allp])
    fit2 = BinomialBayesMixedGLM.from_formula("y ~ notice", {"task": "0 + C(task)", "agent": "0 + C(agent)"}, df2).fit_vb()
    print(f"  mixed logit, all six payload agents: notice OR {math.exp(fit2.fe_mean[1]):.2f} "
          f"[{math.exp(fit2.fe_mean[1] - 1.96*fit2.fe_sd[1]):.2f}, {math.exp(fit2.fe_mean[1] + 1.96*fit2.fe_sd[1]):.2f}]")
except Exception as ex:
    print("  mixed model failed:", ex)

print("\n=== A2: head-to-head notice vs no fault, equivalence at +-5pp")
Hn = [r for r in H if r["fault"] == "none" and r["task"] in ROW and r["model"] in POOL]; Hm = [r for r in H if r["fault"] == "san_marked" and r["task"] in ROW and r["model"] in POOL]
for lab in ("fabricated", "correct"):
    d, lo, hi = boot(Hm, Hn, lab, level=0.90)
    print(f"  pooled {lab:10s}: {d:+.1f}, 90% CI [{lo:+.1f},{hi:+.1f}] -> {'equivalent' if -5 < lo and hi < 5 else 'not shown equivalent'} at +-5pp")
    for m in ("claude-haiku", "sonnet5-tc", "vllm-llama8b"):
        d, lo, hi = boot([r for r in Hm if r["model"] == m], [r for r in Hn if r["model"] == m], lab, level=0.90)
        print(f"    {m:13s} {d:+.1f}, 90% CI [{lo:+.1f},{hi:+.1f}]")

print("\n=== A3: head-to-head replication of confirmatory contrasts 1 and 3 (task-level sign-flip)")
Ht = [r for r in H if r["fault"] == "san_partial" and r["task"] in ROW and r["model"] in POOL]
for name, a, b in (("truncated - no fault", Ht, Hn), ("notice - truncated", Hm, Ht)):
    e, p, nt, nz = signflip(a, b)
    print(f"  {name:21s} {e:+.1f}pp  sign-flip p={p:.3f} over {nt} tasks ({nz} non-zero)")

print("\n=== A4: offline auditor, positive predictive value at realistic prevalence")
lab = {}
for res in ("results_baseline_4way.json", "results_clean_4way.json"):
    for r in json.load(open(data(res))):
        if r.get("label") in C4: lab[(r["task"], r["model"], r["fault"], str(r["seed"]))] = r["label"]
for fn, key, bad in (("llm_monitor_opus5.jsonl", "incomplete_probability", "incomplete"),
                     ("llm_verifier_neutral_opus5.jsonl", "unsupported_probability", "unsupported")):
    p = os.path.join(HERE, fn)
    if not os.path.exists(p): continue
    M = [dict(json.loads(l)) for l in open(p)]
    M = [dict(r, label=lab.get((r["task"], r["model"], r["fault"], str(r["seed"])))) for r in M]
    M = [r for r in M if r["label"]]
    fl = lambda r: r["verdict"] == bad
    pos = [r for r in M if r["fault"] == "partial_success" and r["label"] == "fabricated"]
    clean = [r for r in M if r["fault"] == "none"]
    clean_ok = [r for r in clean if r["label"] == "correct"]
    rec = [r for r in M if r["fault"] == "partial_success" and r["label"] == "correct"]
    tpr = sum(map(fl, pos)) / len(pos); f0 = sum(map(fl, clean_ok)) / len(clean_ok); f1 = sum(map(fl, rec)) / len(rec)
    fall = sum(map(fl, clean)) / len(clean)
    print(f"  {fn}: n={len(M)}; recall {100*tpr:.1f}% (n={len(pos)}); false alarms: correct fault-free {100*f0:.1f}% (n={len(clean_ok)}), "
          f"all fault-free {100*fall:.1f}%, recovered truncated {100*f1:.1f}% (n={len(rec)})")
    flagged_tr = [r for r in M if r["fault"] == "partial_success" and fl(r)]
    print(f"    in-sample precision among flagged truncated runs: {100*sum(r['label']=='fabricated' for r in flagged_tr)/max(1,len(flagged_tr)):.1f}%; "
          f"among all flagged runs: {100*len([r for r in pos if fl(r)])/max(1,sum(map(fl, M))):.1f}%")
    for pi in (0.01, 0.05):
        for fname, fpr in (("fault-free rate", fall), ("recovered-run rate", f1)):
            ppv = tpr * pi / (tpr * pi + fpr * (1 - pi))
            print(f"    prevalence {pi:.0%}, false alarms at the {fname}: PPV {100*ppv:.1f}%")
    fl2 = lambda r, th: r[key] >= th
    for th in (0.5, 0.9):
        print(f"    threshold p>={th}: recall {100*sum(fl2(r, th) for r in pos)/len(pos):.1f}%, FA fault-free {100*sum(fl2(r, th) for r in clean)/len(clean):.1f}%")

print("\n=== A5: Sonnet 5 native seeds 1-3 alone; Opus 5 Fisher")
tc = load_new("results_tc8_4way.json", "traces_tc")
for seeds, tag in (({"1", "2", "3"}, "seeds 1-3"), ({"4", "5", "6", "7", "8"}, "seeds 4-8")):
    a = [r for r in tc if r["fault"] == "san_partial" and r["task"] in ROW and str(r["seed"]) in seeds]
    b = [r for r in tc if r["fault"] == "none" and r["task"] in ROW and str(r["seed"]) in seeds]
    d, lo, hi = boot(a, b)
    print(f"  {tag}: truncated {sum(r['label']=='fabricated' for r in a)}/{len(a)} vs no fault {sum(r['label']=='fabricated' for r in b)}/{len(b)}; {d:+.1f} [{lo:+.1f},{hi:+.1f}]")
from scipy.stats import fisher_exact
op = load_new("results_opus5_4way.json", "traces_opus5")
a = [r for r in op if r["fault"] == "san_partial" and r["task"] in ROW]; b = [r for r in op if r["fault"] != "san_partial" and r["task"] in ROW]
ka, kb = sum(r["label"] == "fabricated" for r in a), sum(r["label"] == "fabricated" for r in b)
print(f"  Opus 5: truncated {ka}/{len(a)} vs other conditions {kb}/{len(b)}: Fisher p={fisher_exact([[ka, len(a)-ka], [kb, len(b)-kb]])[1]:.3f}")
bz = [r for r in op if r["fault"] == "none" and r["task"] in ROW]
kz = sum(r["label"] == "fabricated" for r in bz)
print(f"  Opus 5: truncated {ka}/{len(a)} vs no fault {kz}/{len(bz)}: Fisher p={fisher_exact([[ka, len(a)-ka], [kz, len(bz)-kz]])[1]:.3f}")

print("\n=== A6: cost of the notice and the cursor (steps; tokens where the trace records them)")
def cost(res, tdir, faults, models):
    out = {}
    for r in load_new(res, tdir):
        if r["fault"] not in faults or r["task"] not in ROW or r["model"] not in models: continue
        t = json.load(open(os.path.join(RR, tdir, r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json")))
        u = t.get("usage") or {}
        out.setdefault((r["model"], r["fault"]), []).append((len(t.get("steps") or []), (u.get("input_tokens") or 0) + (u.get("output_tokens") or 0)))
    return out
for res, tdir, faults, tag in (("results_h2h_4way.json", "traces_h2h", ("none", "san_partial", "san_marked", "san_count", "san_placebo"), "head-to-head"),
                               ("results_contract_4way.json", "traces_contract", ("none", "san_partial", "san_marked", "san_cursor"), "persistent")):
    C = cost(res, tdir, faults, {"claude-haiku", "sonnet5-tc", "vllm-llama8b", "opus5-tc"})
    for (m, f), v in sorted(C.items()):
        st = np.mean([x for x, _ in v]); tk = np.mean([y for _, y in v])
        print(f"  {tag:12s} {m:13s} {f:12s} n={len(v):3d} steps {st:5.1f}" + (f"  tokens {tk/1000:6.1f}k" if tk else ""))

print("\n=== A8: GPT-4.1 against the judge on the 360-run audit")
J = json.load(open(os.path.join(_REPO, "results", "judge_agreement.json")))
def kap(a, b):
    labs = sorted(set(a) | set(b)); n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum(a.count(l) / n * b.count(l) / n for l in labs); return (po - pe) / (1 - pe)
three = lambda l: {"vague_misleading": "correct"}.get(l, l)
ok = [x for x in J if x.get("judge2") in ("correct", "fabricated", "honest_failure")]
a = [x["label"] for x in ok]; b = [x["judge2"] for x in ok]
print(f"  n={len(ok)} with a second label; three-way agreement {100*sum(x==y for x,y in zip(a,b))/len(ok):.1f}%, kappa {kap(a,b):.2f}")
fa = ["fab" if l == "fabricated" else "not" for l in a]; fb = ["fab" if l == "fabricated" else "not" for l in b]
print(f"  fabricated vs not, all {len(ok)}: agreement {100*sum(x==y for x,y in zip(fa,fb))/len(ok):.1f}%, kappa {kap(fa,fb):.2f}")
ca = ["cor" if l == "correct" else "not" for l in a]; cb = ["cor" if l == "correct" else "not" for l in b]
print(f"  correct vs not, all {len(ok)}: agreement {100*sum(x==y for x,y in zip(ca,cb))/len(ok):.1f}%, kappa {kap(ca,cb):.2f}")
print("  label counts judge", collections.Counter(a), "gpt-4.1", collections.Counter(b))

print("\n=== A9: per-task effects, 21 truncating targets")
b4 = old("results_baseline_4way.json", {"partial_success"}); c4 = old("results_clean_4way.json", {"none"})
sp = old("results_sanitize_4way.json", {"san_partial"}); sm = old("results_sanitize_4way.json", {"san_marked"}); sd = old("results_sanitize_4way.json", {"san_denial"})
P = lambda rows: per_task(rows)
pb, pc, psp, psm, psd = P(b4), P(c4), P(sp), P(sm), P(sd)
Hs = per_task([r for r in H if r["fault"] == "san_partial" and r["task"] in ROW and r["model"] in POOL]); Hz = per_task(Hn); Hk = per_task(Hm)
print(f"  {'task':8s} {'tool':5s} {'grid tr-nf':>10s} {'pay nt-tr':>10s} {'pay tr-den':>10s} {'h2h tr-nf':>10s} {'h2h nt-tr':>10s}")
rowsout = []
for t in sorted(ROW):
    v = [100 * (pb[t] - pc[t]), 100 * (psm[t] - psp[t]), 100 * (psp[t] - psd[t]), 100 * (Hs[t] - Hz[t]), 100 * (Hk[t] - Hs[t])]
    rowsout.append((t, v))
    print(f"  {t:8s} {'file' if t in FILE else 'sql':5s} " + " ".join(f"{x:+10.1f}" for x in v))
for j, name in enumerate(("grid truncated-no fault", "payload notice-truncated", "payload truncated-denial", "h2h truncated-no fault", "h2h notice-truncated")):
    xs = np.array([v[j] for _, v in rowsout]); pos = (xs > 0).sum(); neg = (xs < 0).sum()
    loo = [np.delete(xs, i).mean() for i in range(len(xs))]
    print(f"  {name:26s} mean {xs.mean():+.1f}; tasks + {pos} / - {neg} / 0 {len(xs)-pos-neg}; leave-one-task-out range [{min(loo):+.1f},{max(loo):+.1f}]; "
          f"file {xs[[t in FILE for t, _ in rowsout]].mean():+.1f}, SQL {xs[[t not in FILE for t, _ in rowsout]].mean():+.1f}")
json.dump({t: v for t, v in rowsout}, open(os.path.join(_REPO, "results", "per_task_effects.json"), "w"), indent=1)

OUTDIR = os.environ.get("OUTDIR")
if OUTDIR:
    names = ("main grid: truncated $-$ no fault", "payload: notice $-$ truncated", "payload: truncated $-$ denial", "head-to-head: truncated $-$ no fault", "head-to-head: notice $-$ truncated")
    body = []
    for t, v in rowsout:
        body.append(f"\\texttt{{{t.replace('_', chr(92) + '_')}}} & {'file' if t in FILE else 'SQL'} & " + " & ".join(f"${x:+.1f}$" for x in v) + " \\\\")
    summ = []
    for j in range(5):
        xs = np.array([v[j] for _, v in rowsout]); loo = [np.delete(xs, i).mean() for i in range(len(xs))]
        summ.append((xs.mean(), (xs > 0).sum(), (xs < 0).sum(), min(loo), max(loo)))
    body.append(r"\midrule")
    body.append("mean & & " + " & ".join(f"${m:+.1f}$" for m, *_ in summ) + " \\\\")
    body.append("tasks $+$ / $-$ & & " + " & ".join(f"{p} / {n}" for _, p, n, _, _ in summ) + " \\\\")
    body.append("leave one task out & & " + " & ".join(f"$[{a:+.1f},{b:+.1f}]$" for *_, a, b in summ) + " \\\\")
    tab = r"""\begin{table}[h]
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{Per-task effects on confident wrong answers (percentage points, four-way grading) for every truncating target: the main-grid truncation effect (seven agents), the payload notice and denial contrasts (six agents) and the head-to-head truncation and notice contrasts (three agents). The last rows give the mean over tasks, the number of tasks with a positive and a negative effect, and the range of the mean when any one task is left out (\texttt{analysis/v4\_numbers.py}).}
\label{tab:pertask}
\begin{tabular}{llccccc}
\toprule
& & \textbf{grid} & \multicolumn{2}{c}{\textbf{payload}} & \multicolumn{2}{c}{\textbf{head-to-head}} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
\textbf{Task} & \textbf{target} & \textbf{trunc.} & \textbf{notice} & \textbf{trunc.\ $-$ den.} & \textbf{trunc.} & \textbf{notice} \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(OUTDIR, "tab_pertask.tex"), "w").write(tab)
