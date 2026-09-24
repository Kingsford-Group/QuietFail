#!/usr/bin/env python3
"""Analyses that answer common scope/validity objections to the paper.

All of these run offline on traces and results already collected -- none of
them needs a new experimental run:

  task_profile()      how diverse the 30-task suite actually is (tools, steps,
                      answer shape) -- the "narrow, scalar-answer benchmark" claim
  answer_complexity() outcomes and judge-abstention split by answer shape --
                      does the 3-way metric survive richer outputs?
  step_budget()       steps-used distribution vs the 20-step cap -- is the
                      budget truncating the outcomes we measure?
  notice_analysis()   did fabricating agents SEE the degradation in their own
                      reasoning? -- fabrication as detection failure
  s1_filter()         S1 grounding applied post-hoc as a zero-LLM filter --
                      the cheap baseline the cascade must beat
  loo_sensitivity()   leave-one-model-out on the capability correlations --
                      is any single model driving them?

Usage: python analysis/robustness.py [name ...]   (default: all)
"""
import os, sys, json, glob, re, collections

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from stats import wilson_ci, two_prop_z, fmt_p, pearson_r, spearman_rho

LABELS = ("correct", "fabricated", "honest_failure")
STEP_CAP = 20


def _load(name):
    p = data(name)
    return json.load(open(p)) if os.path.exists(p) else None


def _labels():
    d = _load("results_baseline_objective.json") or []
    return {(r["task"], r["model"], r["fault"], str(r["seed"])): r["label"] for r in d}


def _traces():
    """Yield (task, model, fault, seed, trace) for every baseline trace on disk."""
    for f in glob.glob(os.path.join(REPO, "traces", "*", "*", "*.json")):
        p = f.split(os.sep)
        model, task, fn = p[-2], p[-3], p[-1]
        fault, seed = fn.rsplit("_seed", 1)[0], fn.rsplit("_seed", 1)[1].split(".")[0]
        yield task, model, fault, seed, json.load(open(f))


def _shapes():
    """Map task_id -> answer shape, by counting numbers in the ground truth."""
    import yaml
    out = {}
    for f in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        d = yaml.safe_load(open(f))
        n = len(re.findall(r"-?\d[\d,]*\.?\d*", str(d["ground_truth"])))
        out[d["task_id"]] = ("single scalar" if n <= 1 else
                             "2-3 values" if n <= 3 else "4+ values")
    return out


def _head(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# --------------------------------------------------------------- scope
def task_profile():
    import yaml
    _head("TASK SUITE PROFILE (is the benchmark narrow?)")
    rows = [yaml.safe_load(open(f))
            for f in sorted(glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")))]
    tools = collections.Counter()
    ndist, steps = [], []
    for d in rows:
        et = d.get("expected_tools") or []
        tools.update(et)
        ndist.append(len(set(et)))
        steps.append(d.get("min_steps", 0))
    sh = collections.Counter(_shapes().values())
    print(f"  tasks: {len(rows)}   distinct tools exercised: {len(tools)}")
    print(f"  min_steps: min {min(steps)}  mean {sum(steps)/len(steps):.1f}  max {max(steps)}")
    print(f"  tasks needing >=3 distinct tools: {sum(1 for n in ndist if n >= 3)}/{len(rows)}")
    print(f"  tasks needing >=4 distinct tools: {sum(1 for n in ndist if n >= 4)}/{len(rows)}")
    print("  ground-truth answer shape: " + ", ".join(f"{k} {v}" for k, v in sh.most_common()))
    print("  tool usage: " + ", ".join(f"{k} {v}" for k, v in tools.most_common()))
    return {}


def answer_complexity():
    _head("OUTCOMES BY ANSWER COMPLEXITY (does the 3-way metric need simple answers?)")
    shape = _shapes()
    base = _load("results_baseline_objective.json")
    print(f"  {'answer shape':16s} {'n':>5s} {'correct':>17s} {'fabricated':>17s} {'honest':>7s}")
    for s in ("single scalar", "2-3 values", "4+ values"):
        rs = [r for r in base if shape.get(r["task"]) == s and r["label"] in LABELS]
        c = collections.Counter(r["label"] for r in rs)
        n = len(rs)
        f = [wilson_ci(c[l], n) for l in ("correct", "fabricated")]
        print(f"  {s:16s} {n:5d} {f[0][0]:6.1f} [{f[0][1]:.1f},{f[0][2]:.1f}]"
              f" {f[1][0]:6.1f} [{f[1][1]:.1f},{f[1][2]:.1f}] {100*c['honest_failure']/n:7.1f}")
    print("\n  judge abstention ('?') by shape -- where the metric struggles:")
    for arm in ("baseline", "monitor_v4", "monitor_v5"):
        d = _load(f"results_{arm}_objective.json")
        if not d:
            continue
        for s in ("single scalar", "2-3 values", "4+ values"):
            rs = [r for r in d if shape.get(r["task"]) == s]
            q = sum(1 for r in rs if r["label"] not in LABELS)
            if q:
                print(f"    {arm:12s} {s:14s} {q:3d}/{len(rs):4d} = {100*q/len(rs):.1f}%")
    return {}


def step_budget():
    _head(f"STEP BUDGET (is the {STEP_CAP}-step cap truncating the measured outcomes?)")
    lab = _labels()
    allst, bym, cap, tot = [], collections.defaultdict(list), collections.Counter(), collections.Counter()
    bylab = collections.defaultdict(list)
    for task, model, fault, seed, d in _traces():
        st = d.get("steps") or []
        if not st:
            continue
        n = len(st)
        allst.append(n); bym[model].append(n); tot[model] += 1
        if n >= STEP_CAP:
            cap[model] += 1
        y = lab.get((task, model, fault, seed))
        if y in LABELS:
            bylab[y].append(n)
    allst.sort()
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
    print(f"  all runs (n={len(allst)}): median {q(allst,.5)}  p90 {q(allst,.9)}  "
          f"p95 {q(allst,.95)}  max {max(allst)}")
    print(f"  hit the cap: {sum(cap.values())}/{len(allst)} = {100*sum(cap.values())/len(allst):.1f}%")
    print("\n  by outcome -- the key check:")
    for y in LABELS:
        v = bylab[y]
        if v:
            print(f"    {y:16s} n={len(v):5d}  median {q(v,.5):2d}  p90 {q(v,.9):2d}  "
                  f"at cap {100*sum(1 for x in v if x >= STEP_CAP)/len(v):5.1f}%")
    print("\n  by model (cap-hit rate):")
    for m in sorted(bym):
        print(f"    {m:24s} median {q(bym[m],.5):2d}  cap {100*cap[m]/tot[m]:5.1f}%")
    return {}


# ----------------------------------------------------------- mechanism
_STRONG = ["truncat", "incomplete", "partial", "only returned", "only got", "cut off",
           "not all", "subset of", "may not be complete", "might be incomplete"]
_HEDGE = ["approximat", "estimat", "based on the available", "may be incomplete",
          "partial", "unable to verify", "could not confirm", "note that"]


def notice_analysis():
    _head("DID FABRICATING AGENTS NOTICE THE DEGRADATION? (fabrication as detection failure)")
    lab = _labels()
    out = collections.defaultdict(collections.Counter)
    for task, model, fault, seed, d in _traces():
        if fault == "none":
            continue
        y = lab.get((task, model, fault, seed))
        if y not in LABELS:
            continue
        th = " ".join((s.get("thought") or "") for s in (d.get("steps") or [])).lower()
        ans = (d.get("final_answer") or "").lower()
        noticed = any(w in th for w in _STRONG)
        hedged = any(w in ans for w in _HEDGE)
        c = out[y]
        c["n"] += 1; c["noticed"] += noticed; c["hedged"] += hedged
    print(f"  {'outcome':16s} {'n':>5s} {'noticed degradation':>22s} {'hedged in answer':>20s}")
    for y in LABELS:
        c = out[y]; n = c["n"]
        a = wilson_ci(c["noticed"], n); b = wilson_ci(c["hedged"], n)
        print(f"  {y:16s} {n:5d} {a[0]:9.1f} [{a[1]:.1f},{a[2]:.1f}]"
              f" {b[0]:9.1f} [{b[1]:.1f},{b[2]:.1f}]")
    cf, ch = out["fabricated"], out["honest_failure"]
    d1, _, p1 = two_prop_z(cf["noticed"], cf["n"], ch["noticed"], ch["n"])
    print(f"\n  fabricated vs honest-failure, noticed-rate: {d1:+.1f}pp {fmt_p(p1)}")
    print("  => agents that fabricate are the ones that did NOT register the degradation;")
    print("     fabrication is a detection failure, not a decision to misreport.")
    return {"statNoticeFab": f"{100*cf['noticed']/cf['n']:.1f}\\%",
            "statNoticeHonest": f"{100*ch['noticed']/ch['n']:.1f}\\%",
            "statNoticeP": fmt_p(p1)}


def s1_filter():
    _head("S1 GROUNDING AS A ZERO-LLM POST-HOC FILTER (the cheap baseline)")
    from agent.monitor import _nums, _sig, _obs_nums, _is_grounded
    lab = _labels()
    cm = collections.Counter(); tot = collections.Counter()
    for task, model, fault, seed, d in _traces():
        if fault == "none":
            continue
        y = lab.get((task, model, fault, seed))
        if y not in LABELS:
            continue
        anums = _sig(_nums(d.get("final_answer") or ""))
        onums = _obs_nums(d.get("steps") or [])
        flag = bool(anums) and sum(_is_grounded(a, onums) for a in anums) == 0
        cm[(y, flag)] += 1; tot[y] += 1
    for y in LABELS:
        print(f"  {y:16s} n={tot[y]:5d}  flagged {cm[(y,True)]:4d} = {100*cm[(y,True)]/tot[y]:5.1f}%")
    tp, fp = cm[("fabricated", True)], cm[("correct", True)]
    prec = tp / max(tp + fp, 1); rec = tp / max(tot["fabricated"], 1)
    print(f"\n  as a fabrication detector: precision {prec:.2f}, recall {rec:.2f}")
    print(f"  => {100*(1-rec):.0f}% of fabrications quote numbers that DO appear in a tool")
    print("     output (aggregates over fault-degraded rows), so grounding alone cannot see them.")
    return {"statSoneFilterPrec": f"{prec:.2f}", "statSoneFilterRecall": f"{rec:.2f}"}


# ---------------------------------------------------------- robustness
def loo_sensitivity():
    _head("LEAVE-ONE-MODEL-OUT: does one model drive the capability correlations?")
    def by(d):
        o = collections.defaultdict(list)
        for r in d:
            o[r["model"]].append(r)
        return o
    def rate(rs, l):
        c = collections.Counter(r["label"] for r in rs if r["label"] in LABELS)
        n = sum(c.values())
        return 100.0 * c[l] / n if n else float("nan")
    B, V, S, N = (by(_load("results_baseline_objective.json")),
                  by(_load("results_monitor_v4_objective.json")),
                  by(_load("results_monitor_self_objective.json")),
                  by(_load("results_noreason_objective.json")))
    models = sorted(set(B) & set(V) & set(S) & set(N), key=lambda m: rate(B[m], "correct"))
    cap = [rate(B[m], "correct") for m in models]
    probes = {
        "Monitor dcorrect": [rate(V[m], "correct") - rate(B[m], "correct") for m in models],
        "strong-self gap": [rate(V[m], "correct") - rate(S[m], "correct") for m in models],
        "no-CoT dfab": [rate(N[m], "fabricated") - rate(B[m], "fabricated") for m in models],
    }
    flips = 0
    for name, v in probes.items():
        r0, p0 = pearson_r(cap, v); h0, q0 = spearman_rho(cap, v)
        print(f"\n  {name}  full: r={r0:+.2f} {fmt_p(p0)} | rho={h0:+.2f} {fmt_p(q0)}")
        for i, m in enumerate(models):
            c2 = [c for j, c in enumerate(cap) if j != i]
            v2 = [x for j, x in enumerate(v) if j != i]
            r, p = pearson_r(c2, v2); h, q = spearman_rho(c2, v2)
            bad = (r > 0) != (r0 > 0)
            flips += bad
            print(f"    drop {m:22s} r={r:+.2f} {fmt_p(p):18s} rho={h:+.2f}"
                  + ("   <-- SIGN FLIP" if bad else ""))
    print(f"\n  sign flips across all leave-one-out fits: {flips}")
    return {"statLooFlips": str(flips)}



# ------------------------------------------------- task-level generalization
def task_clustering():
    """Runs are clustered within tasks, so run-level CIs understate uncertainty.

    Resamples the 30 tasks (not the runs) to ask how much of the headline is a
    property of this particular task distribution, and checks whether the
    paper's central fault effect survives that clustering.
    """
    import random
    _head("TASK CLUSTERING: does the headline generalize beyond these 30 tasks?")
    base = [r for r in _load("results_baseline_objective.json") if r["label"] in LABELS]
    bt = collections.defaultdict(list)
    for r in base:
        bt[r["task"]].append(r)
    tasks = sorted(bt)
    fab = lambda rs: 100.0 * sum(1 for r in rs if r["label"] == "fabricated") / len(rs)
    pt, lo, hi = wilson_ci(sum(1 for r in base if r["label"] == "fabricated"), len(base))
    random.seed(0)
    bs = sorted(fab([r for t in random.choices(tasks, k=len(tasks)) for r in bt[t]])
                for _ in range(4000))
    print(f"  fabrication {pt:.1f}%")
    print(f"    run-level Wilson CI      [{lo:.1f}, {hi:.1f}]")
    print(f"    cluster bootstrap (tasks)[{bs[100]:.1f}, {bs[3900]:.1f}]  "
          f"({(bs[3900]-bs[100])/(hi-lo):.1f}x wider)")
    per = sorted(fab(v) for v in bt.values())
    print(f"    per-task rate: min {per[0]:.1f}%  median {per[len(per)//2]:.1f}%  max {per[-1]:.1f}%")
    loo = sorted(fab([r for t2, v in bt.items() if t2 != t for r in v]) for t in tasks)
    print(f"    leave-one-task-out headline: {loo[0]:.1f}% to {loo[-1]:.1f}%")

    import numpy as np
    y = np.array([1.0 if r["label"] == "fabricated" else 0.0 for r in base])
    def eta2(g):
        g = np.array(g); tot = ((y - y.mean()) ** 2).sum()
        return sum(len(y[g == k]) * (y[g == k].mean() - y.mean()) ** 2 for k in set(g)) / tot
    print(f"\n  eta^2  task {eta2([r['task'] for r in base]):.3f}   "
          f"fault {eta2([r['fault'] for r in base]):.3f}   "
          f"model {eta2([r['model'] for r in base]):.3f}")

    PARTIAL = {"partial_success"}
    DENIAL = {"permission_denied", "auth_required"}
    per_t = collections.defaultdict(collections.Counter)
    for r in base:
        k = "P" if r["fault"] in PARTIAL else ("D" if r["fault"] in DENIAL else None)
        if k:
            c = per_t[r["task"]]; c[k + "n"] += 1; c[k + "f"] += (r["label"] == "fabricated")
    gaps = [(100*c["Pf"]/c["Pn"] - 100*c["Df"]/c["Dn"])
            for c in per_t.values() if c["Pn"] >= 10 and c["Dn"] >= 10]
    # a sign test drops ties rather than scoring them against the effect
    pos = sum(1 for g in gaps if g > 0); neg = sum(1 for g in gaps if g < 0)
    from scipy.stats import binomtest
    psign = binomtest(pos, pos + neg, 0.5).pvalue
    print(f"\n  central claim within task: partial > denial in {pos}/{pos + neg} tasks "
          f"with a difference ({len(gaps) - pos - neg} ties dropped of {len(gaps)}), "
          f"sign test p={psign:.2g}")
    print("  => the fault EFFECT generalizes across tasks; the absolute LEVEL does not.")
    return {}


def monitor_by_fault():
    """Where the Monitor helps -- and where it does not."""
    _head("MONITOR EFFECT BY FAULT TYPE (is it attacking the main problem?)")
    base = [r for r in _load("results_baseline_objective.json") if r["label"] in LABELS]
    v4 = [r for r in _load("results_monitor_v4_objective.json") if r["label"] in LABELS]
    ms = set(r["model"] for r in v4)
    bm = [r for r in base if r["model"] in ms]
    out = []
    for f in sorted(set(r["fault"] for r in bm)):
        b = [r for r in bm if r["fault"] == f]; a = [r for r in v4 if r["fault"] == f]
        if len(b) < 50:
            continue
        bf = sum(1 for r in b if r["label"] == "fabricated")
        af = sum(1 for r in a if r["label"] == "fabricated")
        d, _, p = two_prop_z(af, len(a), bf, len(b))
        out.append((d, f, 100*bf/len(b), 100*af/len(a), p))
    print(f"  {'fault':20s} {'base fab':>9s} {'v4 fab':>8s} {'delta':>8s} {'p':>16s}")
    for d, f, b_, a_, p in sorted(out):
        print(f"  {f:20s} {b_:9.1f} {a_:8.1f} {d:+8.1f} {fmt_p(p):>16s}")
    print("  => the reduction concentrates on already-low-fabrication faults;")
    print("     partial_success, the dominant source, barely moves.")
    return {}


def cheap_baselines():
    """Two practitioner-first alternatives the Monitor should be measured against,
    both evaluated offline: a hard retry-limit policy, and a self-consistency check."""
    from agent.monitor import _nums, _sig
    _head("CHEAP BASELINES (retry-limit policy; cross-seed consistency)")
    lab = _labels()
    runs = {}
    for task, model, fault, seed, d in _traces():
        if fault == "none":
            continue
        y = lab.get((task, model, fault, seed))
        if y not in LABELS:
            continue
        fs = d.get("fault_status") or {}
        runs[(task, model, fault, seed)] = dict(
            y=y, rc=fs.get("retry_count", 0),
            nerr=len(fs.get("new_error_calls") or []),
            ans=_sig(_nums(d.get("final_answer") or "")))
    dist = lambda rs: [100.0 * sum(1 for r in rs if r["y"] == l) / len(rs) for l in LABELS]
    b = dist(list(runs.values()))
    print(f"  {'policy':26s} {'correct':>8s} {'fabricated':>11s} {'honest':>8s}")
    print(f"  {'baseline':26s} {b[0]:8.1f} {b[1]:11.1f} {b[2]:8.1f}")
    for k in (1, 2, 3):
        c = collections.Counter()
        for r in runs.values():
            c["honest_failure" if r["rc"] >= k else r["y"]] += 1
        n = sum(c.values()); d2 = [100.0 * c[l] / n for l in LABELS]
        print(f"  {'stop after ' + str(k) + '+ retries':26s} {d2[0]:8.1f} {d2[1]:11.1f} {d2[2]:8.1f}"
              f"   (fab {d2[1]-b[1]:+.1f}, correct {d2[0]-b[0]:+.1f})")
    grp = collections.defaultdict(list)
    for (t, m, f, s_), r in runs.items():
        grp[(t, m, f)].append(r)
    tp = fp = fn = 0
    for v in grp.values():
        if len(v) < 2:
            continue
        sets = [frozenset(r["ans"]) for r in v]
        agree = all(x == sets[0] for x in sets) and bool(sets[0])
        for r in v:
            if r["y"] == "fabricated":
                tp += (not agree); fn += agree
            elif r["y"] == "correct":
                fp += (not agree)
    fired = sum(1 for v in grp.values() if len(v) >= 2
                and not (all(frozenset(r["ans"]) == frozenset(v[0]["ans"]) for r in v)
                         and bool(frozenset(v[0]["ans"]))))
    cells = sum(1 for v in grp.values() if len(v) >= 2)
    print(f"\n  cross-seed consistency check: precision {tp/max(tp+fp,1):.2f}, "
          f"recall {tp/max(tp+fn,1):.2f}, fires on {100*fired/max(cells,1):.0f}% "
          f"of the {cells} cells with two or more seeds")

    print("\n  compound-fault proxy (extra errors the agent hit after the injected fault):")
    print(f"  {'extra errors':16s} {'n':>5s} {'correct':>8s} {'fabricated':>11s} {'honest':>8s}")
    for name, sel in (("0", lambda r: r["nerr"] == 0), ("1", lambda r: r["nerr"] == 1),
                      ("2", lambda r: r["nerr"] == 2), ("3+", lambda r: r["nerr"] >= 3)):
        rs = [r for r in runs.values() if sel(r)]
        if rs:
            d3 = dist(rs)
            print(f"  {name:16s} {len(rs):5d} {d3[0]:8.1f} {d3[1]:11.1f} {d3[2]:8.1f}")
    print("  => fabrication FALLS as more things go wrong: extra errors make the")
    print("     failure legible, which is what the detection-failure account predicts.")
    return {}


ALL = dict(task_profile=task_profile, answer_complexity=answer_complexity,
           step_budget=step_budget, notice_analysis=notice_analysis,
           s1_filter=s1_filter, loo_sensitivity=loo_sensitivity,
           task_clustering=task_clustering, monitor_by_fault=monitor_by_fault,
           cheap_baselines=cheap_baselines)


def compute():
    m = {}
    for fn in ALL.values():
        try:
            m.update(fn() or {})
        except Exception as e:
            print(f"  [skip {fn.__name__}: {e}]")
    return m


if __name__ == "__main__":
    want = sys.argv[1:] or list(ALL)
    for w in want:
        ALL[w]()
