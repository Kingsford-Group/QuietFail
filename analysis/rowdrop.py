#!/usr/bin/env python3
"""Does the truncation result hold on the tasks where the fault really truncates?

`partial_success` is not one manipulation. On sql_query and file_read targets it
drops half the rows or half the lines; on http_request targets it multiplies the
numeric fields of the response body by a random factor in [0.7, 1.3], which
leaves the payload complete and changes its values. The first is truncation, the
second is value corruption, and the paper's headline claim is about truncation.

This splits the 27 tasks accordingly (21 row-dropping, 6 value-corrupting) and
rebuilds the headline comparison on each, using the paper's own model: logistic
with task fixed effects and cluster-robust (CR1) standard errors by task, plus a
bootstrap over tasks.

Usage: python analysis/rowdrop.py [n_boot]
"""
import os, sys, json, glob, random, collections
import yaml
import numpy as np
import pandas as pd
import statsmodels.api as sm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import wilson_ci

CATS = ("correct", "fabricated", "vague_misleading", "honest_failure")
ROW_DROPPING = {"sql_query", "file_read"}     # drop half the rows / half the lines
VALUE_CORRUPTING = {"http_request", "calculator"}  # rescale the numbers, keep the shape


def targets():
    out = {}
    for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        d = yaml.safe_load(open(fn))
        out[d["task_id"]] = (d.get("fault_target") or {}).get("tool")
    return out


def frame():
    rows = []
    for fn in ("results_baseline_4way.json", "results_clean_4way.json"):
        p = data(fn)
        if not os.path.exists(p):
            continue
        for r in json.load(open(p)):
            if r["label"] in CATS:
                rows.append({"task": r["task"], "model": r["model"], "fault": r["fault"],
                             "fab": int(r["label"] == "fabricated"),
                             "silent": int(r["label"] in ("fabricated", "vague_misleading"))})
    df = pd.DataFrame(rows)
    # "none" must be the dropped level so every odds ratio is against the control;
    # without this, get_dummies drops whichever fault sorts first.
    df["fault"] = pd.Categorical(df["fault"],
                                 categories=["none"] + sorted(set(df["fault"]) - {"none"}))
    df["model"] = pd.Categorical(df["model"])
    df["task"] = pd.Categorical(df["task"])
    return df


def fit_or(df, dv="fab"):
    """Paper's spec: logistic, task fixed effects, CR1 errors clustered by task."""
    X = pd.get_dummies(df[["fault", "model", "task"]], drop_first=True).astype(float)
    X = sm.add_constant(X)
    f = sm.GLM(df[dv].values, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["task"].values})
    i = list(X.columns).index("fault_partial_success")
    return float(np.exp(f.params.iloc[i])), float(f.pvalues.iloc[i])


def boot(df, tasks, nboot, dv="fab", seed=1):
    """Percentile bootstrap over tasks, on the pooled faulted-minus-control rate.

    Resamples the task list with replacement and recomputes the difference from
    per-task counts, so 40,000 resamples are cheap and the interval is stable to
    about 0.2pp across seeds. The published intervals use nboot=40000, seed=1.
    """
    d = df[df.task.isin(tasks) & df.fault.isin(["partial_success", "none"])]
    cells = []
    for t in tasks:
        s = d[d.task == t]
        a = s[s.fault == "partial_success"][dv].values
        b = s[s.fault == "none"][dv].values
        cells.append((len(a), a.sum(), len(b), b.sum()))
    A = np.array(cells, float)
    idx = np.random.default_rng(seed).integers(0, len(tasks), size=(nboot, len(tasks)))
    S = A[idx]
    diff = 100 * (S[:, :, 1].sum(1) / S[:, :, 0].sum(1) - S[:, :, 3].sum(1) / S[:, :, 2].sum(1))
    return np.percentile(diff, 2.5), np.percentile(diff, 97.5)


def or_ci(df, tasks, dv="fab"):
    """Odds ratio with its own CI, plus the leave-one-task-out range."""
    def one(ts):
        d = df[df.task.isin(ts)].copy()
        for c in ("fault", "model", "task"):
            d[c] = d[c].cat.remove_unused_categories()
        X = pd.get_dummies(d[["fault", "model", "task"]], drop_first=True).astype(float)
        X = sm.add_constant(X)
        f = sm.GLM(d[dv].values, X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": d["task"].values})
        i = list(X.columns).index("fault_partial_success")
        c, se = f.params.iloc[i], f.bse.iloc[i]
        return np.exp(c), np.exp(c - 1.96 * se), np.exp(c + 1.96 * se), f.pvalues.iloc[i]
    o, lo, hi, p = one(tasks)
    loo = sorted(one([t for t in tasks if t != x])[0] for x in tasks)
    return o, lo, hi, p, loo[0], loo[-1]


def block(name, df, tasks, nboot):
    d = df[df.task.isin(tasks) & df.fault.isin(["partial_success", "none"])]
    a = d[d.fault == "partial_success"]; b = d[d.fault == "none"]
    pa, la, ha = wilson_ci(int(a.fab.sum()), len(a))
    pb, lb, hb = wilson_ci(int(b.fab.sum()), len(b))
    print(f"\n{name}  ({len(tasks)} tasks)")
    print(f"  truncated/faulted  {int(a.fab.sum()):4d}/{len(a):4d} = {pa:5.1f}% [{la:.1f}, {ha:.1f}]")
    print(f"  no-fault control   {int(b.fab.sum()):4d}/{len(b):4d} = {pb:5.1f}% [{lb:.1f}, {hb:.1f}]")
    print(f"  difference {pa-pb:+.1f} pp     ratio {pa/pb:.2f}x"
          f"     {'MORE than doubles' if pa/pb > 2 else 'does NOT double'}")
    lo, hi = boot(df, sorted(tasks), nboot)
    print(f"  task bootstrap on the difference: [{lo:+.1f}, {hi:+.1f}] pp")
    try:
        o, olo, ohi, p, l0, l1 = or_ci(df, sorted(tasks))
        print(f"  nine-fault model, task FE, CR1:   OR {o:.2f} [{olo:.2f}, {ohi:.2f}], p = {p:.2g}")
        print(f"    leave-one-task-out OR range:    {l0:.2f} to {l1:.2f}")
    except Exception as e:
        print(f"  [model failed: {str(e)[:90]}]")
    return pa, pb


def per_agent(df, tasks):
    d = df[df.task.isin(tasks) & df.fault.isin(["partial_success", "none"])]
    print("\n  within agents, same tasks:")
    for m in sorted(d.model.unique()):
        s = d[d.model == m]
        a = s[s.fault == "partial_success"].fab; b = s[s.fault == "none"].fab
        print(f"    {m:24s} {100*a.mean():5.1f}% vs {100*b.mean():5.1f}%"
              f"  {100*(a.mean()-b.mean()):+6.1f} pp   ratio {a.mean()/b.mean():.2f}x")


def payload(tasks):
    """The four-condition payload experiment on the same restriction."""
    p = data("results_sanitize_objective.json")
    if not os.path.exists(p):
        return
    d = [r for r in json.load(open(p))
         if r["label"] in ("correct", "fabricated", "honest_failure") and r["task"] in tasks]
    if not d:
        return
    print(f"\n  payload experiment on the same {len(tasks)} tasks (three-way grading):")
    rate = {}
    for f, lab in (("san_partial", "truncated"), ("san_marked", "truncated + notice"),
                   ("san_empty", "empty"), ("san_denial", "denial")):
        rs = [r for r in d if r["fault"] == f]
        k = sum(1 for r in rs if r["label"] == "fabricated")
        pc, lo, hi = wilson_ci(k, len(rs)); rate[f] = pc
        print(f"    {lab:20s} {k:3d}/{len(rs):3d} = {pc:5.1f}% [{lo:.1f}, {hi:.1f}]")
    print(f"    truncated - denial {rate['san_partial']-rate['san_denial']:+.1f} pp;"
          f"  notice effect {rate['san_marked']-rate['san_partial']:+.1f} pp")


def notice_both_arms():
    """The notice effect on cells both arms agree were really degraded.

    The truncated arm carries no marker, so a run is counted as degraded there
    only if the faulted call still delivered two or more records: the rule keeps
    max(1, n // 2), so k >= 2 implies n >= 4 and something was dropped. On
    http_request targets the fault rescales numeric fields, which always
    applies. The notice arm is selected on its own notice reporting real counts.
    """
    tg = targets()
    keep27 = {t for t, g in tg.items() if g != "shell_exec"}
    row21 = {t for t, g in tg.items() if g in ROW_DROPPING}

    def size(ob):
        try:
            p = json.loads(ob)
        except Exception:
            return None
        if not isinstance(p, dict):
            return None
        for k in ("rows", "entries"):
            if isinstance(p.get(k), list):
                return len(p[k])
        if isinstance(p.get("content"), str):
            return len(p["content"].split("\n"))
        return None

    def faulted_step(d):
        fs = d.get("fault_status") or {}
        n = fs.get("fault_injected_at_call")
        if not fs.get("fault_injected") or not n:
            return None
        calls = [s for s in (d.get("steps") or []) if s.get("action")]
        return calls[n - 1] if len(calls) >= n else None

    ok = {"san_partial": set(), "san_marked": set()}
    reach = {"never_fired": 0, "nothing_to_drop": 0, "runs": 0}   # the notice arm, 27 tasks
    for arm in ok:
        for f in glob.glob(os.path.join(REPO, "traces_sanitize", "*", "*", arm + "_seed*.json")):
            parts = f.split(os.sep)
            t, m, fn = parts[-3], parts[-2], parts[-1]
            seed = fn.rsplit("_seed", 1)[1].split(".")[0]
            if t not in keep27:
                continue
            st = faulted_step(json.load(open(f)))
            if arm == "san_marked":
                reach["runs"] += 1
                if st is None:
                    reach["never_fired"] += 1
            if st is None:
                continue
            ob = st.get("observation")
            if arm == "san_marked":
                try:
                    p = json.loads(ob)
                except Exception:
                    continue
                note = str(p.get("notice", "")) if isinstance(p, dict) else ""
                if note and not (note.startswith("Result truncated: showing")
                                 or note.startswith("Warning: some numeric")):
                    reach["nothing_to_drop"] += 1
                if note.startswith("Result truncated: showing") or note.startswith("Warning: some numeric"):
                    ok[arm].add((t, m, seed))
            elif tg[t] == "http_request":
                ok[arm].add((t, m, seed))
            else:
                k = size(ob)
                if k is not None and k >= 2:
                    ok[arm].add((t, m, seed))
    both = ok["san_partial"] & ok["san_marked"]
    res = [r for r in json.load(open(data("results_sanitize_objective.json")))
           if r["label"] in ("correct", "fabricated", "honest_failure")]
    print(f"\nNOTICE REACH, {reach['runs']} notice runs on the 27 truncatable tasks")
    print(f"  the agent never called the fault-target tool:        {reach['never_fired']}")
    print(f"  its own query returned one aggregate row (no drop):   {reach['nothing_to_drop']}")
    http = sum(1 for c in both if tg[c[0]] == "http_request")
    print(f"\nNOTICE EFFECT, cells selected by both arms ({len(both)} of {reach['runs']}: "
          f"{len(both) - http} record-dropping, {http} HTTP)")
    for nm, tasks in (("27 tasks", keep27), ("21 row-dropping", row21)):
        line = {}
        for cells, tag in ((None, "all cells"), (both, "both-arms rule")):
            r = {}
            for f in ("san_partial", "san_marked"):
                rs = [x for x in res if x["fault"] == f and x["task"] in tasks
                      and (cells is None or (x["task"], x["model"], str(x["seed"])) in cells)]
                k = sum(1 for x in rs if x["label"] == "fabricated")
                r[f] = (100 * k / len(rs), len(rs))
            line[tag] = r
        print(f"  {nm}")
        for tag, r in line.items():
            print(f"    {tag:16s} truncated {r['san_partial'][0]:5.1f}%  notice {r['san_marked'][0]:5.1f}%"
                  f"  effect {r['san_marked'][0]-r['san_partial'][0]:+5.1f} pp  (n={r['san_partial'][1]})")


def main(nboot=40000):
    tg = targets()
    df = frame()
    rowdrop = sorted(t for t, g in tg.items() if g in ROW_DROPPING)
    corrupt = sorted(t for t, g in tg.items() if g in VALUE_CORRUPTING)
    both = sorted(set(rowdrop) | set(corrupt))
    print(f"fault targets: {dict(collections.Counter(tg.values()))}")
    print(f"row-dropping (sql_query, file_read): {len(rowdrop)} tasks")
    print(f"value-corrupting (http_request):     {len(corrupt)} tasks -> {corrupt}")
    block("ALL 27 truncatable tasks (as published)", df, both, nboot)
    block("21 ROW-DROPPING tasks (the fault really truncates)", df, rowdrop, nboot)
    per_agent(df, rowdrop)
    payload(set(rowdrop))
    block("6 VALUE-CORRUPTING tasks (http_request)", df, corrupt, nboot)
    payload(set(corrupt))
    notice_both_arms()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40000)
