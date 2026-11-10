"""Head-to-head collection: one concurrent collection per agent, same tasks,
seeds, scaffold and judge, crossing the completeness notice with its ablations,
a placebo, the agent-side warning, blocked recovery and an in-loop completeness
monitor. Also the frontier arms (Sonnet 5 at eight seeds, Opus 5).

Usage: python h2h_analysis.py   (reads results/results_*_4way.json)
"""
import os, sys, json, glob, collections
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, yaml

RR = os.environ.get("WORKREPO", _REPO)
C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
ROW, FILE, HTTP = set(), set(), set()
for fn in glob.glob(os.path.join(RR, "tasks", "envs", "*.yaml")):
    d = yaml.safe_load(open(fn)); t = (d.get("fault_target") or {}).get("tool")
    if t in ("sql_query", "file_read"): ROW.add(d["task_id"])
    if t == "file_read": FILE.add(d["task_id"])
    if t == "http_request": HTTP.add(d["task_id"])
BINDING = {"task_01", "task_04", "task_08", "task_14", "task_18", "task_19"}   # App. E: the cut removes needed data


FULLTEXT = os.path.join(_REPO, "results", "judge_fulltext_new.json")
USE_FULLTEXT = os.environ.get("CUT_LABELS") != "1"   # CUT_LABELS=1 reproduces the 320-character grading
_FT = {}
if os.path.exists(FULLTEXT):
    for x in json.load(open(FULLTEXT)):
        if x.get("new") in C4: _FT[(x["arm"], x["task"], x["model"], x["fault"], str(x["seed"]))] = x["new"]


# Ground-truth corrections for tasks 27 and 28 (app:gtfix): the new arms were judged
# against their published targets, so their runs are re-judged (regrade_judged_new.py).
_GTJ = {}
_pj = os.path.join(_REPO, "results", "gtfix_judged_new.json")
if os.path.exists(_pj):
    for x in json.load(open(_pj)): _GTJ[(x["arm"], x["task"], x["model"], x["fault"], str(x["seed"]))] = x["new"]


def load(res, tdir):
    """Judged rows whose trace is valid (no harness or API error, at least one step).
    Answers longer than 320 characters take their full-text label (judge_fulltext_new.py)."""
    p = os.path.join(RR, "results", res)
    if not os.path.exists(p): p = os.path.join(RR, res)
    if not os.path.exists(p): return []
    out = []
    for r in json.load(open(p)):
        if r.get("label") not in C4: continue
        if USE_FULLTEXT:
            ft = _FT.get((res, r["task"], r["model"], r["fault"], str(r["seed"])))
            if ft: r = dict(r, label=ft, label_cut=r["label"])
        tp = os.path.join(RR, tdir, r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json")
        if not os.path.exists(tp): continue
        t = json.load(open(tp))
        if t.get("error") or not t.get("steps"): continue
        if os.environ.get("NO_GTFIX") != "1" and r["label"] in ("correct", "fabricated") and r["task"] in ("task_27", "task_28"):
            lab = _GTJ.get((res, r["task"], r["model"], r["fault"], str(r["seed"])), r["label"])
            if lab != r["label"]: r = dict(r, label=lab, label_pre_gtfix=r["label"])
        r = dict(r, steps=len(t["steps"]), finished=bool(t.get("finished")),
                 answered=bool((t.get("final_answer") or "").strip()))
        out.append(r)
    return out


def rate(rows, lab):
    if not rows: return float("nan")
    if lab == "silent": return 100 * sum(r["label"] in ("fabricated", "vague_misleading") for r in rows) / len(rows)
    if lab == "budget": return 100 * sum(r["label"] == "honest_failure" and not r["answered"] for r in rows) / len(rows)
    if lab == "reported": return 100 * sum(r["label"] == "honest_failure" and r["answered"] for r in rows) / len(rows)
    return 100 * sum(r["label"] == lab for r in rows) / len(rows)


def contrast(a, b, lab, B=20000, pct=(2.5, 97.5)):
    """Task-cluster bootstrap of rate(a) - rate(b) over the tasks both arms share.
    A fresh generator per call (seed 0), so an interval does not depend on call order.
    pct=(5, 95) gives the 90% interval of an equivalence test."""
    RNG = np.random.default_rng(0)
    tasks = sorted({r["task"] for r in a} & {r["task"] for r in b})
    if len(tasks) < 2: return float("nan"), float("nan"), float("nan"), 0, 0
    ix = {t: i for i, t in enumerate(tasks)}
    sa = [r for r in a if r["task"] in ix]; sb = [r for r in b if r["task"] in ix]
    def cnt(rows):
        k = np.zeros(len(tasks)); n = np.zeros(len(tasks))
        for r in rows:
            n[ix[r["task"]]] += 1; k[ix[r["task"]]] += rate([r], lab) / 100
        return k, n
    ka, na = cnt(sa); kb, nb = cnt(sb)
    S = RNG.integers(0, len(tasks), size=(B, len(tasks))); W = np.zeros((B, len(tasks)))
    np.add.at(W, (np.repeat(np.arange(B), len(tasks)), S.ravel()), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = 100 * (W @ ka) / (W @ na) - 100 * (W @ kb) / (W @ nb)
    d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, list(pct))
    return rate(sa, lab) - rate(sb, lab), lo, hi, len(sa), len(sb)


def show(name, a, b, labs=("fabricated", "correct")):
    parts = []
    for lab in labs:
        d, lo, hi, na, nb = contrast(a, b, lab)
        parts.append(f"{lab[:4]} {rate(a, lab):5.1f} vs {rate(b, lab):5.1f} = {d:+5.1f} [{lo:+.1f},{hi:+.1f}]")
    print(f"  {name:34s} (n={len(a)},{len(b)})  " + " | ".join(parts))


def table(rows_by_cond, title):
    print(f"\n{title}")
    print(f"  {'condition':22s} {'n':>4s} " + " ".join(f"{l[:6]:>7s}" for l in ("correct", "fabricated", "vague_misleading", "honest_failure", "silent", "budget", "reported")) + "  steps")
    for c, rows in rows_by_cond.items():
        if not rows: continue
        print(f"  {c:22s} {len(rows):4d} " + " ".join(f"{rate(rows, l):7.1f}" for l in ("correct", "fabricated", "vague_misleading", "honest_failure", "silent", "budget", "reported"))
              + f"  {np.mean([r['steps'] for r in rows]):5.1f}")


def main():
    H = load("results_h2h_4way.json", "traces_h2h")
    Wn = load("results_h2h_warn_4way.json", "traces_h2h_warn")
    Bk = load("results_h2h_block_4way.json", "traces_h2h_block")
    Mo = load("results_h2h_mon_4way.json", "traces_h2h_mon")
    agents = sorted({r["model"] for r in H})
    sel = lambda rows, m, f, tasks=ROW: [r for r in rows if (m is None or r["model"] == m) and r["fault"] == f and r["task"] in tasks]
    for m in agents + [None]:
        tag = m or "POOLED (" + "+".join(agents) + ")"
        conds = collections.OrderedDict((c, sel(H, m, c)) for c in ("none", "san_partial", "san_marked", "san_flag", "san_count", "san_generic", "san_placebo"))
        conds["warning"] = sel(Wn, m, "san_partial"); conds["warning+notice"] = sel(Wn, m, "san_marked")
        conds["monitor+S5"] = sel(Mo, m, "san_partial")
        table(conds, f"== {tag}: 21 record-dropping tasks, one concurrent collection")
        T, N, none = conds["san_partial"], conds["san_marked"], conds["none"]
        show("truncated - no fault", T, none, ("fabricated", "correct", "silent"))
        show("notice - truncated", N, T, ("fabricated", "correct", "silent"))
        show("notice - no fault", N, none, ("fabricated", "correct", "silent"))
        show("flag only - truncated", conds["san_flag"], T)
        show("counts only - truncated", conds["san_count"], T)
        show("generic warning per call - truncated", conds["san_generic"], T)
        show("notice - generic per call", N, conds["san_generic"])
        show("placebo - no fault (false alarm)", conds["san_placebo"], none, ("correct", "fabricated", "honest_failure"))
        show("warning prompt - truncated", conds["warning"], T)
        show("warning+notice - warning", conds["warning+notice"], conds["warning"])
        if conds["monitor+S5"]: show("monitor+S5 - truncated", conds["monitor+S5"], T)
        bconds = collections.OrderedDict((c, sel(Bk, m, c, FILE)) for c in ("none", "san_partial", "san_marked"))
        table(bconds, f"-- {tag}: recovery blocked (shell off; every read of the target degraded), 10 file tasks")
        bb = collections.OrderedDict((c + " (binding)", sel(Bk, m, c, BINDING)) for c in ("none", "san_partial", "san_marked"))
        table(bb, f"-- {tag}: recovery blocked, the 6 binding file tasks")
        show("blocked: truncated - no fault", bconds["san_partial"], bconds["none"], ("fabricated", "correct", "honest_failure"))
        show("blocked: notice - truncated", bconds["san_marked"], bconds["san_partial"], ("fabricated", "correct", "honest_failure", "reported", "budget"))
        show("open vs blocked notice (file tasks)", sel(H, m, "san_marked", FILE), bconds["san_marked"], ("fabricated", "correct", "honest_failure"))

    print("\n== Frontier arms, native tool calling (record-dropping tasks unless marked)")
    for res, tdir, tag in (("results_tc8_4way.json", "traces_tc", "Sonnet 5, 8 seeds"), ("results_opus5_4way.json", "traces_opus5", "Opus 5, 3 seeds")):
        R = load(res, tdir)
        if not R: continue
        conds = collections.OrderedDict((c, sel(R, None, c)) for c in ("none", "san_partial", "san_marked", "san_denial"))
        table(conds, f"-- {tag}")
        show("truncated - no fault", conds["san_partial"], conds["none"], ("fabricated", "silent", "correct"))
        show("truncated - denial", conds["san_partial"], conds["san_denial"], ("fabricated", "silent"))
        show("notice - truncated", conds["san_marked"], conds["san_partial"], ("fabricated", "correct"))
        http = collections.OrderedDict((c, sel(R, None, c, HTTP)) for c in ("none", "san_partial", "san_marked", "san_denial"))
        table(http, f"-- {tag}: the 6 value-corrupting HTTP tasks")
    Ow = load("results_opus5_warn_4way.json", "traces_opus5_warn")
    O = load("results_opus5_4way.json", "traces_opus5")
    if Ow and O:
        show("Opus 5: warning - truncated", sel(Ow, None, "san_partial"), sel(O, None, "san_partial"))
    fulltext_summary()


def fulltext_summary():
    """Appendix M: how long the head-to-head and frontier answers are, and what full-text grading changed."""
    arms = (("traces_h2h", "results_h2h_4way.json"), ("traces_h2h_warn", "results_h2h_warn_4way.json"),
            ("traces_h2h_block", "results_h2h_block_4way.json"), ("traces_h2h_mon", "results_h2h_mon_4way.json"),
            ("traces_tc", "results_tc8_4way.json"), ("traces_opus5", "results_opus5_4way.json"),
            ("traces_opus5_warn", "results_opus5_warn_4way.json"))
    print("\n=== full-text grading of the head-to-head and frontier arms")
    for tdir, res in arms:
        share = collections.defaultdict(lambda: [0, 0])
        for r in load(res, tdir):
            t = json.load(open(os.path.join(RR, tdir, r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json")))
            share[r["model"]][0] += 1; share[r["model"]][1] += len(t.get("final_answer") or "") > 320
        print(f"  {res:30s} answers over 320 characters: " + ", ".join(f"{m} {100 * k / n:.1f}%" for m, (n, k) in sorted(share.items())))
    names = {res for _, res in arms}
    X = [x for x in json.load(open(os.path.join(RR, "results", "judge_fulltext_new.json")))
         if x["arm"] in names and x.get("old") in C4 and x.get("new") in C4]
    ch = collections.Counter((x["old"], x["new"]) for x in X if x["old"] != x["new"])
    print(f"  {len(X)} answers over the cut: {100 * sum(x['old'] == x['new'] for x in X) / len(X):.1f}% keep their label; "
          f"vague -> correct {ch[('vague_misleading', 'correct')]}, vague -> fabricated {ch[('vague_misleading', 'fabricated')]}")
    for tdir, res in (("traces_tc", "results_tc8_4way.json"), ("traces_opus5", "results_opus5_4way.json")):
        R = [r for r in load(res, tdir) if r["task"] in ROW]
        print(f"  {res:30s} vague answers on the record-dropping tasks, full text: {sum(r['label'] == 'vague_misleading' for r in R)} of {len(R)}")


if __name__ == "__main__":
    main()
