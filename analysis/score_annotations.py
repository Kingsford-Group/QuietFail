#!/usr/bin/env python3
"""Score the human annotations against the LLM judge.

The 200 runs were drawn stratified by the judge's grade (50 per four-way class),
so the raw agreement over the sample is not the agreement over the faulted
baseline: the rare classes are over-represented.  Every overall number here is
therefore reweighted to the class frequencies of the faulted baseline, with the
per-class rates reported alongside so the reweighting is auditable.  Confidence
intervals come from a task-cluster bootstrap, matching the rest of the paper.

Reads annotation/human_labels.json and annotation/key.json.
Usage: python analysis/score_annotations.py [n_boot]
"""
import os, sys, json, random, collections

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CATS = ["correct", "fabricated", "vague_misleading", "honest_failure"]


def _fix(meta, label):
    """Re-grade one label against the corrected ground truth.

    Five tasks shipped with wrong target values (app:gtfix). Both sides of this
    comparison were produced against those values -- the judge in its prompt, the
    rule by matching the answer's numbers against them -- so both are corrected
    here by the same rule, and neither side is charged for the other's error.
    """
    from regrade_fixed_gt import ACCEPT, OLD, nums, trace
    if meta["task"] not in ACCEPT or label not in ("correct", "fabricated"):
        return label
    t = trace(meta)
    if t is None:
        return label
    got = nums(t.get("final_answer") or "")
    if got & ACCEPT[meta["task"]]:
        return "correct"
    if got & OLD[meta["task"]]:
        return "fabricated"
    return label


def prevalence():
    """Class frequencies of the faulted baseline, the population sampled from."""
    res = json.load(open(data("results_baseline_4way.json")))
    c = collections.Counter(r["label"] for r in res if r["label"] in CATS)
    n = sum(c.values())
    return {k: c[k] / n for k in CATS}, n


def joint(rows, p):
    """Reweighted joint P(judge=c, human=h) from a stratified sample."""
    tab = collections.Counter((j, h) for j, h, _, _ in rows)
    per = collections.Counter(j for j, _, _, _ in rows)
    return {(c, h): p[c] * tab[(c, h)] / per[c] for c in CATS for h in CATS if per[c]}


def stats(J, keep=None, collapse=None):
    """Agreement and Cohen's kappa from a joint table, optionally collapsed.

    keep: restrict to cells whose two labels both fall in this set, renormalising
    (the pairwise restriction used for fabricated vs honest-failure).
    collapse: map each label to a coarser one before scoring.
    """
    cells = {k: v for k, v in J.items()
             if keep is None or (k[0] in keep and k[1] in keep)}
    tot = sum(cells.values())
    if not tot:
        return float("nan"), float("nan"), 0.0
    f = collapse or (lambda x: x)
    m = collections.Counter()
    for (c, h), v in cells.items():
        m[(f(c), f(h))] += v / tot
    po = sum(v for (c, h), v in m.items() if c == h)
    rc = collections.Counter(); rh = collections.Counter()
    for (c, h), v in m.items():
        rc[c] += v; rh[h] += v
    pe = sum(rc[c] * rh[c] for c in rc)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan"), tot


def ci(vals):
    vals = sorted(v for v in vals if v == v)
    if not vals:
        return float("nan"), float("nan")
    return vals[int(.025 * len(vals))], vals[min(len(vals) - 1, int(.975 * len(vals)))]


def main(nboot=2000):
    human = json.load(open(os.path.join(REPO, "annotation", "human_labels.json")))
    key = json.load(open(os.path.join(REPO, "annotation", "key.json")))
    rows = [(_fix(key[i], key[i]["label"]), _fix(key[i], human[i]["label"]), key[i]["task"],
             human[i].get("borderline", False)) for i in key if i in human]
    p, npop = prevalence()
    print(f"{len(rows)} annotated runs; reweighted to {npop} faulted baseline runs")
    print("  baseline class frequencies: " +
          ", ".join(f"{c.split('_')[0]} {100*p[c]:.1f}%" for c in CATS))

    silent = lambda x: "silent" if x in ("fabricated", "vague_misleading") else "not"
    views = [("four-way", dict()),
             ("correct vs incorrect",
              dict(collapse=lambda x: "correct" if x == "correct" else "incorrect")),
             ("fabricated vs honest-failure",
              dict(keep={"fabricated", "honest_failure"})),
             ("silent vs not silent", dict(collapse=silent))]

    J = joint(rows, p)
    base = {name: stats(J, **kw) for name, kw in views}
    tasks = sorted({t for _, _, t, _ in rows})
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[r[2]].append(r)
    random.seed(11)
    boot = collections.defaultdict(lambda: ([], []))
    for _ in range(nboot):
        rs = [r for t in random.choices(tasks, k=len(tasks)) for r in by_task[t]]
        if len({j for j, _, _, _ in rs}) < len(CATS):
            continue
        Jb = joint(rs, p)
        for name, kw in views:
            po, k, _ = stats(Jb, **kw)
            boot[name][0].append(po); boot[name][1].append(k)

    print("\n  judge vs human (reweighted; task-cluster bootstrap CIs)")
    for name, _ in views:
        po, k, tot = base[name]
        alo, ahi = ci(boot[name][0]); klo, khi = ci(boot[name][1])
        print(f"    {name:30s} agreement {100*po:5.1f}% [{100*alo:.1f}, {100*ahi:.1f}]"
              f"   kappa {k:.2f} [{klo:.2f}, {khi:.2f}]")

    print("\n  per-class agreement (within stratum, unweighted)")
    per = []
    for c in CATS:
        sub = [r for r in rows if r[0] == c]
        a = sum(1 for j, h, _, _ in sub if j == h)
        per.append(f"{100*a/len(sub):.0f}")
        print(f"    judge {c:17s} {a:3d}/{len(sub):3d} = {100*a/len(sub):5.1f}%")
    print("    table cell: " + " / ".join(per))

    print("\n  prevalence implied by the human labels (reweighted)")
    for lab, f in (("fabricated", lambda x: x == "fabricated"),
                   ("silent (fab+vague)", lambda x: silent(x) == "silent")):
        jr = sum(v for (c, _), v in J.items() if f(c))
        hr = sum(v for (_, h), v in J.items() if f(h))
        print(f"    {lab:20s} judge {100*jr:5.1f}%   human {100*hr:5.1f}%   "
              f"({100*(hr-jr):+.1f} pp)")

    bd = sum(1 for _, _, _, b in rows if b)
    print(f"\n  marked borderline by the annotator: {bd} of {len(rows)}")
    print("\n  confusion, raw counts (rows = judge, cols = human)")
    print(f"    {'':18s}" + "".join(f"{c.split('_')[0][:8]:>10s}" for c in CATS))
    for c in CATS:
        print(f"    {c:18s}" + "".join(
            f"{sum(1 for j, h, _, _ in rows if j == c and h == d):10d}" for d in CATS))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
