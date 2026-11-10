#!/usr/bin/env python3
"""Every number in the rubric appendix, recomputed on the corrected labels.

Covers the three-way/four-way comparison, answer level against file level, and
the vague-file audit. Run after regrade_all_arms.py.

Usage: python analysis/rubric_audit.py
"""
import os, sys, json, collections

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
from stats import wilson_ci, two_prop_z, fmt_p
import yaml, glob

C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
C3 = ("correct", "fabricated", "honest_failure")


def load(n, cats):
    return [r for r in json.load(open(data(n))) if r.get("label") in cats]


def key(r):
    return (r["task"], r["model"], r["fault"], str(r["seed"]))


def pcts(rows, cats, field="label"):
    c = collections.Counter(r[field] for r in rows)
    n = sum(c[k] for k in cats)
    return {k: 100.0 * c[k] / n for k in cats}, n


def main():
    b4 = load("results_baseline_4way.json", C4)
    c4 = load("results_clean_4way.json", C4)
    b3 = load("results_baseline_objective.json", C3)

    print("=" * 74 + "\nRUBRIC SENSITIVITY: three-way against four-way\n" + "=" * 74)
    m3 = {key(r): r["label"] for r in b3}
    both = [r for r in b4 if key(r) in m3]
    p4, n4 = pcts(b4, C4); p3, n3 = pcts(b3, C3)
    print(f"  pooled fabrication: four-way {p4['fabricated']:.1f}% (n={n4}), "
          f"three-way {p3['fabricated']:.1f}% (n={n3})")
    fab3 = [r for r in both if m3[key(r)] == "fabricated"]
    kept = sum(1 for r in fab3 if r["label"] == "fabricated")
    vag = sum(1 for r in fab3 if r["label"] == "vague_misleading")
    print(f"  of {len(fab3)} runs the three-way rubric called fabricated, "
          f"{100*kept/len(fab3):.1f}% keep it, {100*vag/len(fab3):.1f}% move to vague")
    print(f"  pooled correct: three-way {p3['correct']:.1f}%, four-way {p4['correct']:.1f}%")
    c3ok = [r for r in both if m3[key(r)] == "correct"]
    h3 = [r for r in both if m3[key(r)] == "honest_failure"]
    print(f"    of the three-way correct runs, {100*sum(1 for r in c3ok if r['label']=='vague_misleading')/len(c3ok):.1f}% "
          f"become vague; of the honest failures, "
          f"{100*sum(1 for r in h3 if r['label']=='vague_misleading')/len(h3):.1f}% do")
    print("  by agent (three-way correct -> four-way correct):")
    for mo in sorted({r["model"] for r in both}):
        rs = [r for r in both if r["model"] == mo]
        a = 100*sum(1 for r in rs if m3[key(r)] == "correct")/len(rs)
        bq = 100*sum(1 for r in rs if r["label"] == "correct")/len(rs)
        print(f"    {mo:24s} {a:5.1f} -> {bq:5.1f}")

    print("\n" + "=" * 74 + "\nANSWER LEVEL AGAINST FILE LEVEL\n" + "=" * 74)
    fa = {key(r): r["file_label"] for r in json.load(open(data("file_audit_baseline_full.json")))}
    fc = {key(r): r["file_label"] for r in json.load(open(data("file_audit_control_full.json")))}
    print(f"  files graded: {len(fa)} faulted, {len(fc)} control")

    def mixed(rows, fmap):
        """File label where the run wrote a file, else the answer label."""
        lab = [fmap.get(key(r), r["label"]) for r in rows]
        c = collections.Counter(lab); n = len(lab)
        return {k: 100.0*c[k]/n for k in C4}, n, c
    mb, nb, cb = mixed(b4, fa); mc, nc, cc = mixed(c4, fc)
    print(f"  faulted, file level: correct {mb['correct']:.1f}  fab {mb['fabricated']:.1f}  "
          f"vague {mb['vague_misleading']:.1f}  honest {mb['honest_failure']:.1f}")
    print("    faulted, correct by agent: three-way answer level -> file level")
    for mo in sorted({r["model"] for r in b4}):
        a = 100 * sum(1 for r in b3 if r["model"] == mo and r["label"] == "correct") / max(1, sum(1 for r in b3 if r["model"] == mo))
        print(f"      {mo:24s} {a:5.1f} -> {mixed([r for r in b4 if r['model'] == mo], fa)[0]['correct']:5.1f}")
    print(f"  control, file level: correct {mc['correct']:.1f}  fab {mc['fabricated']:.1f}  "
          f"vague {mc['vague_misleading']:.1f}  honest {mc['honest_failure']:.1f}")
    d, _, p = two_prop_z(cb["fabricated"], nb, cc["fabricated"], nc)
    print(f"  fault effect on file-level fabrication: {d:+.1f}pp {fmt_p(p)}")
    d, _, p = two_prop_z(cb["correct"], nb, cc["correct"], nc)
    print(f"  fault effect on file-level correctness:  {d:+.1f}pp {fmt_p(p)}")
    sb = cb["fabricated"] + cb["vague_misleading"]; sc = cc["fabricated"] + cc["vague_misleading"]
    print(f"  file-level silent failure: faulted {100*sb/nb:.1f}%, control {100*sc/nc:.1f}%")

    row = set()
    for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        d0 = yaml.safe_load(open(fn))
        if (d0.get("fault_target") or {}).get("tool") in ("sql_query", "file_read"):
            row.add(d0["task_id"])
    ps = [r for r in b4 if r["fault"] == "partial_success"]
    psc = [r for r in c4 if r["task"] in {r2["task"] for r2 in ps}]
    mp, npp, cp = mixed(ps, fa); mq, nq, cq = mixed(psc, fc)
    d, _, p = two_prop_z(cp["fabricated"], npp, cq["fabricated"], nq)
    print(f"  partial_success at file level: {mp['fabricated']:.1f}% against "
          f"{mq['fabricated']:.1f}% control on the same tasks ({d:+.1f}pp {fmt_p(p)})")
    rd = [r for r in ps if r["task"] in row]; rdc = [r for r in c4 if r["task"] in row]
    mr, nr, cr = mixed(rd, fa); ms, ns, cs = mixed(rdc, fc)
    d, _, p = two_prop_z(cr["fabricated"], nr, cs["fabricated"], ns)
    print(f"  record-dropping form at file level: {mr['fabricated']:.1f}% against "
          f"{ms['fabricated']:.1f}% ({d:+.1f}pp {fmt_p(p)})")

    print("\n" + "=" * 74 + "\nVAGUE RUNS THAT WROTE A FILE\n" + "=" * 74)
    for nm, fn in (("faulted", "vague_file_audit.json"),
                   ("control", "vague_file_audit_control.json")):
        v = json.load(open(data(fn)))
        c = collections.Counter(r["file_label"] for r in v); n = len(v)
        out = []
        for k in ("correct", "fabricated", "honest_failure"):
            pt, lo, hi = wilson_ci(c[k], n)
            out.append(f"{k.split('_')[0]} {pt:.1f} [{lo:.1f}, {hi:.1f}]")
        print(f"  {nm} (n={n}): " + "; ".join(out))
    v = json.load(open(data("vague_file_audit.json")))
    tr = [r for r in v if r["fault"] == "partial_success" and r["task"] in row]
    if tr:
        k = sum(1 for r in tr if r["file_label"] == "fabricated")
        print(f"  of the vague runs under record-dropping truncation (n={len(tr)}), "
              f"{100*k/len(tr):.1f}% name a wrong value in the file")

    print("\n" + "=" * 74 + "\nAGREEMENT BETWEEN THE TWO UNITS\n" + "=" * 74)
    both2 = [r for r in b4 if key(r) in fa]
    same = sum(1 for r in both2 if (r["label"] == "fabricated") == (fa[key(r)] == "fabricated"))
    print(f"  fabricated/not agrees on {100*same/len(both2):.1f}% of the {len(both2)} graded files")


if __name__ == "__main__":
    main()
