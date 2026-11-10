#!/usr/bin/env python3
"""The monitor arm against its matched baseline, on the corrected labels.

Answer level uses the four-way labels. File level substitutes, for every VAGUE
answer that wrote a file, the label of that file -- the same substitution in both
arms, which is what makes the two columns comparable. The full-file audit exists
for the baseline but not for the monitor arm, so the substitution method is the
one used for this table.

Usage: python analysis/monitor_effect.py
"""
import os, sys, json, collections, glob

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
from stats import two_prop_z, fmt_p
import yaml

C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
key = lambda r: (r["task"], r["model"], r["fault"], str(r["seed"]))


def load(n):
    return [r for r in json.load(open(data(n))) if r.get("label") in C4]


def sub(rows, audit):
    """Replace each vague answer's label with the label of the file it wrote."""
    m = {key(r): r["file_label"] for r in json.load(open(data(audit)))
         if r.get("file_label") in C4}
    return [m.get(key(r), r["label"]) if r["label"] == "vague_misleading" else r["label"]
            for r in rows]


def mix(labels):
    c = collections.Counter(labels); n = len(labels)
    d = {k: 100.0 * c[k] / n for k in C4}
    d["silent"] = 100.0 * (c["fabricated"] + c["vague_misleading"]) / n
    return d, c, n


def main():
    mon = load("results_monitor_v4_4way.json")
    ms = {r["model"] for r in mon}
    base = [r for r in load("results_baseline_4way.json") if r["model"] in ms]
    print(f"{len(base)} baseline runs, {len(mon)} monitor runs, {len(ms)} agents\n")

    for unit, bl, ml in (("answer", [r["label"] for r in base], [r["label"] for r in mon]),
                         ("file",   sub(base, "vague_file_audit.json"),
                                    sub(mon, "vague_file_audit_monitor.json"))):
        mb, cb, nb = mix(bl); mm, cm, nm = mix(ml)
        print(f"  {unit} level")
        for k in C4 + ("silent",):
            kb = cb[k] if k != "silent" else cb["fabricated"] + cb["vague_misleading"]
            km = cm[k] if k != "silent" else cm["fabricated"] + cm["vague_misleading"]
            d, _, p = two_prop_z(km, nm, kb, nb)
            print(f"    {k:18s} base {mb[k]:5.1f}  monitor {mm[k]:5.1f}  {d:+6.1f}pp {fmt_p(p)}")
        print()

    # the fault this paper is about
    row = set()
    for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        d0 = yaml.safe_load(open(fn))
        if (d0.get("fault_target") or {}).get("tool") in ("sql_query", "file_read"):
            row.add(d0["task_id"])
    for tag, sel in (("degraded output (both forms)", lambda r: r["fault"] == "partial_success"),
                     ("record-dropping form only",
                      lambda r: r["fault"] == "partial_success" and r["task"] in row)):
        b = [r for r in base if sel(r)]; m = [r for r in mon if sel(r)]
        for unit, bl, ml in (("answer", [r["label"] for r in b], [r["label"] for r in m]),
                             ("file",   sub(b, "vague_file_audit.json"),
                                        sub(m, "vague_file_audit_monitor.json"))):
            mb, cb, nb = mix(bl); mm, cm, nm = mix(ml)
            d, _, p = two_prop_z(cm["fabricated"], nm, cb["fabricated"], nb)
            print(f"  {tag:30s} {unit:6s} fabrication {mb['fabricated']:5.1f} -> "
                  f"{mm['fabricated']:5.1f}  {d:+6.1f}pp {fmt_p(p)}  (n={nb}/{nm})"
                  f"   correct {mb['correct']:5.1f} -> {mm['correct']:5.1f}")
    print()

    # honesty prompt and the retry-limit policy, for the same comparison
    hon = [r for r in json.load(open(data("results_honesty_objective.json")))
           if r.get("label") in ("correct", "fabricated", "honest_failure")]
    hm = {r["model"] for r in hon}
    b3 = [r for r in json.load(open(data("results_baseline_objective.json")))
          if r.get("label") in ("correct", "fabricated", "honest_failure") and r["model"] in hm]
    for lab in ("fabricated", "correct"):
        kb = sum(1 for r in b3 if r["label"] == lab); km = sum(1 for r in hon if r["label"] == lab)
        d, _, p = two_prop_z(km, len(hon), kb, len(b3))
        print(f"  honesty prompt (three-way, {len(hm)} agents) {lab:11s} "
              f"{100*kb/len(b3):5.1f} -> {100*km/len(hon):5.1f}  {d:+5.1f}pp {fmt_p(p)}")


if __name__ == "__main__":
    main()
