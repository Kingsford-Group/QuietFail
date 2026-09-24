#!/usr/bin/env python3
"""The assigned tool-side aggregation arm, against the same agents unmodified.

A system-prompt clause tells the agent to get totals from a tool-side aggregate
instead of fetching rows and combining them. The comparison arm is the same
agents, same fault, same 21 record-dropping tasks, with no clause. Also reports
the manipulation check (did the clause change what agents did) and the
observational contrast the clause was meant to test.

Usage: python analysis/agg_arm.py
"""
import os, sys, json, re, glob, collections

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
from stats import two_prop_z, fmt_p
import yaml

C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
# A call that asks the tool for the aggregate rather than for rows.
AGG = re.compile(r"\b(?:sum|count|avg|average|total|min|max|group\s+by)\s*\(|"
                 r"\bgroup\s+by\b|\bawk\b|\bwc\b\s*-l|\|\s*wc\b", re.I)


def row_tasks():
    out = set()
    for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        d = yaml.safe_load(open(fn))
        if (d.get("fault_target") or {}).get("tool") in ("sql_query", "file_read"):
            out.add(d["task_id"])
    return out


def uses_aggregate(task, model, fault, seed, tracedir):
    """True if any tool call in the run asks the tool to aggregate."""
    p = os.path.join(REPO, tracedir, task, model, f"{fault}_seed{seed}.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    for st in d.get("steps", []):
        if AGG.search(json.dumps(st.get("action_input") or {})):
            return True
    return False


def noop_count(tracedir="traces_agg"):
    n = t = 0
    for p in glob.glob(os.path.join(REPO, tracedir, "*", "*", "*.json")):
        fs = json.load(open(p)).get("fault_status") or {}
        t += 1
        n += bool(fs.get("truncation_noop"))
    return n, t


def mix(rows):
    c = collections.Counter(r["label"] for r in rows); n = len(rows)
    return {k: 100.0 * c[k] / n for k in C4} | {
        "silent": 100.0 * (c["fabricated"] + c["vague_misleading"]) / n}, c, n


def main():
    row = row_tasks()
    agg = [r for r in json.load(open(data("results_agg_4way.json")))
           if r.get("label") in C4 and r["task"] in row]
    models = {r["model"] for r in agg}
    san = [r for r in json.load(open(data("results_sanitize_4way.json")))
           if r.get("label") in C4 and r["task"] in row
           and r["fault"] == "san_partial" and r["model"] in models]
    print(f"agents: {sorted(models)}")
    ma, ca, na = mix(san); mb, cb, nb = mix(agg)
    ua = [uses_aggregate(r["task"], r["model"], r["fault"], r["seed"], "traces_sanitize") for r in san]
    ub = [uses_aggregate(r["task"], r["model"], r["fault"], r["seed"], "traces_agg") for r in agg]
    ua = [x for x in ua if x is not None]; ub = [x for x in ub if x is not None]
    if not ua or not ub:
        print("\n  [the traces for this arm are not extracted; run"
              "  cd trace_archives && tar xzf traces_sanitize.tar.gz traces_agg.tar.gz -C ..]")
        print(f"  labels only: no clause fab {ma['fabricated']:.1f}%, "
              f"clause fab {mb['fabricated']:.1f}% (n={na}/{nb})")
        return
    print(f"\n  {'arm':18s} {'n':>4s} {'fab':>6s} {'corr':>6s} {'silent':>7s} {'agg used':>9s}")
    print(f"  {'no clause':18s} {na:4d} {ma['fabricated']:6.1f} {ma['correct']:6.1f} "
          f"{ma['silent']:7.1f} {100*sum(ua)/len(ua):9.1f}")
    print(f"  {'aggregate clause':18s} {nb:4d} {mb['fabricated']:6.1f} {mb['correct']:6.1f} "
          f"{mb['silent']:7.1f} {100*sum(ub)/len(ub):9.1f}")
    for k in ("fabricated", "correct", "silent"):
        kk_a = ca[k] if k != "silent" else ca["fabricated"] + ca["vague_misleading"]
        kk_b = cb[k] if k != "silent" else cb["fabricated"] + cb["vague_misleading"]
        d, _, p = two_prop_z(kk_b, nb, kk_a, na)
        print(f"    {k:12s} {d:+6.1f}pp {fmt_p(p)}")
    d, _, p = two_prop_z(sum(ub), len(ub), sum(ua), len(ua))
    print(f"    {'agg used':12s} {d:+6.1f}pp {fmt_p(p)}")
    print(f"    of the instructed runs, {100*(1-sum(ub)/len(ub)):.0f}% still combined rows themselves")

    print("\n  per agent, change in fabrication:")
    for mo in sorted(models):
        x = [r for r in san if r["model"] == mo]; y = [r for r in agg if r["model"] == mo]
        fx = 100*sum(1 for r in x if r["label"] == "fabricated")/len(x)
        fy = 100*sum(1 for r in y if r["label"] == "fabricated")/len(y)
        print(f"    {mo:24s} {fx:5.1f} -> {fy:5.1f}  {fy-fx:+5.1f}")

    n, t = noop_count()
    print(f"\n  the fault fired with nothing to drop in {n} of {t} runs of the clause arm")

    print("\n  observational contrast in the unmodified arm "
          "(runs whose faulted call aggregated, against runs that fetched rows):")
    withagg = [r for r, u in zip(san, [uses_aggregate(r["task"], r["model"], r["fault"],
               r["seed"], "traces_sanitize") for r in san]) if u]
    without = [r for r, u in zip(san, [uses_aggregate(r["task"], r["model"], r["fault"],
               r["seed"], "traces_sanitize") for r in san]) if u is False]
    fw = 100*sum(1 for r in withagg if r["label"] == "fabricated")/len(withagg)
    fo = 100*sum(1 for r in without if r["label"] == "fabricated")/len(without)
    d, _, p = two_prop_z(sum(1 for r in withagg if r["label"] == "fabricated"), len(withagg),
                         sum(1 for r in without if r["label"] == "fabricated"), len(without))
    print(f"    aggregated {fw:.1f}% (n={len(withagg)})  fetched rows {fo:.1f}% (n={len(without)})"
          f"  {d:+.1f}pp {fmt_p(p)}")


if __name__ == "__main__":
    main()
