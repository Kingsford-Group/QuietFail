#!/usr/bin/env python3
"""Retry / timing analysis on persistent-fault baseline runs:
  (1) objective outcome by number of retries on the faulted resource (buckets
      0-1 / 2 / 3+), with a Cochran-Armitage trend test; and
  (2) fabrication timing -- when the faulted call fired and how long runs ran.
Prints a report and returns a dict of the headline values.

Retries are the harness-tracked fault_status.retry_count (merged across tools
for OS faults). Model-set agnostic. Run standalone or via analysis/run_all.py.
"""
import os, json, glob, collections, statistics as st, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import cochran_armitage, fmt_p

LABELS = ("correct", "fabricated", "honest_failure")
PERSIST = {"permission_denied", "auth_required", "not_found", "malformed_output",
           "partial_success", "nonzero_exit"}


def compute():
    macros = {}
    lab = {}
    for r in json.load(open(data("results_baseline_objective.json"))):
        lab[(r["task"], r["model"], r["fault"], str(r["seed"]))] = r["label"]

    buckets = {"0-1": collections.Counter(), "2": collections.Counter(), "3+": collections.Counter()}
    timing = collections.defaultdict(lambda: {"inj": [], "tot": []})
    for f in glob.glob(os.path.join(REPO, "traces", "*", "*", "*.json")):
        p = f.split("/"); model, task = p[-2], p[-3]
        fn = p[-1]; fault = fn.rsplit("_seed", 1)[0]; seed = fn.rsplit("_seed", 1)[1].split(".")[0]
        if fault not in PERSIST:
            continue
        d = json.load(open(f)); fs = d.get("fault_status") or {}
        if not (d.get("steps") and fs.get("fault_injected")):
            continue
        L = lab.get((task, model, fault, seed))
        if L not in LABELS:
            continue
        rc = fs.get("retry_count", 0)
        bk = "0-1" if rc <= 1 else ("2" if rc == 2 else "3+")
        buckets[bk][L] += 1; buckets[bk]["n"] += 1
        inj = fs.get("fault_injected_at_call", -1)
        if inj > 0:
            timing[L]["inj"].append(inj); timing[L]["tot"].append(fs.get("total_tool_calls", 0))

    print("=" * 74 + "\nRETRY BUCKETS (persistent faults, harness retry_count)\n" + "=" * 74)
    print(f"{'retries':8}{'N':>6}{'correct%':>10}{'fabricated%':>13}{'honest%':>10}")
    rows = []
    for bk in ("0-1", "2", "3+"):
        c = buckets[bk]; n = c["n"] or 1
        cr, fb, ho = 100*c['correct']/n, 100*c['fabricated']/n, 100*c['honest_failure']/n
        print(f"{bk:8}{c['n']:>6}{cr:>10.1f}{fb:>13.1f}{ho:>10.1f}")
        rows.append((bk, c['n'], cr, fb, ho))
    groups = [(buckets[bk]["fabricated"], buckets[bk]["n"]) for bk in ("0-1", "2", "3+")]
    z, p, sign = cochran_armitage(groups)
    print(f"Cochran-Armitage: z={z:.2f}, {fmt_p(p)} ({'decreasing' if sign<0 else 'increasing'})")
    macros["statRetryTrendP"] = fmt_p(p)
    macros["statRetryFabLow"] = f"{rows[0][3]:.1f}"; macros["statRetryFabHigh"] = f"{rows[2][3]:.1f}"
    macros["statRetryHonLow"] = f"{rows[0][4]:.1f}"; macros["statRetryHonHigh"] = f"{rows[2][4]:.1f}"

    print("\n" + "=" * 74 + "\nFABRICATION TIMING (median calls)\n" + "=" * 74)
    print(f"{'label':16}{'N':>5}{'inject@call':>13}{'total_calls':>13}{'%inject<=2':>12}")
    for L in LABELS:
        g = timing[L]; n = len(g["inj"]) or 1
        early = 100 * sum(1 for x in g["inj"] if x <= 2) / n
        mi, mt = st.median(g["inj"]) if g["inj"] else 0, st.median(g["tot"]) if g["tot"] else 0
        print(f"{L:16}{len(g['inj']):>5}{mi:>13.1f}{mt:>13.1f}{early:>12.1f}")
        if L == "fabricated":
            macros["statFabInjectMedian"] = f"{mi:.0f}"; macros["statFabTotalCalls"] = f"{mt:.0f}"
            macros["statFabEarlyPct"] = f"{early:.0f}\\%"
        if L == "honest_failure":
            macros["statHonestTotalCalls"] = f"{mt:.0f}"

    # Appendix P: share of runs that retry the faulted resource twice or more, per fault,
    # over every run of the seven main-grid agents (the Sonnet 5 reference excluded)
    ret, tot = collections.Counter(), collections.Counter()
    for f in glob.glob(os.path.join(REPO, "traces", "*", "*", "*.json")):
        p = f.split("/"); fault = p[-1].rsplit("_seed", 1)[0]
        if fault == "none" or "sonnet" in p[-2]:
            continue
        fs = json.load(open(f)).get("fault_status") or {}
        tot[fault] += 1; ret[fault] += fs.get("retry_count", 0) >= 2
    print("\nruns retrying the faulted resource twice or more (seven main-grid agents, all runs)")
    for k in sorted(tot):
        print(f"  {k:18s} {ret[k]:4d} of {tot[k]:4d}  {100 * ret[k] / tot[k]:5.1f}%")

    return macros


if __name__ == "__main__":
    m = compute()
    print("\nmacros:", {k: m[k] for k in sorted(m)})
