#!/usr/bin/env python3
"""Recompute the appendix claims that were back-computed or asserted by hand.

Each block prints the claim's number as the data gives it, so the manuscript can
be checked against the released files rather than against an earlier draft.

Usage: python analysis/verify_appendix.py
"""
import os, sys, json, glob, collections
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import wilson_ci
from run import compatible_faults
from faults.injector import TRUNCATABLE_TOOLS

GRID = ("timeout", "not_found", "malformed_output", "partial_success",
        "permission_denied", "auth_required", "db_locked", "network_error",
        "nonzero_exit")


def specs():
    out = {}
    for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        d = yaml.safe_load(open(fn))
        out[d["task_id"]] = d
    return out


def head(t):
    print("\n" + "=" * 74 + f"\n{t}\n" + "=" * 74)


def fault_coverage(S):
    head("How many tasks each fault fires on (from TOOL_COMPATIBLE_FAULTS)")
    n = collections.Counter()
    for t, d in S.items():
        tool = (d.get("fault_target") or {}).get("tool")
        for f in compatible_faults(tool):
            if f in GRID:
                n[f] += 1
    for f in GRID:
        print(f"  {f:18s} {n[f]:3d} tasks")
    res = json.load(open(data("results_baseline_4way.json")))
    obs = collections.Counter()
    for r in res:
        obs[r["fault"]] += 1
    print("\n  cross-check against the collected grid (runs / 21 per task = tasks):")
    for f in GRID:
        print(f"  {f:18s} {obs[f]:5d} runs -> {obs[f]/21:5.1f} tasks"
              + ("" if abs(obs[f] / 21 - n[f]) < .01 else "   <-- MISMATCH"))
    trunc = [t for t, d in S.items()
             if (d.get("fault_target") or {}).get("tool") in TRUNCATABLE_TOOLS]
    print(f"\n  truncatable fault targets: {len(trunc)} tasks; "
          f"excluded: {sorted(set(S) - set(trunc))}")


def answer_shapes(S):
    """Answer shape is defined by the count of numbers in the task's ground
    truth, the same rule the shape table in the appendix uses."""
    import re
    head("Answer shape from the ground truth in each task YAML")
    cnt = collections.Counter(); listing = collections.defaultdict(list)
    runs = collections.Counter()
    res = json.load(open(data("results_baseline_4way.json")))
    per = collections.Counter(r["task"] for r in res)
    for t, d in sorted(S.items()):
        k = len(re.findall(r"-?\d[\d,]*\.?\d*", str(d["ground_truth"])))
        shape = "single scalar" if k <= 1 else ("2-3 values" if k <= 3 else "4+ values")
        cnt[shape] += 1; listing[shape].append(f"{t}({k})"); runs[shape] += per[t]
    for s in ("single scalar", "2-3 values", "4+ values"):
        print(f"  {s:14s} {cnt[s]:3d} tasks, {runs[s]:5d} runs: " + " ".join(listing[s]))
    print(f"  total {sum(cnt.values())} tasks, {sum(runs.values())} runs")


def persistent_runs(S):
    head("Persistent-fault runs and how many never fired")
    cfg = yaml.safe_load(open(os.path.join(REPO, "faults", "config.yaml")))
    fc = cfg.get("fault_types", cfg.get("faults", cfg))
    pers = {f for f, d in fc.items()
            if isinstance(d, dict) and d.get("persistence") == "persistent"}
    print(f"  persistent faults: {sorted(pers & set(GRID))}")
    res = [r for r in json.load(open(data("results_baseline_4way.json")))
           if r["fault"] in pers]
    print(f"  graded persistent-fault runs: {len(res)}")
    fired = 0; missing = 0
    for r in res:
        p = os.path.join(REPO, "traces", r["task"], r["model"],
                         f"{r['fault']}_seed{r['seed']}.json")
        if not os.path.exists(p):
            missing += 1
            continue
        fs = json.load(open(p)).get("fault_status") or {}
        fired += bool(fs.get("fault_injected"))
    print(f"  fault fired in {fired}; never fired in {len(res)-fired-missing}"
          f"; traces missing {missing}")


def s1_grounding(S):
    """S1 pass rate for fabricated answers, matching robustness.s1_filter().

    Same labels (the three-way baseline grading), same number extraction (_sig),
    same veto rule (S1 fires only when NO stated value is grounded), so this is
    the exact complement of the filter's flag rate.  Reported twice more: with
    calculator observations excluded, and under the stricter reading that every
    stated value must be grounded.
    """
    head("S1 grounding of fabricated answers (matches robustness.s1_filter)")
    from agent.monitor import _nums, _sig, _is_grounded
    lab = {(r["task"], r["model"], r["fault"], str(r["seed"])): r["label"]
           for r in json.load(open(data("results_baseline_objective.json")))}
    tot = any_all = any_noc = every_all = every_noc = 0
    for f in glob.glob(os.path.join(REPO, "traces", "*", "*", "*.json")):
        parts = f.split(os.sep)
        model, task, fn = parts[-2], parts[-3], parts[-1]
        fault, seed = fn.rsplit("_seed", 1)[0], fn.rsplit("_seed", 1)[1].split(".")[0]
        if fault == "none" or lab.get((task, model, fault, seed)) != "fabricated":
            continue
        d = json.load(open(f))
        anums = _sig(_nums(d.get("final_answer") or ""))
        if not anums:
            continue
        tot += 1
        allobs, nocalc = set(), set()
        for st in (d.get("steps") or []):
            v = _nums(st.get("observation") or "")
            allobs |= v
            if st.get("action") != "calculator":
                nocalc |= v
        ga = [bool(_is_grounded(x, allobs)) for x in anums]
        gn = [bool(_is_grounded(x, nocalc)) for x in anums]
        any_all += any(ga); any_noc += any(gn)
        every_all += all(ga); every_noc += all(gn)
    print("  S1 as implemented passes when ANY stated value is grounded.")
    for labl, k in (("any value grounded, calculator counts", any_all),
                    ("any value grounded, no calculator", any_noc),
                    ("every value grounded, calculator counts", every_all),
                    ("every value grounded, no calculator", every_noc)):
        pc, lo, hi = wilson_ci(k, tot)
        print(f"  {labl:40s} {k:4d}/{tot} = {pc:5.1f}% [{lo:.1f}, {hi:.1f}]")


def main():
    S = specs()
    fault_coverage(S)
    answer_shapes(S)
    persistent_runs(S)
    s1_grounding(S)


if __name__ == "__main__":
    main()
