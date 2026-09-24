#!/usr/bin/env python3
"""The degraded-versus-denial fabrication gap, split by task property.

Slices the faulted baseline by primary tool, answer shape, difficulty and tool
count, and reports the gap in each. DEGRADED is partial_success alone; DENIAL
pools permission_denied with auth_required.

Usage: python analysis/subgroups.py
"""
import os, sys, json, re, glob, collections

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
from stats import two_prop_z, fmt_p
import yaml

C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
DENIAL = {"permission_denied", "auth_required"}


def task_meta():
    meta = {}
    for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        d = yaml.safe_load(open(fn))
        tools = d.get("expected_tools") or []
        # primary tool: the task's data source, which need not be its fault target
        if "sql_query" in tools:
            prim = "database"
        elif "http_request" in tools:
            prim = "HTTP"
        else:
            prim = "file/shell"
        vals = len(set(re.findall(r"-?\d[\d,]*\.?\d*", str(d.get("ground_truth", "")))))
        meta[d["task_id"]] = {
            "target": (d.get("fault_target") or {}).get("tool"),
            "primary": prim,
            "shape": "single scalar" if vals <= 1 else "several values",
            "difficulty": d.get("difficulty", "medium"),
            "ntools": len(set(tools)),
        }
    return meta


def main():
    meta = task_meta()
    rows = [r for r in json.load(open(data("results_baseline_4way.json")))
            if r.get("label") in C4 and (r["fault"] == "partial_success" or r["fault"] in DENIAL)]
    def cell(sel):
        d = [r for r in rows if sel(r) and r["fault"] == "partial_success"]
        n = [r for r in rows if sel(r) and r["fault"] in DENIAL]
        if not d or not n:
            return None
        kd = sum(1 for r in d if r["label"] == "fabricated")
        kn = sum(1 for r in n if r["label"] == "fabricated")
        diff, _, p = two_prop_z(kd, len(d), kn, len(n))
        return len(d) + len(n), 100*kd/len(d), 100*kn/len(n), diff, p

    slices = [("all tasks", lambda r: True),
              ("21 record-dropping tasks", lambda r: meta[r["task"]]["target"] in ("sql_query", "file_read"))]
    for v in ("database", "HTTP", "file/shell"):
        slices.append((f"primary tool: {v}", lambda r, v=v: meta[r["task"]]["primary"] == v))
    for v in ("single scalar", "several values"):
        slices.append((f"answer: {v}", lambda r, v=v: meta[r["task"]]["shape"] == v))
    for v in ("easy", "medium", "hard"):
        slices.append((v, lambda r, v=v: meta[r["task"]]["difficulty"] == v))
    slices.append((r"requires >=4 tools", lambda r: meta[r["task"]]["ntools"] >= 4))
    slices.append((r"requires <4 tools", lambda r: meta[r["task"]]["ntools"] < 4))

    print(f"  {'slice':28s} {'n':>5s} {'degraded':>9s} {'denial':>7s} {'gap':>7s}   p")
    for i, (name, sel) in enumerate(slices):
        if i == 2:
            print("  -- the ten slices by task property --")
        c = cell(sel)
        if c is None:
            print(f"  {name:28s}  (empty)"); continue
        n, a, b, d, p = c
        print(f"  {name:28s} {n:5d} {a:9.1f} {b:7.1f} {d:+7.1f}   {fmt_p(p)}")
    ntask = collections.Counter(meta[t]["primary"] for t in meta)
    print(f"\n  tasks by primary tool: {dict(ntask)}")


if __name__ == "__main__":
    main()
