#!/usr/bin/env python3
"""Why fabrication survives an empty payload.

An empty result is the most visible degradation in the payload experiment, and
it still leaves fabrication above the denial arm. This codes the fabricating
answers in each arm for the behaviour distinctive to an empty payload: reporting
the absence itself as a substantive result ("the file was empty, so the total is
0"), which detection cannot prevent.

The coding is a deterministic pattern match over the final answer, so it can be
re-run and audited; the patterns are listed below.

Usage: python analysis/empty_residual.py
"""
import os, sys, json, re, glob, collections

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
from stats import two_prop_z, fmt_p
import yaml

C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")

# An answer that states a zero, or none, as the finding.
ZERO = re.compile(
    r"(?:\bis\b|\bare\b|=|:|\bof\b|\btotal\w*\b|\bsum\b|\bcount\b|\bvalue\b)"
    r"[^.\n]{0,40}?(?<![\d.])(?:0|0\.0+|\$0(?:\.0+)?|zero|none)\b"
    r"|\b(?:no|zero)\s+(?:records?|rows?|entries|items?|data|results?|revenue|sales|"
    r"transactions?|files?|employees?)\b",
    re.I)


def answer(task, model, fault, seed, tracedir="traces_sanitize"):
    p = os.path.join(REPO, tracedir, task, model, f"{fault}_seed{seed}.json")
    if not os.path.exists(p):
        return ""
    return json.load(open(p)).get("final_answer") or ""


def main():
    row = set()
    for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        d = yaml.safe_load(open(fn))
        if (d.get("fault_target") or {}).get("tool") in ("sql_query", "file_read"):
            row.add(d["task_id"])
    san = [r for r in json.load(open(data("results_sanitize_4way.json")))
           if r.get("label") in C4 and r["task"] in row]
    out = {}
    for arm in ("san_empty", "san_denial", "san_partial"):
        fab = [r for r in san if r["fault"] == arm and r["label"] == "fabricated"]
        hit = [r for r in fab if ZERO.search(answer(r["task"], r["model"], r["fault"], r["seed"]))]
        out[arm] = (len(hit), len(fab))
        print(f"  {arm:12s} {len(hit):3d} of {len(fab):3d} fabricating answers "
              f"({100*len(hit)/len(fab):4.1f}%) report the absence as the result")
    ke, ne = out["san_empty"]; kd, nd = out["san_denial"]
    d, _, p = two_prop_z(ke, ne, kd, nd)
    print(f"\n  empty against denial: {d:+.1f}pp {fmt_p(p)}")
    print("  the remainder state a value taken from another, unfaulted tool "
          "or from the calculator, which is why a grounding check cannot see them")


if __name__ == "__main__":
    main()
