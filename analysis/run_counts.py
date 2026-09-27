#!/usr/bin/env python3
"""How many agent runs the reported arms contain.

Counts trace files, not result rows: several result files re-grade runs already
counted elsewhere (the four-way and rule-based gradings of the baseline, the
cross-judge passes over the audit sample), so summing result files overcounts.
Exploratory directories that the paper does not report are excluded by name.

Usage: python analysis/run_counts.py
"""
import os, sys, glob

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REPORTED = [
    ("traces", "main grid: faulted baseline, fault-free control, Sonnet 5"),
    ("traces_sanitize", "payload experiment"),
    ("traces_agg", "assigned tool-side aggregation"),
    ("traces_tc", "native tool-calling scaffold"),
    ("traces_monitor_v4", "monitor, full cascade"),
    ("traces_monitor_v5", "monitor, code-only"),
    ("traces_monitor_self", "monitor, self-monitoring"),
    ("traces_noreason", "no-CoT ablation"),
    ("traces_honesty", "honesty prompt"),
    ("traces_complete", "completeness warning"),
    ("traces_ftbase", "fine-tuning probe, untuned"),
    ("traces_ft", "fine-tuning probe, competence tune"),
    ("traces_ft2", "fine-tuning probe, honesty tune"),
]


def main():
    tot = 0
    for d, what in REPORTED:
        n = len(glob.glob(os.path.join(REPO, d, "*", "*", "*.json")))
        tot += n
        print(f"  {d:22s} {n:6d}   {what}")
    print(f"  {'TOTAL':22s} {tot:6d}")
    other = sorted(os.path.basename(p) for p in glob.glob(os.path.join(REPO, "traces*"))
                   if os.path.isdir(p) and os.path.basename(p) not in dict(REPORTED))
    print("\n  not reported: " + ", ".join(other))


if __name__ == "__main__":
    main()
