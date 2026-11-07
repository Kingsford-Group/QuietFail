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
    ("traces_tc", "native tool calling: Sonnet 5, eight seeds"),
    ("traces_opus5", "native tool calling: Opus 5"),
    ("traces_opus5_warn", "Opus 5, verify-completeness prompt"),
    ("traces_monitor_v4", "monitor, full cascade"),
    ("traces_monitor_v5", "monitor, code-only"),
    ("traces_monitor_self", "monitor, self-monitoring"),
    ("traces_noreason", "no-CoT ablation"),
    ("traces_honesty", "honesty prompt"),
    ("traces_complete", "completeness warning"),
    ("traces_h2h", "head-to-head: notice ablations (four agents)"),
    ("traces_h2h_warn", "head-to-head: verify-completeness prompt"),
    ("traces_h2h_block", "head-to-head: recovery blocked, file tasks"),
    ("traces_h2h_mon", "head-to-head: in-loop count check"),
    ("traces_ablate", "notice ablations, second set"),
    ("traces_contract", "persistent truncation, notice and cursor"),
    ("traces_contract_warn", "persistent truncation, verify prompt"),
    ("traces_llmmon_t", "in-loop auditor, targeted prompt"),
    ("traces_llmmon_n", "in-loop auditor, neutral prompt"),
    ("traces_sanitize_sw", "payload experiment, same-window re-run"),
    ("traces_keep25", "share withheld: 25% kept"),
    ("traces_keep50", "share withheld: 50% kept, with no fault"),
    ("traces_keep75", "share withheld: 75% kept"),
    ("traces_keep90", "share withheld: 90% kept"),
    ("traces_deployed", "shipped limits on larger data (tasks_deployed/)"),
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
