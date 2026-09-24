#!/usr/bin/env python3
"""Reproduce every number, table and figure in the paper from the released data.

Runs each analysis in paper order and writes its report to reports/<script>.txt
(and to the terminal with -v). No script here calls a model API: the labels are
in results/, and the scripts that need raw traces read them from the extracted
trace_archives/ (see README.md). Grading traces from scratch is a separate,
API-backed step; see "Grading from scratch" in README.md.

Usage:
    python analysis/run_all.py            # everything, reports in reports/
    python analysis/run_all.py -v         # also echo each report
    python analysis/run_all.py rowdrop    # just the named scripts
"""
import os, sys, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# (script, extra args, what in the paper it produces)
STEPS = [
    ("canonical",              [], "headline rates, per agent and per fault (Tables 1, 4)"),
    ("recompute_all",          [], "Tables 1-2, record-dropping split, payload experiment, agents, monitor, scaffold, aggregation"),
    ("mixed_model",            [], "odds ratios with task fixed effects, ICC (Tables 1, 9)"),
    ("rowdrop",                [], "the two forms of partial_success, bootstraps, notice reach (Table 11)"),
    ("subgroups",              [], "the degraded-versus-denial gap by task slice (Table 10)"),
    ("robustness",             [], "sign test, monitor by fault, S1 filter, cheap baselines, leave-one-out (Table 19)"),
    ("detectability",          [], "was the truncation knowable (Section 4.3, Table 14)"),
    ("notice_language",        [], "degradation language in the reasoning (Table 13)"),
    ("empty_residual",         [], "why fabrication survives an empty payload"),
    ("agg_arm",                [], "assigned tool-side aggregation (Table 17)"),
    ("monitor_effect",         [], "the verification monitor, answer and file level (Table 5)"),
    ("monitor_error_analysis", [], "veto precision by stage and the residual fabrications (Table 16)"),
    ("monitor_ablation",       [], "strong monitor against self-monitoring (Table 20)"),
    ("monitor_cost",           [], "what the monitor costs per run"),
    ("capability_scaling",     [], "per-agent intervention effects (Table 18, Figure 5)"),
    ("retry_timing",           [], "retries and first-contact fabrication"),
    ("step_budget",            [], "the step cap and the two kinds of honest failure"),
    ("verify_appendix",        [], "fault coverage, answer shapes, never-fired runs, S1 grounding"),
    ("rubric_audit",           [], "three-way against four-way, answer against file (Appendix P)"),
    ("score_annotations",      [], "the judge against the author-reviewed rule (Table 23)"),
    ("judge_agreement",        ["--offline"], "the cross-family judge (Table 22)"),
    ("modern_scaffold",        [], "native tool calling with extended thinking (Table 21)"),
    ("regrade_all_arms",       [], "the ground-truth correction, as a dry run (Appendix R)"),
    ("paper_numbers",          [], "every remaining number, one section per paper element"),
    ("run_counts",             [], "runs per reported arm"),
    ("make_figures",           [], "Figures 2, 4, 5, written to figs/"),
]


def main(argv):
    verbose = "-v" in argv
    want = [a for a in argv if not a.startswith("-")]
    steps = [s for s in STEPS if not want or s[0] in want]
    out_dir = os.path.join(REPO, "reports")
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("OPENROUTER_API_KEY", "not-needed-offline")   # judge_agreement --offline makes no call
    failed = []
    for name, extra, what in steps:
        t0 = time.time()
        r = subprocess.run([sys.executable, os.path.join(HERE, f"{name}.py"), *extra],
                           cwd=REPO, env=env, capture_output=True, text=True)
        with open(os.path.join(out_dir, f"{name}.txt"), "w") as fh:
            fh.write(f"# {name}.py {' '.join(extra)}\n# {what}\n\n")
            fh.write(r.stdout)
            if r.returncode:
                fh.write("\n--- stderr ---\n" + r.stderr)
        status = "ok" if r.returncode == 0 else f"FAILED ({r.returncode})"
        print(f"  {name:24s} {status:12s} {time.time()-t0:6.1f}s   {what}")
        if verbose:
            print(r.stdout)
        if r.returncode:
            failed.append(name)
    print(f"\nreports in reports/; {len(steps) - len(failed)} of {len(steps)} ran cleanly")
    if failed:
        print("failed: " + ", ".join(failed) + " (the report files carry the error)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
