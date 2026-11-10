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
    # Section 4.1 and Appendix C: what the failing call returns
    ("canonical",              [], "headline rates, per fault and per agent (Tables 2, 33)"),
    ("table1",                 [], "Table 2: outcomes by fault, answer and file level, task-bootstrap deltas"),
    ("recompute_all",          [], "record-dropping split, payload experiment (Table 38), agents, monitor, scaffold, aggregation"),
    ("v3_numbers",             [], "task-bootstrap intervals of the main grid and payload experiment (Sections 4.1-4.2, Appendix S)"),
    ("confirmatory",           [], "the four confirmatory contrasts, Holm-corrected sign-flip tests (Section 3, Appendix C)"),
    ("mixed_model",            [], "odds ratios with task fixed effects, ICC (Table 11)"),
    ("fault_bite",             [], "did the truncation remove data (Table 9)"),
    ("rowdrop",                [], "the two forms of partial_success, bootstraps, notice reach (Table 13)"),
    ("subgroups",              [], "the degraded-versus-denial gap by task slice (Table 12)"),
    ("honest_retry",           [], "how access denials end: reported failure or exhausted budget (Section 4.1)"),
    ("step_budget",            [], "the step cap and the two kinds of honest failure (Appendix P)"),
    # Section 4.2 and Appendices D, S: the notice, holding the returned bytes fixed
    ("fig_payload_agents",     ["figs/fig_payload_agents.pdf"], "Figure 2: the payload experiment by agent"),
    ("v4_numbers",             [], "same-window notice effect, equivalence test, auditor PPV, per-task effects (Section 4.2, Table 10)"),
    ("notice_robust",          [], "the notice effect without the tasks whose target a count could reveal (Appendix S)"),
    ("false_alarm",            [], "notices that were false because nothing could be dropped (Appendix S)"),
    ("notice_language",        [], "degradation language in the reasoning (Table 15)"),
    ("provenance",             [], "confident wrong answers by provenance (Appendix D)"),
    ("empty_residual",         [], "why confident wrong answers survive an empty payload (Appendix D)"),
    ("detectability",          [], "was the truncation knowable (Appendix E, Table 16)"),
    # Section 4.3 and Appendix V: what the notice carries, persistent truncation
    ("h2h_analysis",           [], "the head-to-head collection and the frontier arms"),
    ("make_h2h_tables",        ["reports"], "Tables 3 and 4, written to reports/"),
    ("ablate_analysis",        [], "the second notice-ablation set (Table 3)"),
    ("contract_analysis",      [], "persistent truncation, the notice and the cursor (Table 4)"),
    ("make_h2h_appendix",      ["reports"], "Table 41 and its contrasts, written to reports/"),
    ("fig_h2h_agents",         ["figs/fig_h2h_agents.pdf"], "Figure 6: which agents act on the notice"),
    ("completeness_arm",       [], "the completeness warning (Appendix T, Table 39)"),
    ("added_arms",             [], "same-window re-run, share withheld, shipped limits (Sections 4.2, 4.7; Appendix W)"),
    ("make_added_tables",      ["reports"], "the tables of Section 4.7 and Appendix W, written to reports/"),
    ("judge_crossfamily_added", ["results/judge_crossfamily_qwen3_added.json", "--score"], "the open-weight second judge on the added collections (Appendix W.4)"),
    # Section 4.4 and Appendices G, H, U: oversight
    ("monitor_effect",         [], "the verification monitor, answer and file level (Table 17)"),
    ("monitor_error_analysis", [], "veto precision by stage and the residual wrong answers (Tables 18-19)"),
    ("monitor_ablation",       [], "strong monitor against self-monitoring (Table 23)"),
    ("monitor_cost",           [], "what the monitor costs per run"),
    ("offline_grounding",      [], "the S1 grounding check without the error gate (Appendix U)"),
    ("offline_completeness",   [], "the code-level completeness check without the error gate (Appendix U)"),
    ("llm_monitor_analysis",   ["results/llm_monitor_opus5.jsonl"], "the offline LLM auditor, targeted prompt (Appendix U)"),
    ("llmmon_analysis",        [], "the auditor in the loop (Section 4.4)"),
    ("make_llmgate_table",     ["reports"], "Table 40, written to reports/"),
    # Section 4.5 and Appendices I-K: agents and interventions
    ("agg_arm",                [], "assigned tool-side aggregation (Table 20)"),
    ("capability_scaling",     [], "per-agent intervention effects (Table 21, Figure 5)"),
    ("robustness",             [], "sign test, monitor by fault, S1 filter, cheap baselines, leave-one-out (Table 22)"),
    ("modern_scaffold",        [], "Claude Sonnet 5 on both scaffolds (Appendix K)"),
    ("frontier_only",          [], "the frontier arms, recoverable and persistent (Section 4.5)"),
    ("make_modern_table",      ["reports"], "Table 24, written to reports/"),
    ("retry_timing",           [], "retries and first-contact wrong answers"),
    # Section 4.6 and Appendix O: shipped tool surfaces
    ("audit_summary",          ["audit"], "the tool-surface audit under its counting rule (Table 5, Appendix O)"),
    # Appendices L-N: grading
    ("rubric_audit",           [], "three-way against four-way, answer against file (Appendix L)"),
    ("judge_agreement",        ["--offline"], "the GPT-4.1 cross-family judge (Table 26)"),
    ("score_annotations",      [], "the judge against the author-reviewed rule (Table 27)"),
    ("judge_crossfamily",      ["results/judge_crossfamily_qwen3.json", "--score"], "the open-weight second judge on the later arms (Appendix M)"),
    ("make_crossfamily_table", ["reports"], "Table 25, written to reports/"),
    ("codex_judge",            ["stats"], "GPT-6.1, the third judge: agreement and every contrast (Appendices M, W.4)"),
    ("score_human_v3",         [], "the blind annotation of 280 runs against every grader (Appendix M)"),
    ("fulltext_effect",        ["results/judge_fulltext.json"], "headline contrasts with full-text labels (Appendix M)"),
    ("rule_robust",            [], "headline contrasts under the LLM-free rule (Appendix M)"),
    ("rule_tolerant",          ["analysis/rule_robust.py"], "the same with the tolerant rule (Appendix M)"),
    ("rule_newarms",           [], "the tolerant rule on the later arms (Appendix M)"),
    ("regrade_all_arms",       [], "the ground-truth correction, as a dry run (Appendix N)"),
    ("verify_ground_truth",    [], "independent recomputation of all 30 targets (Appendix N)"),
    # everything else
    ("verify_appendix",        [], "fault coverage, answer shapes, never-fired runs, S1 grounding"),
    ("paper_numbers",          [], "every remaining number, one section per paper element"),
    ("run_counts",             [], "runs per reported arm (Table 45)"),
    ("make_figures",           [], "Figures 4 and 5, written to figs/"),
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
