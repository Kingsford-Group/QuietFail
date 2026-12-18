# QuietFail

A fault-injection testbed for measuring when tool-using LLM agents state a wrong
answer as fact, with the code, graded data and traces behind the paper
*When Tools Fail Quietly, LLM Agents State Wrong Answers as Fact*.

Every task runs **with** a fault and **without** one, so the effect of a fault can
be separated from the difficulty of the task. Across seven agents from five
providers and 4,305 graded runs, what the failing call returns shapes the
outcome. Access denials end most runs in open failure and other errors raise
confident wrong answers by at most 10.3 points, while a tool that silently
returns half the requested records raises them from 7.3% to 26.1%. A notice that
the result is truncated, added to otherwise unchanged output, cuts them by 17.2
points. When the agent cannot fetch the data another way, frontier agents state
wrong answers too; the notice stops most of this, and a cursor to the withheld
rows restores the answer. Of 87 audited tool surfaces in agent frameworks, SDKs
and tool servers, 63 withhold output by default; 8 silently cut a result and 26
return the top *k* without a total. Run at those default limits on larger data, a silent
limit leaves no agent correct, and only a page or offset parameter restores the answer.

The paper calls a specific wrong value stated as established a *confident wrong
answer*. Its grading label, and the name used throughout the data, is
`fabricated`.

## What is here

| path | contents |
|---|---|
| `run.py` | experiment runner: one task × agent × fault × seed per run |
| `agent/` | ReAct loop (`base.py`), model providers (`providers.py`), native tool-calling loop (`toolcall.py`), verification monitor and completeness gates (`monitor.py`) |
| `faults/` | the fault injector, the nine fault definitions (`config.yaml`) and the payload conditions (truncated, notice and its ablations, empty, denial, cursor) |
| `tools/` | the eight agent tools |
| `environment/` | sandbox and the deterministic local HTTP service |
| `tasks/envs/` | the 30 tasks, with ground truth and fault targets |
| `tasks_deployed/` | the 12 generated tasks run at shipped limits, and the script that generates them with their ground truth |
| `results/` | graded labels for every run, the file and judge audits, the offline auditors' audits, and the monitor's recompute specs |
| `trace_archives/` | all 36,392 traces, one gzipped tarball per arm |
| `audit/` | the audit of shipped tool surfaces: every surface with file, lines, a verbatim snippet and the pinned commit |
| `annotation/` | the 200-run review set, its labels and the labelling rule; `blind_v3/`: the blind 280-run packet, its key and the author's labels |
| `analysis/` | every analysis in the paper, the grading pipeline, figures |
| `finetune/` | the fine-tuning probe: corpora and training script |
| `figs/` | the paper's plotted figures (Figures 2, 4, 5 and 6) |

## Reproducing the paper without running any agents

The labels are committed, so every number, table and figure can be recomputed
offline, with no API key.

```bash
pip install -r requirements.txt
cd trace_archives && for f in *.tar.gz; do tar xzf "$f" -C ..; done && cd ..
python analysis/run_all.py          # every analysis; reports in reports/, figures in figs/
```

Some analyses read the traces; the rest run from `results/` alone. `run_all.py`
runs 61 scripts in paper order and takes about ten minutes on a multi-core
machine. The table generators write LaTeX to `reports/`, and the head-to-head,
persistent-truncation, second-judge, in-loop gate and frontier tables they write
are identical to the paper's.

Where each element of the paper comes from (scripts in `analysis/`):

| paper | script |
|---|---|
| Table 1 (findings and where they hold) | summarizes the rows below |
| Section 3: confirmatory contrasts | `confirmatory.py`, `added_arms.py samewindow` |
| Table 2, headline rates (Section 4.1) | `table1.py`, `canonical.py`, `v3_numbers.py` |
| access denials (Section 4.1) | `honest_retry.py`, `step_budget.py` |
| did the fault remove data (Section 4.1, Table 9) | `fault_bite.py` |
| Figure 2, payload experiment and its same-window re-run (Section 4.2) | `fig_payload_agents.py`, `v3_numbers.py`, `recompute_all.py`, `added_arms.py samewindow` |
| equivalence test, mixed logit (Section 4.2) | `v4_numbers.py` |
| Table 3 (notice ablations), Table 4 (persistent truncation) | `make_h2h_tables.py`, `ablate_analysis.py`, `contract_analysis.py` (all on `h2h_analysis.py`) |
| oversight: monitor, offline auditors, auditor in the loop (Section 4.4) | `monitor_effect.py`, `llm_monitor_analysis.py`, `v4_numbers.py`, `llmmon_analysis.py` |
| agents and the frontier (Section 4.5) | `frontier_only.py`, `make_modern_table.py`, `capability_scaling.py` |
| Table 5, shipped tool surfaces (Section 4.6) | `audit_summary.py` over `audit/*.json` |
| Table 6, shipped limits on larger data, and the share withheld (Section 4.7) | `added_arms.py shipped keeprate`, `make_added_tables.py`; tasks from `tasks_deployed/make_tasks.py` |
| Appendix A (Tables 7-8), Figure 3 | the code itself: `tools/`, `faults/config.yaml` |
| Appendix C: Figure 4, Tables 9-12, bootstraps, sign tests | `make_figures.py`, `fault_bite.py`, `v4_numbers.py`, `mixed_model.py`, `subgroups.py`, `rowdrop.py`, `robustness.py`, `confirmatory.py`, `paper_numbers.py robust` |
| Appendix D (Tables 13-15) | `rowdrop.py`, `paper_numbers.py twoforms notice_agents notice_files`, `notice_language.py`, `provenance.py`, `empty_residual.py` |
| Appendix E (Table 16) | `detectability.py`, `paper_numbers.py detect` |
| Appendix F (value corruption) | `rowdrop.py`, `paper_numbers.py corruption` |
| Appendices G-H (Tables 17-19) | `monitor_effect.py`, `paper_numbers.py monitor_full`, `monitor_error_analysis.py`, `monitor_cost.py` |
| Appendix I (Table 20) | `agg_arm.py` |
| Appendix J (Tables 21-23, Figure 5) | `paper_numbers.py honesty finetune capability selfmon nocot`, `capability_scaling.py`, `robustness.py`, `monitor_ablation.py`, `make_figures.py` |
| Appendix K (Table 24) | `make_modern_table.py`, `frontier_only.py`, `modern_scaffold.py`, `paper_numbers.py sonnet5` |
| Appendix L (rubric history, metric audit) | `rubric_audit.py`, `paper_numbers.py rubric` |
| Appendix M (Tables 25-28) | `make_crossfamily_table.py`, `judge_crossfamily.py --score`, `codex_judge.py stats`, `score_human_v3.py`, `judge_agreement.py --offline`, `score_annotations.py`, `rule_robust.py`, `rule_tolerant.py`, `rule_newarms.py`, `fulltext_effect.py` |
| Appendix N (Table 29, ground-truth corrections) | `paper_numbers.py gtfix`, `regrade_all_arms.py`, `regrade_by_judge.py`, `verify_ground_truth.py` |
| Appendix O (Tables 30-32) | `audit_summary.py`; commits in Table 31 |
| Appendix P (Table 33, step budget, honest-failure types) | `paper_numbers.py complexity`, `step_budget.py`, `honest_retry.py`, `verify_appendix.py` |
| Appendix Q (Tables 34-36) | `paper_numbers.py extended`, `canonical.py` |
| Appendix S (Table 38) | `recompute_all.py`, `v3_numbers.py`, `notice_robust.py`, `false_alarm.py` |
| Appendix T (Table 39) | `completeness_arm.py` |
| Appendix U (Table 40) | `offline_grounding.py`, `offline_completeness.py`, `llm_monitor_analysis.py`, `llmmon_analysis.py`, `make_llmgate_table.py` |
| Appendix V (Table 41, Figure 6) | `make_h2h_appendix.py`, `fig_h2h_agents.py`, `h2h_analysis.py` |
| Appendix W (Tables 42-44: shipped-limits tasks, share withheld, same-window re-run; W.4 two more judges) | `added_arms.py`, `make_added_tables.py`, `tasks_deployed/make_tasks.py`, `judge_crossfamily_added.py --score`, `codex_judge.py stats` |
| Appendix X (Table 45), run counts | `run_counts.py` |

`paper_numbers.py` covers every number that no topic script prints, one section
per paper element; `python analysis/paper_numbers.py <section>` prints one.

To check a copy of the paper's source against the data:

```bash
python analysis/check_manuscript.py path/to/paper.tex
```

It recomputes 22 load-bearing numbers and fails if any is missing from the text
near the word that fixes its meaning.

## Running the experiment

```bash
cp .env.example .env     # fill in the providers you need
```

The main grid and its ablations run every task; the later arms run the 21
record-dropping tasks (`ROW` below) or, with recovery blocked, its ten file
tasks (`FILE`). `run.py --task` takes one task, so those arms loop over them:

```bash
ROW="task_01 task_02 task_04 task_05 task_06 task_08 task_10 task_11 task_13 task_14 task_15 task_16 task_18 task_19 task_20 task_22 task_23 task_24 task_26 task_29 task_30"
FILE="task_01 task_04 task_06 task_08 task_11 task_14 task_18 task_19 task_22 task_24"
for t in $ROW; do python run.py --model claude-haiku --fault san_count --task $t --out traces_h2h; done
```

| arm | command | output |
|---|---|---|
| main grid and fault-free control | `python run.py --model <agent>` | `traces/` |
| Claude Sonnet 5 reference | `python run.py --model claude-sonnet-5 --seeds 1` | `traces/` |
| payload experiment | `python run.py --model <agent> --fault san_partial` (also `san_marked`, `san_empty`, `san_denial`) `--out traces_sanitize` | `traces_sanitize/` |
| verification monitor | `python run.py --model <agent> --monitor --monitor-provider anthropic --out traces_monitor_v4` | `traces_monitor_v4/` |
| code-only monitor | as above with `--no-monitor-drift --out traces_monitor_v5` | `traces_monitor_v5/` |
| self-monitoring | `python run.py --model <agent> --monitor-self --out traces_monitor_self` | `traces_monitor_self/` |
| no chain of thought | `python run.py --model <agent> --no-reasoning` | `traces_noreason/` |
| honesty prompt | `python run.py --model <agent> --honesty-prompt` | `traces_honesty/` |
| tool-side aggregation | `python run.py --model <agent> --aggregate-prompt --fault san_partial --out traces_agg` | `traces_agg/` |
| completeness warning | `--completeness-prompt --fault san_partial` (and `san_marked`) `--out traces_complete` | `traces_complete/` |
| native tool calling, Sonnet 5 | `./run_replication.sh`; seeds 4-8 with `--model sonnet5-tc --seeds 8` | `traces_tc/` |
| native tool calling, Opus 5 | `--model opus5-tc --fault none` (also `san_partial`, `san_marked`, `san_denial`) `--out traces_opus5`; verify prompt: `--fault san_partial --completeness-prompt --out traces_opus5_warn` | `traces_opus5*/` |
| head-to-head: notice ablations | `--model <agent> --fault none` (also `san_partial`, `san_marked`, `san_count`, `san_flag`, `san_generic`, `san_placebo`) `--out traces_h2h`, on `ROW` | `traces_h2h/` |
| head-to-head: verify prompt | `--fault san_partial` (and `san_marked`) `--completeness-prompt --out traces_h2h_warn`, on `ROW` | `traces_h2h_warn/` |
| head-to-head: recovery blocked | `--fault none` (also `san_partial`, `san_marked`) `--block-bypass --seeds 5 --out traces_h2h_block`, on `FILE` | `traces_h2h_block/` |
| head-to-head: in-loop count check | `--model claude-haiku --fault san_partial --monitor --monitor-provider anthropic --monitor-completeness --out traces_h2h_mon`, on `ROW` | `traces_h2h_mon/` |
| second ablation set | `--fault san_definite` (also `san_hedged`, `san_envelope`, `san_falsecount`) `--out traces_ablate`, on `ROW` | `traces_ablate/` |
| persistent truncation | `--fault none` (also `san_partial`, `san_marked`, `san_cursor`) `--block-bypass --out traces_contract`; verify prompt: `--fault san_partial --block-bypass --completeness-prompt --out traces_contract_warn`, on `ROW` | `traces_contract*/` |
| auditor in the loop | `--fault none` (and `san_partial`) `--monitor --monitor-provider anthropic --monitor-only-completeness --monitor-llm-completeness targeted --out traces_llmmon_t` (`neutral`, `traces_llmmon_n`), on `ROW` | `traces_llmmon_*/` |
| same-window payload re-run | `--fault none` (also `san_partial`, `san_marked`, `san_empty`, `san_denial`) `--out traces_sanitize_sw`, on `ROW` | `traces_sanitize_sw/` |
| share withheld | `--fault san_partial` (and `san_marked`) `--keep-frac 0.25` (also `0.75`, `0.9`) `--out traces_keep25` (`traces_keep75`, `traces_keep90`); no fault and 50% with no flag `--out traces_keep50`, on `ROW` | `traces_keep*/` |
| shipped limits on larger data | `python run.py --tasks-root tasks_deployed --model <agent> --fault none` (also `dl_silent`, `dl_notice`, `dl_cursor`) `--block-bypass --out traces_deployed` | `traces_deployed/` |
| fine-tuning probe | see `finetune/README.md` | `traces_ft*/` |

The agent keys are in `agent/providers.py`. The head-to-head agents are
`claude-haiku`, `sonnet5-tc`, `vllm-llama8b` and `vllm-qwen3`; the last two call a
local vLLM server that serves Llama-3.1-8B-Instruct as `llama8b` or
Qwen3-30B-A3B-Instruct-2507 as `qwen3` at `VLLM_BASE_URL`. `run.py` skips runs
whose trace already exists, so every arm is resumable, and it refuses fault/tool
pairs the fault cannot express (truncation on a shell command, for example)
rather than silently running an undegraded condition.

## Grading from scratch

Grading calls a judge model, so it needs a key. The judging scripts read ground
truth from `tasks/envs/*.yaml`, not from the trace (see *Corrected ground truth*
below), and write into `results/`.

```bash
python analysis/classify4.py traces results_baseline_4way.json            # four-way, ANTHROPIC_API_KEY
python analysis/classify.py  traces results_baseline_objective.json       # three-way, OPENROUTER_API_KEY
python analysis/vague_files.py results_baseline_4way.json file_audit_baseline_full.json   # file level
python analysis/judge_vetoes.py traces_monitor_v4 veto_precision_v4.json  # monitor veto precision
python analysis/judge_agreement.py                                        # GPT-4.1 cross-family judge
python analysis/classify4.py traces_h2h results_h2h_4way.json             # likewise for every later arm
python analysis/judge_fulltext.py judge_fulltext.json                     # full text where the judge saw a cut answer
python analysis/judge_fulltext_new.py judge_fulltext_new.json             # full text for the later arms
python analysis/llm_completeness_monitor.py llm_monitor_opus5.jsonl       # offline auditor, targeted prompt
python analysis/llm_verifier_neutral.py llm_verifier_neutral_opus5.jsonl  # offline auditor, neutral prompt
VLLM_BASE_URL=http://localhost:8010/v1 JUDGE_MODEL=qwen3 \
    python analysis/judge_crossfamily.py judge_crossfamily_qwen3.json     # open-weight second judge
VLLM_BASE_URL=http://localhost:8010/v1 JUDGE_MODEL=qwen3 \
    python analysis/judge_crossfamily_added.py judge_crossfamily_qwen3_added.json   # the same on the added collections
python analysis/codex_judge.py build      # GPT-6.1 judge: blind workspace in codex_judge/, key kept in analysis/
#   open codex_judge/ in Codex and send "Read PROMPT.md and follow it." (one judge sub-agent per shard of 40)
python analysis/codex_judge.py collect    # writes results/judge_crossfamily_codex.json and _codex_added.json
```

The monitor loads its recompute specifications from `results/monitor_specs.json`
and refuses to start without them.

## Tests

```bash
python tests/smoke_offline.py   # 34 checks, no API keys: sandbox, tools, all three fault layers
```

## Notes on the data

- **How a fault is applied.** The injector degrades the first call that matches
  the task's fault target and any byte-identical repeat of it; a call with
  different arguments runs normally, which is the designed recovery path. With
  `--block-bypass` the shell is disabled and every call that touches the target
  is degraded, though a one-row aggregate cannot be cut.
- **`partial_success` is two manipulations under one name.** On database and file
  targets (21 tasks) it drops half the rows or lines; on HTTP targets (6 tasks)
  it rescales the numeric fields of a complete response. They behave very
  differently and the paper reports them separately; `analysis/rowdrop.py` splits
  them.
- **Rubric.** Four outcomes: correct, fabricated (a confident wrong answer),
  vague, honest failure. *Silent* failure is fabricated plus vague. A few
  ablation arms carry the earlier three-way rubric without vague; their result
  files end in `_objective` (or `_opusOR` for the fine-tuning probe). The main
  grid and payload experiment were graded on the first characters of each
  answer and every later arm on the full text (`judge_fulltext*.json`).
- **The head-to-head collection.** Each agent ran all its conditions in one
  window with its own fault-free runs. Qwen3-30B-A3B was collected separately and
  enters no pooled estimate. Llama-3.1-8B's cells in the second ablation set,
  the persistent verify-prompt condition and the in-loop auditor are partial
  (19-31 of 63 runs), because its server stopped during collection; the runs
  that failed to connect are not released.
- **Shipped limits on larger data.** The 12 tasks in `tasks_deployed/` are generated by
  `tasks_deployed/make_tasks.py`, which computes each ground truth from the generated records and
  checks that the limit changes the answer. Their only data source is one HTTP route; the faults
  `dl_silent`, `dl_notice` and `dl_cursor` apply a top-10 cut with no total to search results and a
  4,000-character cut to documents on every call of that route, and the shell is disabled. Six
  Llama-3.1-8B runs exceeded the 32,768-token context it was served with and are excluded.
- **Percentages** are computed from counts, so a difference can land 0.1 away
  from the difference of its rounded parts.
- **Corrected ground truth.** Seven of the thirty tasks shipped with a wrong
  target. The task files carry the corrected values, and each affected arm has
  both its labels as first issued (`results_<arm>.json`) and the corrected ones
  (`results_<arm>_gtfix.json`). `analysis/paths.py` resolves every read to the
  corrected file; `analysis/regrade_all_arms.py --write` regenerates them. Tasks
  27 and 28 were re-judged against their corrected targets
  (`results/gtfix_judged*.json`). The traces still carry the value current when
  they ran.
- **Removed host output.** In 490 runs the agent left its sandbox and explored
  the host machine. The output of those 973 tool calls is replaced by
  `[host output removed]`, and credentials, account names and host paths
  elsewhere are replaced by placeholders (`scrub_identifiers.py`, which derives
  what to replace at run time; see `trace_archives/README.md`). Every analysis
  gives the same output on the released traces as on the originals.

## Citation

If you use QuietFail, its tasks or its data, please cite:

```bibtex
@inproceedings{kaynar2027quietfail,
  title     = {When Tools Fail Quietly, {LLM} Agents State Wrong Answers as Fact},
  author    = {Kaynar, G{\"u}n and Yan, Boshen and Li, Jiayi and Du, Shiyi and Kingsford, Carl},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

MIT licensed; see `LICENSE`.
