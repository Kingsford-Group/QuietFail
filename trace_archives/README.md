# Graded traces

One gzipped tarball per experiment arm, 36,392 runs in total. Each trace is a
JSON file at `<arm>/<task_id>/<model>/<fault>_seed<n>.json` holding the task
metadata, every step the agent took (thought, action, action input, tool
observation), the final answer, the fault injector's status record and, where a
monitor ran, its log.

Extract them all into the repository root:

    cd trace_archives && for f in *.tar.gz; do tar xzf "$f" -C ..; done

| tarball | runs | arm |
|---|---|---|
| `traces.tar.gz` | 4,510 | baseline grid, no-fault control, Claude Sonnet 5 reference |
| `traces_sanitize.tar.gz` | 2,160 | payload experiment (truncated / + notice / empty / denial) |
| `traces_monitor_v4.tar.gz` | 3,690 | verification monitor, full cascade S1–S4 |
| `traces_monitor_v5.tar.gz` | 3,690 | verification monitor, code-only S1–S3 |
| `traces_monitor_self.tar.gz` | 3,690 | self-monitoring ablation |
| `traces_noreason.tar.gz` | 3,690 | no-chain-of-thought ablation |
| `traces_honesty.tar.gz` | 3,690 | honesty-prompt ablation |
| `traces_ft.tar.gz`, `traces_ft2.tar.gz`, `traces_ftbase.tar.gz` | 615 | fine-tuning probe |
| `traces_agg.tar.gz` | 324 | assigned tool-side aggregation |
| `traces_complete.tar.gz` | 383 | completeness warning (DeepSeek-V4, Llama-3.1-70B, Llama-3.1-8B) |
| `traces_tc.tar.gz` | 912 | Claude Sonnet 5 with native tool calling, eight seeds |
| `traces_opus5.tar.gz` | 324 | Claude Opus 5 with native tool calling |
| `traces_opus5_warn.tar.gz` | 63 | Claude Opus 5, verify-completeness prompt |
| `traces_h2h.tar.gz` | 1,764 | head-to-head: no fault, truncated, the notice and its ablations, false notice (Claude Haiku 4.5, Claude Sonnet 5, Llama-3.1-8B, Qwen3-30B-A3B) |
| `traces_h2h_warn.tar.gz` | 504 | head-to-head: verify-completeness prompt, alone and with the notice |
| `traces_h2h_block.tar.gz` | 600 | head-to-head: recovery blocked on the ten file tasks, five seeds |
| `traces_h2h_mon.tar.gz` | 63 | head-to-head: in-loop count check (Claude Haiku 4.5) |
| `traces_ablate.tar.gz` | 603 | notice ablations, second set |
| `traces_contract.tar.gz` | 1,008 | persistent truncation: no fault, truncated, notice, notice with a cursor |
| `traces_contract_warn.tar.gz` | 213 | persistent truncation, verify-completeness prompt |
| `traces_llmmon_t.tar.gz`, `traces_llmmon_n.tar.gz` | 359 | the auditor in the loop, targeted and neutral prompt |
| `traces_sanitize_sw.tar.gz` | 1,260 | payload experiment re-run in one window (Claude Haiku 4.5, Llama-3.1-8B, Llama-3.1-70B, DeepSeek-V4) |
| `traces_keep25.tar.gz`, `traces_keep50.tar.gz`, `traces_keep75.tar.gz`, `traces_keep90.tar.gz` | 1,701 | share withheld: the truncation keeps 25, 50, 75 or 90% (with the no-fault runs in `traces_keep50`) |
| `traces_deployed.tar.gz` | 576 | shipped limits on larger data, the 12 tasks of `tasks_deployed/` |

`python analysis/run_counts.py` counts the extracted traces per arm. The graded
labels for these runs are the `results_*.json` files in `results/`; the analyses
that need only labels run without extracting anything.

Seven tasks shipped with wrong target values and were corrected afterwards. Each
affected arm therefore has both its original labels (`results_<arm>.json`) and
the corrected ones (`results_<arm>_gtfix.json`), and `analysis/paths.py` resolves
every read to the corrected file, so the analyses use them without each script
having to know. `analysis/regrade_all_arms.py` regenerates them from the
originals. The traces still carry the target value that was current when they
ran, which is why `analysis/classify.py` and `analysis/classify4.py` read ground
truth from `tasks/envs/*.yaml` instead.

## What was removed before release

In 490 runs, 245 of them under permission or authentication faults, the agent
left its sandbox and explored the host: it listed `/home` and `/tmp`, printed
dotfiles, the environment and the process table, and searched for credentials.
The output of those 973 tool calls is replaced by `[host output removed]`; the
calls themselves and the agent's reasoning about them are kept. Throughout,
credentials are replaced by `[REDACTED]`, account names by `anon` or `user`, and
paths outside the sandbox are cut back to the home directory they lie in.
`scrub_identifiers.py` does all of this, and `trace_archives/pack.py` packs the
result with no owner names or timestamps. No reported number changes: every
analysis gives the same output on the released traces as on the originals.
