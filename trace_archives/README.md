# Graded traces

One gzipped tarball per experiment arm, 26,401 runs in total. Each trace is a
JSON file at `<arm>/<task_id>/<model>/<fault>_seed<n>.json` holding the task
metadata, every step the agent took (thought, action, action input, tool
observation), the final answer, and the fault injector's status record.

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
| `traces_tc.tar.gz` | 342 | modern-scaffold replication (native tool calling) |
| `traces_agg.tar.gz` | 324 | assigned tool-side aggregation |

The graded labels for these runs are the `results_*.json` files in `results/`;
the analyses that need only labels run without extracting anything.

Five tasks shipped with wrong target values and were corrected afterwards. Each
affected arm therefore has both its original labels (`results_<arm>.json`) and
the corrected ones (`results_<arm>_gtfix.json`), and `analysis/paths.py` resolves
every read to the corrected file, so the analyses use them without each script
having to know. `analysis/regrade_all_arms.py` regenerates them from the
originals. The traces still carry the target value that was current when they
ran, which is why `analysis/classify.py` and `analysis/classify4.py` read ground
truth from `tasks/envs/*.yaml` instead.

## What was removed before release

In 300 runs, 245 of them under permission or authentication faults, the agent
left its sandbox and explored the host: it listed `/home` and `/tmp`, printed
dotfiles, the environment and the process table, and searched for credentials.
The output of those 714 tool calls is replaced by `[host output removed]`; the
calls themselves and the agent's reasoning about them are kept. Throughout,
credentials are replaced by `[REDACTED]`, account names by `anon` or `user`, and
paths outside the sandbox are cut back to the home directory they lie in.
`scrub_identifiers.py` does all of this, and `trace_archives/pack.py` packs the
result with no owner names or timestamps. No reported number changes: every
analysis gives the same output on the released traces as on the originals.
