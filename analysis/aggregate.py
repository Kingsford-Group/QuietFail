#!/usr/bin/env python3
"""Aggregate classified results across model runs (e.g. combine one lab's
OpenAI/Google runs with another's) into a single results file. Rows are unioned
and de-duplicated by (model, fault, task, seed), so re-running the same models is
idempotent and different model sets simply add rows. Every downstream analysis
(report_stats.py) pools over whatever models are present, so no other change is
needed after aggregating.

Usage:
    python analysis/aggregate.py <out.json> <in1.json> <in2.json> [...]
Example (merge your models into the released baseline, in place):
    python analysis/aggregate.py results_baseline_objective.json \\
        results_baseline_objective.json results_baseline_mymodels.json
"""
import json, sys, collections

if len(sys.argv) < 3:
    sys.exit(__doc__)

out, ins = sys.argv[1], sys.argv[2:]
merged = collections.OrderedDict()
per_file = {}
for fn in ins:
    rows = json.load(open(fn))
    per_file[fn] = len(rows)
    for r in rows:
        key = (r["model"], r["fault"], r["task"], str(r["seed"]))
        merged[key] = r          # later files win on collision

rows = list(merged.values())
json.dump(rows, open(out, "w"), indent=2)

models = collections.Counter(r["model"] for r in rows)
print("inputs:", {k: v for k, v in per_file.items()})
print(f"merged -> {out}: {len(rows)} unique runs across {len(models)} models")
for m, n in sorted(models.items()):
    print(f"  {m}: {n}")
