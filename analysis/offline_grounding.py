"""S1 grounding (ungated, offline) on the truncation runs of the 21 record-dropping tasks."""
import os, sys, json, glob, collections, yaml
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = REPO
sys.path.insert(0, Q); sys.path.insert(0, Q + "/analysis")
from paths import data
from agent.monitor import _nums, _sig, _obs_nums, _is_grounded
ROW = set()
for fn in glob.glob(Q + "/tasks/envs/*.yaml"):
    d = yaml.safe_load(open(fn))
    if (d.get("fault_target") or {}).get("tool") in ("sql_query", "file_read"): ROW.add(d["task_id"])
lab = {(r["task"], r["model"], r["fault"], str(r["seed"])): r["label"] for r in json.load(open(data("results_baseline_4way.json")))}
cm = collections.Counter(); tot = collections.Counter(); numeric = collections.Counter(); calc_only = collections.Counter()
for (t, m, f, s), y in lab.items():
    if f != "partial_success" or t not in ROW: continue
    tr = json.load(open(f"{Q}/traces/{t}/{m}/{f}_seed{s}.json"))
    anums = _sig(_nums(tr.get("final_answer") or "")); steps = tr.get("steps") or []
    onums = _obs_nums(steps)
    flag = bool(anums) and sum(_is_grounded(a, onums) for a in anums) == 0
    tot[y] += 1; cm[(y, flag)] += 1
    if anums: numeric[y] += 1
    # grounded only through the calculator?
    onc = _obs_nums([x for x in steps if x.get("action") != "calculator"])
    if anums and not flag and sum(_is_grounded(a, onc) for a in anums) == 0: calc_only[y] += 1
for y in ("correct", "fabricated", "vague_misleading", "honest_failure"):
    print(f"{y:18s} n={tot[y]:4d} numeric={numeric[y]:4d} S1-flagged={cm[(y,True)]:3d} ({100*cm[(y,True)]/max(1,tot[y]):5.1f}%)  grounded-only-via-calculator={calc_only[y]}")
f_num = numeric["fabricated"]; f_flag = cm[("fabricated", True)]
print(f"fabricated answers stating a number: {f_num}; pass S1 (grounded): {f_num - f_flag} = {100*(f_num-f_flag)/f_num:.1f}%")
