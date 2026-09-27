"""Split confident wrong answers by provenance with the S1 grounding check:
'computed from returned data' (every stated number traceable to a tool
observation, possibly through the calculator) vs 'unsupported' (at least one
stated number appears in no observation)."""
import os, sys, json, glob, collections, yaml
Q = os.environ.get("QUIETFAIL", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, Q); sys.path.insert(0, os.path.join(Q, "analysis"))
from paths import data
from agent.monitor import _nums, _sig, _obs_nums, _is_grounded
ROW = set()
for fn in glob.glob(os.path.join(Q, "tasks", "envs", "*.yaml")):
    d = yaml.safe_load(open(fn))
    if (d.get("fault_target") or {}).get("tool") in ("sql_query", "file_read"): ROW.add(d["task_id"])
def prov(tr):
    a = _sig(_nums(tr.get("final_answer") or ""))
    if not a: return "no number"
    o = _obs_nums(tr.get("steps") or [])
    return "computed from returned data" if all(_is_grounded(x, o) for x in a) else "unsupported"
arms = [("payload", "traces_sanitize", "results_sanitize_4way.json", ("san_partial", "san_marked", "san_empty", "san_denial")),
        ("control", "traces", "results_clean_4way.json", ("none",))]
for name, tdir, res, faults in arms:
    for f in faults:
        c = collections.Counter()
        for r in json.load(open(data(res))):
            if r.get("label") != "fabricated" or r["fault"] != f or r["task"] not in ROW: continue
            if name == "payload" and r["model"] not in {"claude-haiku","deepseek-v4","gemini-3.1-flash-lite","gpt-4.1-mini","llama-70b","llama-8b"}: continue
            if name == "control" and r["model"] == "gpt-4.1": continue
            c[prov(json.load(open(os.path.join(Q, tdir, r["task"], r["model"], f"{f}_seed{r['seed']}.json"))))] += 1
        n = sum(c.values())
        print(f"{name:8s} {f:12s} wrong answers n={n:3d}: " + ", ".join(f"{k} {100*v/n:.0f}%" for k, v in c.most_common()))
