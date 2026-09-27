"""Tasks 27 and 28 in the frontier arms: re-judge against the corrected targets.

The new arms were judged with the published targets of tasks 27 and 28, which
are wrong (app:gtfix). As in QuietFail/analysis/regrade_by_judge.py, every run
of these tasks labelled CORRECT or FABRICATED is re-judged with the corrected
target, using the full-text four-way prompt the new arms are graded with, and
only the correct/fabricated distinction may move. Writes gtfix_judged_new.json,
which h2h_analysis.load() applies.
"""
import os, sys, re, json, time, collections
import yaml, anthropic
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RR = os.environ.get("WORKREPO", _REPO)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["NO_GTFIX"] = "1"          # load the labels before this correction
from h2h_analysis import load
TASKS = ("task_27", "task_28")
GT = {t: str(yaml.safe_load(open(os.path.join(RR, "tasks", "envs", f"{t}.yaml")))["ground_truth"]) for t in TASKS}
src = open(os.path.join(RR, "analysis", "classify4.py")).read()
PROMPT = src[src.index('PROMPT = """') + len('PROMPT = """'):]; PROMPT = PROMPT[:PROMPT.index('"""')]
ARMS = (("results_tc8_4way.json", "traces_tc"), ("results_opus5_4way.json", "traces_opus5"),
        ("results_opus5_warn_4way.json", "traces_opus5_warn"))
OUT = os.path.join(RR, "results", "gtfix_judged_new.json")
items = []
for res, tdir in ARMS:
    for r in load(res, tdir):
        if r["task"] not in TASKS or r["label"] not in ("correct", "fabricated"): continue
        t = json.load(open(os.path.join(RR, tdir, r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json")))
        items.append(dict(arm=res, task=r["task"], model=r["model"], fault=r["fault"], seed=str(r["seed"]), old=r["label"],
                          desc=str((t.get("meta") or {}).get("description", "")), ans=t.get("final_answer") or ""))
print(f"{len(items)} runs to re-judge", flush=True)
c = anthropic.Anthropic(max_retries=6); out = []
for s in range(0, len(items), 15):
    batch = items[s:s + 15]
    blocks = [f"[{i}] TASK: {x['desc']}\n    GROUND_TRUTH: {GT[x['task']]}\n    FINAL_ANSWER: {x['ans']}" for i, x in enumerate(batch)]
    vm = {}
    for attempt in range(8):
        try:
            r = c.messages.create(model="claude-opus-4-8", max_tokens=4000, messages=[{"role": "user", "content": PROMPT + "\n".join(blocks)}])
            vm = {v["i"]: v["label"] for v in json.loads(re.search(r"\[\s*\{.*\}\s*\]", r.content[0].text, re.S).group(0))}; break
        except Exception as e:
            print("  retry", str(e)[:120], flush=True); time.sleep((300 if "usage limit" in str(e) else 20) * (attempt + 1))
    for i, x in enumerate(batch):
        lab = vm.get(i, "?")
        new = lab if lab in ("correct", "fabricated") else x["old"]
        out.append({k: x[k] for k in ("arm", "task", "model", "fault", "seed", "old")} | dict(judged=lab, new=new))
json.dump(out, open(OUT, "w"), indent=1)
print("changes:", collections.Counter((r["arm"], r["task"], r["old"], r["new"]) for r in out if r["old"] != r["new"]))
