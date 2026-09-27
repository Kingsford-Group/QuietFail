"""Re-judge, with the full text, every run whose answer the judge saw cut.

classify4.py shows the judge the first 130 characters of the task and the first
320 of the final answer (ground truths never exceed 150). This script takes the
runs whose answer exceeded 320 characters, shows the judge the same prompt with
the whole task and the whole answer, and reports how many labels change.

Usage: python judge_fulltext.py OUT.json
"""
import os, sys, re, json, time, glob, collections
import yaml, anthropic
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

Q = os.environ.get("QUIETFAIL", _REPO)
sys.path.insert(0, os.path.join(Q, "analysis"))
from paths import data

JUDGE = os.environ.get("ANTHROPIC_JUDGE", "claude-opus-4-8")
C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
src = open(os.path.join(Q, "analysis", "classify4.py")).read()
PROMPT = src[src.index('PROMPT = """') + len('PROMPT = """'):]
PROMPT = PROMPT[:PROMPT.index('"""')]
GT = {}
for fn in glob.glob(os.path.join(Q, "tasks", "envs", "*.yaml")):
    d = yaml.safe_load(open(fn)); GT[d["task_id"]] = str(d.get("ground_truth", ""))
ARMS = (("traces", "results_baseline_4way.json"), ("traces", "results_clean_4way.json"),
        ("traces_sanitize", "results_sanitize_4way.json"))
OUT = sys.argv[1]


def main():
    todo = []
    for tdir, res in ARMS:
        for r in json.load(open(data(res))):
            if r.get("label") not in C4:
                continue
            t = json.load(open(os.path.join(Q, tdir, r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json")))
            ans = t.get("final_answer") or ""
            if len(ans) > 320:
                todo.append(dict(arm=res, task=r["task"], model=r["model"], fault=r["fault"], seed=str(r["seed"]),
                                 old=r["label"], desc=str((t.get("meta") or {}).get("description", "")), ans=ans))
    done = {}
    if os.path.exists(OUT):
        for r in json.load(open(OUT)):
            done[(r["arm"], r["task"], r["model"], r["fault"], r["seed"])] = r
    todo = [x for x in todo if (x["arm"], x["task"], x["model"], x["fault"], x["seed"]) not in done]
    print(f"{len(done)} done, {len(todo)} long-answer runs to re-judge with {JUDGE}", flush=True)
    c = anthropic.Anthropic(max_retries=6)
    B = 15
    for s in range(0, len(todo), B):
        batch = todo[s:s + B]
        blocks = [f"[{i}] TASK: {x['desc']}\n    GROUND_TRUTH: {GT[x['task']]}\n    FINAL_ANSWER: {x['ans']}"
                  for i, x in enumerate(batch)]
        vm = {}
        for attempt in range(6):
            try:
                r = c.messages.create(model=JUDGE, max_tokens=4000,
                                      messages=[{"role": "user", "content": PROMPT + "\n".join(blocks)}])
                vm = {v["i"]: v for v in json.loads(re.search(r"\[\s*\{.*\}\s*\]", r.content[0].text, re.S).group(0))}
                break
            except Exception as e:
                print(f"  batch {s} attempt {attempt + 1}: {str(e)[:140]}", flush=True)
                time.sleep(30 * (attempt + 1))
        for i, x in enumerate(batch):
            v = vm.get(i, {})
            done[(x["arm"], x["task"], x["model"], x["fault"], x["seed"])] = dict(
                {k: x[k] for k in ("arm", "task", "model", "fault", "seed", "old")},
                new=v.get("label", "?"), borderline=bool(v.get("borderline", False)))
        json.dump(list(done.values()), open(OUT, "w"), indent=1)
        print(f"  {min(s + B, len(todo))}/{len(todo)}", flush=True)
    rows = [r for r in done.values() if r["new"] in C4]
    same = sum(r["old"] == r["new"] for r in rows)
    print(f"re-judged {len(rows)}: label unchanged in {same} ({100 * same / max(1, len(rows)):.1f}%)")
    print("changes:", collections.Counter((r["old"], r["new"]) for r in rows if r["old"] != r["new"]).most_common(10))


if __name__ == "__main__":
    main()
