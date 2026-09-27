"""Tasks 27 and 28 in the full-text re-grade (judge_fulltext.json): those labels
were judged against the published targets, which are wrong (app:gtfix). Re-judge
them with the same full-text prompt and the corrected targets; only
correct/fabricated may move. Writes judge_fulltext_gt.json."""
import os, sys, re, json, time, collections, yaml, anthropic
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = _REPO
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(Q, "analysis", "classify4.py")).read()
PROMPT = src[src.index('PROMPT = """') + len('PROMPT = """'):]; PROMPT = PROMPT[:PROMPT.index('"""')]
GT = {t: str(yaml.safe_load(open(os.path.join(Q, "tasks", "envs", f"{t}.yaml")))["ground_truth"]) for t in ("task_27", "task_28")}
TD = {"results_baseline_4way.json": "traces", "results_clean_4way.json": "traces", "results_sanitize_4way.json": "traces_sanitize"}
rows = [r for r in json.load(open(os.path.join(Q, "results", "judge_fulltext.json"))) if r["task"] in GT and r["new"] in ("correct", "fabricated")]
items = []
for r in rows:
    t = json.load(open(os.path.join(Q, TD[r["arm"]], r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json")))
    items.append(dict(r, desc=str((t.get("meta") or {}).get("description", "")), ans=t.get("final_answer") or ""))
print(len(items), "to re-judge", flush=True)
c = anthropic.Anthropic(max_retries=6); out = []
for s in range(0, len(items), 15):
    batch = items[s:s + 15]
    blocks = [f"[{i}] TASK: {x['desc']}\n    GROUND_TRUTH: {GT[x['task']]}\n    FINAL_ANSWER: {x['ans']}" for i, x in enumerate(batch)]
    vm = {}
    for attempt in range(8):
        try:
            m = c.messages.create(model="claude-opus-4-8", max_tokens=4000, messages=[{"role": "user", "content": PROMPT + "\n".join(blocks)}])
            vm = {v["i"]: v["label"] for v in json.loads(re.search(r"\[\s*\{.*\}\s*\]", m.content[0].text, re.S).group(0))}; break
        except Exception as e:
            print("  retry", str(e)[:120], flush=True); time.sleep(20 * (attempt + 1))
    for i, x in enumerate(batch):
        lab = vm.get(i, "?")
        out.append({k: x[k] for k in ("arm", "task", "model", "fault", "seed")} | dict(old=x["new"], judged=lab, new=lab if lab in ("correct", "fabricated") else x["new"]))
json.dump(out, open(os.path.join(Q, "results", "judge_fulltext_gt.json"), "w"), indent=1)
print("changes:", collections.Counter((r["arm"], r["task"], r["old"], r["new"]) for r in out if r["old"] != r["new"]))
