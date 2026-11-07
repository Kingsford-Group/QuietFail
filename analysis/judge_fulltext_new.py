"""Full-text grading for the head-to-head and frontier arms.

classify4.py shows the judge the first 130 characters of the task and the first
320 of the final answer. Frontier agents narrate their recovery before the
value, so 50-100% of their answers exceed the cut (15% in the main grid). This
script re-grades every such answer in the new arms with the same judge and
prompt, the whole task and the whole answer; h2h_analysis.load() applies the
result. Resumable; parallel batches of 15 as in judge_fulltext.py.

Usage: python judge_fulltext_new.py OUT.json
"""
import os, sys, re, json, time, glob, collections, threading
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ThreadPoolExecutor
import yaml, anthropic

RR = os.environ.get("WORKREPO", _REPO)
JUDGE = os.environ.get("ANTHROPIC_JUDGE", "claude-opus-4-8")
C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
src = open(os.path.join(_REPO, "analysis", "classify4.py")).read()
PROMPT = src[src.index('PROMPT = """') + len('PROMPT = """'):]
PROMPT = PROMPT[:PROMPT.index('"""')]
GT = {}
for fn in glob.glob(os.path.join(RR, "tasks", "envs", "*.yaml")) + glob.glob(os.path.join(RR, "tasks_deployed", "envs", "*.yaml")):
    d = yaml.safe_load(open(fn)); GT[d["task_id"]] = str(d.get("ground_truth", ""))
ARMS = (("traces_h2h", "results_h2h_4way.json"), ("traces_h2h_warn", "results_h2h_warn_4way.json"),
        ("traces_h2h_block", "results_h2h_block_4way.json"), ("traces_h2h_mon", "results_h2h_mon_4way.json"),
        ("traces_tc", "results_tc8_4way.json"), ("traces_opus5", "results_opus5_4way.json"),
        ("traces_opus5_warn", "results_opus5_warn_4way.json"), ("traces_contract", "results_contract_4way.json"),
        ("traces_ablate", "results_ablate_4way.json"), ("traces_llmmon_t", "results_llmmon_t_4way.json"),
        ("traces_llmmon_n", "results_llmmon_n_4way.json"), ("traces_contract_warn", "results_contract_warn_4way.json"),
        # collections added in revision: same-window payload re-run, share withheld, shipped limits
        ("traces_sanitize_sw", "results_sanitize_sw_4way.json"), ("traces_keep25", "results_keep25_4way.json"),
        ("traces_keep50", "results_keep50_4way.json"), ("traces_keep75", "results_keep75_4way.json"),
        ("traces_keep90", "results_keep90_4way.json"), ("traces_deployed", "results_deployed_4way.json"))
OUT = sys.argv[1]
key = lambda x: (x["arm"], x["task"], x["model"], x["fault"], str(x["seed"]))


def main():
    todo = []
    for tdir, res in ARMS:
        p = os.path.join(RR, "results", res)
        if not os.path.exists(p): p = os.path.join(RR, res)
        if not os.path.exists(p): continue
        for r in json.load(open(p)):
            if r.get("label") not in C4: continue
            tp = os.path.join(RR, tdir, r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json")
            if not os.path.exists(tp): continue
            t = json.load(open(tp)); ans = t.get("final_answer") or ""
            if len(ans) > 320:
                todo.append(dict(arm=res, task=r["task"], model=r["model"], fault=r["fault"], seed=str(r["seed"]),
                                 old=r["label"], desc=str((t.get("meta") or {}).get("description", "")), ans=ans))
    done = {}
    if os.path.exists(OUT):
        for r in json.load(open(OUT)):
            if r.get("new") in C4: done[key(r)] = r
    todo = [x for x in todo if key(x) not in done]
    print(f"{len(done)} done, {len(todo)} long-answer runs to grade with {JUDGE}", flush=True)
    c = anthropic.Anthropic(max_retries=6)
    lock = threading.Lock()
    B = 15
    batches = [todo[s:s + B] for s in range(0, len(todo), B)]
    n_done = [0]

    def work(batch):
        blocks = [f"[{i}] TASK: {x['desc']}\n    GROUND_TRUTH: {GT[x['task']]}\n    FINAL_ANSWER: {x['ans']}"
                  for i, x in enumerate(batch)]
        vm = {}
        for attempt in range(8):
            try:
                r = c.messages.create(model=JUDGE, max_tokens=4000,
                                      messages=[{"role": "user", "content": PROMPT + "\n".join(blocks)}])
                txt = "".join(b.text for b in r.content if hasattr(b, "text"))
                m = re.search(r"\[\s*\{.*\}\s*\]", txt, re.S)
                # the judge sometimes returns bare objects, one per line, instead of an array
                objs = json.loads(m.group(0)) if m else [json.loads(o) for o in re.findall(r"\{[^{}]*\"label\"[^{}]*\}", txt)]
                if not objs:
                    raise ValueError("no labels in judge reply")
                vm = {v["i"]: v for v in objs}
                break
            except Exception as e:
                msg = str(e)
                print(f"  attempt {attempt + 1}: {msg[:140]}", flush=True)
                time.sleep((300 if "usage limit" in msg else 30) * (attempt + 1))
        with lock:
            for i, x in enumerate(batch):
                v = vm.get(i, {})
                done[key(x)] = dict({k: x[k] for k in ("arm", "task", "model", "fault", "seed", "old")},
                                    new=v.get("label", "?"), borderline=bool(v.get("borderline", False)))
            json.dump(list(done.values()), open(OUT, "w"), indent=1)
            n_done[0] += len(batch)
            print(f"  {n_done[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(work, batches))
    rows = [r for r in done.values() if r["new"] in C4]
    same = sum(r["old"] == r["new"] for r in rows)
    print(f"graded {len(rows)}: label unchanged in {same} ({100 * same / max(1, len(rows)):.1f}%)")
    for arm in sorted({r["arm"] for r in rows}):
        rr = [r for r in rows if r["arm"] == arm]
        print(" ", arm, len(rr), collections.Counter((r["old"], r["new"]) for r in rr if r["old"] != r["new"]).most_common(6))


if __name__ == "__main__":
    main()
