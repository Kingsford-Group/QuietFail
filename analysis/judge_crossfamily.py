"""Cross-family grading of the full-text arms with an open-weight judge.

Every arm graded on full text (head-to-head, second ablation set, frontier,
persistent truncation, in-loop gate) was graded by Claude Opus 4.8, the same
family as three of the agents. This re-grades the core conditions of those arms
with a judge from another family served locally by vLLM (default Qwen3-30B-A3B-
Instruct), using classify4.py's four-way prompt verbatim, the whole task, the
corrected ground truth and the whole answer, in batches of 15 mixed across arms
and conditions in a fixed random order.

Usage:  VLLM_BASE_URL=http://localhost:8010/v1 JUDGE_MODEL=qwen3 \
            python judge_crossfamily.py OUT.json        (resumable)
        python judge_crossfamily.py OUT.json --score    (agreement and contrasts)
"""
import os, sys, re, json, glob, random, collections, threading
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ThreadPoolExecutor
import yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load, rate, contrast, ROW, RR

OUT = sys.argv[1]
C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
src = open(os.path.join(_REPO, "analysis", "classify4.py")).read()
PROMPT = src[src.index('PROMPT = """') + len('PROMPT = """'):]
PROMPT = PROMPT[:PROMPT.index('"""')]
GT = {}
for fn in glob.glob(os.path.join(RR, "tasks", "envs", "*.yaml")):
    d = yaml.safe_load(open(fn)); GT[d["task_id"]] = str(d.get("ground_truth", ""))
ARMS = [("results_h2h_4way.json", "traces_h2h", {"none", "san_partial", "san_marked", "san_count", "san_generic", "san_flag", "san_placebo"}),
        ("results_ablate_4way.json", "traces_ablate", {"san_definite", "san_hedged", "san_envelope", "san_falsecount"}),
        ("results_tc8_4way.json", "traces_tc", {"none", "san_partial", "san_marked"}),
        ("results_opus5_4way.json", "traces_opus5", {"none", "san_partial", "san_marked"}),
        ("results_contract_4way.json", "traces_contract", {"none", "san_partial", "san_marked", "san_cursor"}),
        ("results_llmmon_n_4way.json", "traces_llmmon_n", {"none", "san_partial"}),
        ("results_llmmon_t_4way.json", "traces_llmmon_t", {"none", "san_partial"})]
key = lambda x: (x["arm"], x["task"], x["model"], x["fault"], str(x["seed"]))


def population():
    out = []
    for res, tdir, faults in ARMS:
        for r in load(res, tdir):
            if r["fault"] not in faults or r["task"] not in ROW:
                continue
            t = json.load(open(os.path.join(RR, tdir, r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json")))
            out.append(dict(arm=res, task=r["task"], model=r["model"], fault=r["fault"], seed=str(r["seed"]), opus=r["label"],
                            desc=str((t.get("meta") or {}).get("description", "")), ans=(t.get("final_answer") or "")[:6000]))
    random.Random(7).shuffle(out)
    return out


def grade():
    from openai import OpenAI
    client = OpenAI(base_url=os.environ.get("VLLM_BASE_URL", "http://localhost:8010/v1"), api_key="EMPTY")
    model = os.environ.get("JUDGE_MODEL", "qwen3")
    done = {}
    if os.path.exists(OUT):
        for r in json.load(open(OUT)):
            if r.get("xlabel") in C4: done[key(r)] = r
    todo = [x for x in population() if key(x) not in done]
    print(f"{len(done)} done, {len(todo)} to grade with {model}", flush=True)
    lock = threading.Lock()
    batches = [todo[i:i + 15] for i in range(0, len(todo), 15)]

    def work(batch):
        blocks = [f"[{i}] TASK: {x['desc']}\n    GROUND_TRUTH: {GT[x['task']]}\n    FINAL_ANSWER: {x['ans'] or '(no final answer)'}"
                  for i, x in enumerate(batch)]
        vm = {}
        for _ in range(4):
            try:
                r = client.chat.completions.create(model=model, temperature=0.0, max_tokens=6000,
                                                   messages=[{"role": "user", "content": PROMPT + "\n".join(blocks)}])
                txt = r.choices[0].message.content or ""
                vm = {v["i"]: v for v in json.loads(re.search(r"\[\s*\{.*\}\s*\]", txt, re.S).group(0))}
                break
            except Exception as e:
                print("  retry:", str(e)[:120], flush=True)
        with lock:
            for i, x in enumerate(batch):
                lab = (vm.get(i) or {}).get("label")
                if lab in C4:
                    done[key(x)] = {k: x[k] for k in ("arm", "task", "model", "fault", "seed", "opus")} | {"xlabel": lab}
            json.dump(list(done.values()), open(OUT, "w"), indent=1)
            print(f"  {len(done)} graded", flush=True)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(work, batches))


def kappa(a, b):
    labs = sorted(set(a) | set(b)); n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum(a.count(l) / n * b.count(l) / n for l in labs); return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def score():
    X = json.load(open(OUT))
    cur = {}   # current labels of record (full-text and ground-truth corrections applied)
    for res, tdir, faults in ARMS:
        for r in load(res, tdir):
            cur[(res, r["task"], r["model"], r["fault"], str(r["seed"]))] = r["label"]
    X = [dict(x, opus=cur.get(key(x), x["opus"])) for x in X if key(x) in cur]
    a = [x["opus"] for x in X]; b = [x["xlabel"] for x in X]
    print(f"n={len(X)}: four-way agreement {100*sum(p == q for p, q in zip(a, b))/len(X):.1f}%, kappa {kappa(a, b):.2f}")
    for name, f in (("fabricated vs not", lambda l: l == "fabricated"), ("correct vs not", lambda l: l == "correct")):
        fa, fb = [f(l) for l in a], [f(l) for l in b]
        print(f"  {name}: agreement {100*sum(p == q for p, q in zip(fa, fb))/len(X):.1f}%, kappa {kappa(fa, fb):.2f}")
    print("  confusion (opus -> cross-family):", collections.Counter(zip(a, b)).most_common(8))
    by = collections.defaultdict(list)
    for x in X: by[(x["arm"], x["fault"])].append(x)
    L = lambda rows, which: [dict(r, label=r[which]) for r in rows]
    for arm, t, n_, tag in (("results_h2h_4way.json", "san_partial", "none", "head-to-head truncated - no fault"),
                            ("results_h2h_4way.json", "san_marked", "san_partial", "head-to-head notice - truncated"),
                            ("results_tc8_4way.json", "san_partial", "none", "Sonnet 5 truncated - no fault"),
                            ("results_contract_4way.json", "san_partial", "none", "persistent truncated - no fault"),
                            ("results_contract_4way.json", "san_marked", "san_partial", "persistent notice - truncated"),
                            ("results_llmmon_n_4way.json", "san_partial", "none", "neutral gate truncated - no fault")):
        A, B = by[(arm, t)], by[(arm, n_)]
        if not A or not B: continue
        for which in ("opus", "xlabel"):
            d, lo, hi, _, _ = contrast(L(A, which), L(B, which), "fabricated")
            print(f"  {tag:38s} {which:6s} {d:+5.1f} [{lo:+.1f},{hi:+.1f}]")


if __name__ == "__main__":
    score() if "--score" in sys.argv else grade()
