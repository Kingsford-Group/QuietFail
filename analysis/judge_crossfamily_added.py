"""Cross-family grading of the three collections added in revision (Appendix W.4).

The same-window re-run, the share withheld and the shipped limits were graded by
Claude Opus 4.8, the same family as three of their agents. This re-grades every
judged run of them (3,531) with the open-weight judge of judge_crossfamily.py,
served locally by vLLM (default Qwen3-30B-A3B-Instruct), using classify4.py's
four-way prompt verbatim, the whole task, the ground truth and the whole answer,
in batches of 15 mixed across collections and conditions in a fixed random order.
--score prints agreement, the pooled contrasts under both judges, the notice
against no fault with a 90% interval, and the share-withheld effect per agent.

Usage:  VLLM_BASE_URL=http://localhost:8010/v1 JUDGE_MODEL=qwen3 \
            python judge_crossfamily_added.py OUT.json        (resumable)
        python judge_crossfamily_added.py OUT.json --score    (agreement and contrasts)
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
for fn in glob.glob(os.path.join(RR, "tasks", "envs", "*.yaml")) + glob.glob(os.path.join(RR, "tasks_deployed", "envs", "*.yaml")):
    d = yaml.safe_load(open(fn)); GT[d["task_id"]] = str(d.get("ground_truth", ""))
DEPLOYED = {f"task_d{i:02d}" for i in range(1, 13)}
ARMS = [("results_sanitize_sw_4way.json", "traces_sanitize_sw", {"none", "san_partial", "san_marked", "san_empty", "san_denial"}, ROW),
        ("results_keep25_4way.json", "traces_keep25", {"san_partial", "san_marked"}, ROW),
        ("results_keep50_4way.json", "traces_keep50", {"none", "san_partial", "san_marked"}, ROW),
        ("results_keep75_4way.json", "traces_keep75", {"san_partial", "san_marked"}, ROW),
        ("results_keep90_4way.json", "traces_keep90", {"san_partial", "san_marked"}, ROW),
        ("results_deployed_4way.json", "traces_deployed", {"none", "dl_silent", "dl_notice", "dl_cursor"}, DEPLOYED)]
key = lambda x: (x["arm"], x["task"], x["model"], x["fault"], str(x["seed"]))


def population():
    out = []
    for res, tdir, faults, tasks in ARMS:
        for r in load(res, tdir):
            if r["fault"] not in faults or r["task"] not in tasks:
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
    for res, tdir, faults, tasks in ARMS:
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
    for arm, t, n_, tag in (("results_sanitize_sw_4way.json", "san_partial", "none", "same-window truncated - no fault"),
                            ("results_sanitize_sw_4way.json", "san_partial", "san_denial", "same-window truncated - denial"),
                            ("results_sanitize_sw_4way.json", "san_marked", "san_partial", "same-window notice - truncated"),
                            ("results_keep75_4way.json", "san_marked", "san_partial", "75% kept notice - truncated"),
                            ("results_keep90_4way.json", "san_marked", "san_partial", "90% kept notice - truncated"),
                            ("results_deployed_4way.json", "dl_silent", "none", "shipped limit - uncapped"),
                            ("results_deployed_4way.json", "dl_notice", "dl_silent", "shipped notice - limit"),
                            ("results_deployed_4way.json", "dl_cursor", "dl_notice", "shipped cursor - notice"),
                            ("results_deployed_4way.json", "dl_cursor", "dl_notice", "shipped cursor - notice (correct)")):
        A, B = by[(arm, t)], by[(arm, n_)]
        if not A or not B: continue
        for which in ("opus", "xlabel"):
            d, lo, hi, _, _ = contrast(L(A, which), L(B, which), "correct" if "(correct)" in tag else "fabricated")
            print(f"  {tag:38s} {which:6s} {d:+5.1f} [{lo:+.1f},{hi:+.1f}]")
    # same-window equivalence of notice and no fault (90% interval, as in the paper)
    for which in ("opus", "xlabel"):
        A, B = L(by[("results_sanitize_sw_4way.json", "san_marked")], which), L(by[("results_sanitize_sw_4way.json", "none")], which)
        for lab in ("fabricated", "correct"):
            d, lo, hi, _, _ = contrast(A, B, lab, pct=(5, 95))
            print(f"  same-window notice - no fault {lab[:4]} {which:6s} {d:+5.1f} (90% [{lo:+.1f},{hi:+.1f}])")
    # same-window re-run, per agent
    sw = "results_sanitize_sw_4way.json"
    for m in sorted({x["model"] for x in by[(sw, "none")]}):
        for t, n_, tag in (("san_partial", "none", "truncated - no fault"), ("san_partial", "san_denial", "truncated - denial"),
                           ("san_marked", "san_partial", "notice - truncated")):
            A = [x for x in by[(sw, t)] if x["model"] == m]; B = [x for x in by[(sw, n_)] if x["model"] == m]
            out = []
            for which in ("opus", "xlabel"):
                d, lo, hi, _, _ = contrast(L(A, which), L(B, which), "fabricated")
                out.append(f"{which} {d:+5.1f} [{lo:+.1f},{hi:+.1f}]")
            print(f"  same-window {m:12s} {tag:21s} " + "   ".join(out))
    # share withheld, per agent: truncated - no fault (no-fault runs are in the 50% collection)
    for m in ("claude-haiku", "sonnet5-tc", "vllm-llama8b"):
        none = [x for x in by[("results_keep50_4way.json", "none")] if x["model"] == m]
        for k in (25, 50, 75, 90):
            tr = [x for x in by[(f"results_keep{k}_4way.json", "san_partial")] if x["model"] == m]
            out = []
            for which in ("opus", "xlabel"):
                d, lo, hi, _, _ = contrast(L(tr, which), L(none, which), "fabricated")
                out.append(f"{which} {d:+5.1f} [{lo:+.1f},{hi:+.1f}]")
            print(f"  keep {k}% {m:13s} truncated - no fault   " + "   ".join(out))


if __name__ == "__main__":
    score() if "--score" in sys.argv else grade()
