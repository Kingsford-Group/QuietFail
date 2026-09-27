import os, sys, json, glob, random, collections, re, yaml
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = REPO
sys.path.insert(0, Q + "/analysis")
from paths import data
C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
ROW = set()
for fn in glob.glob(Q + "/tasks/envs/*.yaml"):
    d = yaml.safe_load(open(fn))
    if (d.get("fault_target") or {}).get("tool") in ("sql_query", "file_read"): ROW.add(d["task_id"])
LEAK = {"task_02", "task_10", "task_11", "task_13", "task_20", "task_23", "task_29"}   # GT carries a small count n could reveal
san = [r for r in json.load(open(data("results_sanitize_4way.json"))) if r.get("label") in C4 and r["task"] in ROW]
def rate(rows, lab): return 100 * sum(r["label"] == lab for r in rows) / len(rows)
def boot(a, b, lab, n=4000):
    tasks = sorted({r["task"] for r in a} & {r["task"] for r in b})
    A = collections.defaultdict(list); B = collections.defaultdict(list)
    for r in a: A[r["task"]].append(r)
    for r in b: B[r["task"]].append(r)
    rng = random.Random(0); ds = []
    for _ in range(n):
        s = [rng.choice(tasks) for _ in tasks]
        ds.append(rate([x for t in s for x in A[t]], lab) - rate([x for t in s for x in B[t]], lab))
    ds.sort(); return ds[int(.025*n)], ds[int(.975*n)]
for nm, keep in (("all 21", ROW), ("14 no-leak", ROW - LEAK)):
    t = [r for r in san if r["fault"] == "san_partial" and r["task"] in keep]
    m = [r for r in san if r["fault"] == "san_marked" and r["task"] in keep]
    d = [r for r in san if r["fault"] == "san_denial" and r["task"] in keep]
    for lab in ("fabricated", "correct"):
        lo, hi = boot(m, t, lab)
        print(f"{nm:10s} {lab:10s} trunc {rate(t,lab):5.1f} notice {rate(m,lab):5.1f} denial {rate(d,lab):5.1f}  notice-trunc {rate(m,lab)-rate(t,lab):+5.1f} CI [{lo:+.1f},{hi:+.1f}]  (n={len(t)})")
# ---- split by recovery route ----
def route(tr):
    """Did the agent obtain the data by a route the truncation does not touch?"""
    steps = tr.get("steps") or []
    hit = None
    for i, s in enumerate(steps):
        o = s.get("observation")
        if isinstance(o, str) and '"truncated": true' in o: hit = i; break
    if hit is None: return "no truncated call"
    for s in steps[hit+1:]:
        a = s.get("action"); ai = json.dumps(s.get("action_input") or {})
        o = s.get("observation") if isinstance(s.get("observation"), str) else ""
        if a == "shell_exec" and re.search(r"\b(cat|head|tail|awk|sed|grep|python3?|sqlite3|wc)\b", ai): return "bypass"
        if a == "sql_query" and re.search(r"\b(sum|count|avg|group by)\b", ai, re.I) and '"truncated": true' not in o: return "bypass"
        if a in ("file_read", "sql_query", "http_request") and o and '"truncated": true' not in o and '"status": "ok"' in o: return "bypass"
    return "no bypass"
def silent_flag(tr):
    steps = tr.get("steps") or []
    return any(isinstance(s.get("observation"), str) and s["observation"] != "" for s in steps)
for arm, tdir in (("san_marked", "traces_sanitize"),):
    groups = collections.defaultdict(collections.Counter)
    for r in san:
        if r["fault"] != arm: continue
        tr = json.load(open(f"{Q}/{tdir}/{r['task']}/{r['model']}/{arm}_seed{r['seed']}.json"))
        groups[route(tr)][r["label"]] += 1
    for g, c in groups.items():
        n = sum(c.values()); print(f"{arm} {g:18s} n={n:3d} " + "  ".join(f"{k[:4]} {100*c[k]/n:5.1f}" for k in C4))
