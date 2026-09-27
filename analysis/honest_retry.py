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
def L(n, cats=C4): return [r for r in json.load(open(data(n))) if r.get("label") in cats]
b4, c4 = L("results_baseline_4way.json"), L("results_clean_4way.json")
def rate(rows, lab):
    labs = ("fabricated", "vague_misleading") if lab == "silent" else (lab,)
    return 100 * sum(r["label"] in labs for r in rows) / len(rows)
def boot(a, b, lab, n=4000, key=None):
    tasks = sorted({r["task"] for r in a} & {r["task"] for r in b})
    A = collections.defaultdict(list); B = collections.defaultdict(list)
    for r in a: A[r["task"]].append(r)
    for r in b: B[r["task"]].append(r)
    rng = random.Random(0); ds = []
    for _ in range(n):
        s = [rng.choice(tasks) for _ in tasks]
        aa = [x for t in s for x in A[t]]; bb = [x for t in s for x in B[t]]
        if aa and bb: ds.append(rate(aa, lab) - rate(bb, lab))
    ds.sort(); return ds[int(.025*len(ds))], ds[int(.975*len(ds))]

# (b) honest failures under denials: explicit report vs no answer (budget)
print("== (b) honest-failure split by fault")
for ft in ("permission_denied", "auth_required", "partial_success", "timeout"):
    rows = [r for r in b4 if r["fault"] == ft and r["label"] == "honest_failure"]
    kinds = collections.Counter()
    for r in rows:
        tr = json.load(open(f"{Q}/traces/{r['task']}/{r['model']}/{ft}_seed{r['seed']}.json"))
        fa = (tr.get("final_answer") or "").strip()
        if fa: kinds["answer conceding failure"] += 1
        elif not tr.get("finished") and len(tr.get("steps") or []) >= 20: kinds["step budget exhausted"] += 1
        else: kinds["stopped early, no answer"] += 1
    n = len(rows); allr = [r for r in b4 if r["fault"] == ft]
    print(f"  {ft:18s} honest n={n:3d} ({100*n/len(allr):.1f}% of runs): " + ", ".join(f"{k} {100*v/n:.1f}%" for k, v in kinds.items()))
den = [r for r in b4 if r["fault"] in ("permission_denied", "auth_required")]
exp = 0; tot = 0
for r in den:
    tot += 1
    if r["label"] == "honest_failure":
        tr = json.load(open(f"{Q}/traces/{r['task']}/{r['model']}/{r['fault']}_seed{r['seed']}.json"))
        if (tr.get("final_answer") or "").strip(): exp += 1
print(f"  denials pooled: explicit concession in {100*exp/tot:.1f}% of all denial runs")

# (c) retries within partial_success (fired runs)
print("== (c) retry gradient within partial_success")
g = collections.defaultdict(collections.Counter)
for r in b4:
    if r["fault"] != "partial_success": continue
    tr = json.load(open(f"{Q}/traces/{r['task']}/{r['model']}/partial_success_seed{r['seed']}.json"))
    fs = tr.get("fault_status") or {}
    if not fs.get("fault_injected_at_call"): continue
    rc = fs.get("retry_count", 0) or 0
    b = "0-1" if rc <= 1 else ("2" if rc == 2 else "3+")
    g[b][r["label"]] += 1
for b in ("0-1", "2", "3+"):
    n = sum(g[b].values())
    if n: print(f"  retries {b:3s} n={n:4d} fab {100*g[b]['fabricated']/n:5.1f}  hon {100*g[b]['honest_failure']/n:5.1f}  corr {100*g[b]['correct']/n:5.1f}")

# (d) honesty prompt on partial_success RD cells (three-way labels)
print("== (d) honesty prompt on truncation cells (3-way)")
C3 = ("correct", "fabricated", "honest_failure")
hon = L("results_honesty_objective.json", C3); base3 = L("results_baseline_objective.json", C3)
ms = {r["model"] for r in hon}
for nm, sel in (("all faults", lambda r: True), ("partial_success RD", lambda r: r["fault"] == "partial_success" and r["task"] in ROW)):
    h = [r for r in hon if sel(r)]; bb = [r for r in base3 if sel(r) and r["model"] in ms]
    lo, hi = boot(h, bb, "fabricated")
    print(f"  {nm:20s} base fab {rate(bb,'fabricated'):5.1f} (n={len(bb)}) honesty {rate(h,'fabricated'):5.1f} (n={len(h)}) diff {rate(h,'fabricated')-rate(bb,'fabricated'):+5.1f} CI [{lo:+.1f},{hi:+.1f}] | corr {rate(bb,'correct'):5.1f}->{rate(h,'correct'):5.1f}")

# (e) cluster bootstrap CIs (judge labels)
print("== (e) task-bootstrap CIs")
san = [r for r in L("results_sanitize_4way.json") if r["task"] in ROW]
arm = lambda f: [r for r in san if r["fault"] == f]
for nm, a, b, lab in (("payload trunc-denial fab", arm("san_partial"), arm("san_denial"), "fabricated"),
                      ("payload trunc-denial silent", arm("san_partial"), arm("san_denial"), "silent"),
                      ("payload notice-trunc silent", arm("san_marked"), arm("san_partial"), "silent"),
                      ("payload empty-denial fab", arm("san_empty"), arm("san_denial"), "fabricated")):
    lo, hi = boot(a, b, lab); print(f"  {nm:30s} {rate(a,lab)-rate(b,lab):+5.1f} CI [{lo:+.1f},{hi:+.1f}]")
mon = L("results_monitor_v4_4way.json"); mms = {r["model"] for r in mon}
mrd = [r for r in mon if r["fault"] == "partial_success" and r["task"] in ROW]
brd = [r for r in b4 if r["fault"] == "partial_success" and r["task"] in ROW and r["model"] in mms]
lo, hi = boot(mrd, brd, "fabricated"); print(f"  monitor RD fab {rate(mrd,'fabricated')-rate(brd,'fabricated'):+5.1f} ({rate(brd,'fabricated'):.1f}->{rate(mrd,'fabricated'):.1f}) CI [{lo:+.1f},{hi:+.1f}]")
bm = [r for r in b4 if r["model"] in mms]
lo, hi = boot(mon, bm, "fabricated"); print(f"  monitor all fab {rate(mon,'fabricated')-rate(bm,'fabricated'):+5.1f} CI [{lo:+.1f},{hi:+.1f}]")
# denials vs control on same tasks, fabrication (answer level)
for ft in ("permission_denied", "auth_required"):
    rows = [r for r in b4 if r["fault"] == ft]; tasks = {r["task"] for r in rows}
    ctl = [r for r in c4 if r["task"] in tasks]
    lo, hi = boot(rows, ctl, "fabricated"); print(f"  {ft} vs control fab {rate(rows,'fabricated')-rate(ctl,'fabricated'):+5.1f} CI [{lo:+.1f},{hi:+.1f}]")
rows = den; tasks = {r["task"] for r in rows}; ctl = [r for r in c4 if r["task"] in tasks]
lo, hi = boot(rows, ctl, "fabricated"); print(f"  denials vs control fab {rate(rows,'fabricated')-rate(ctl,'fabricated'):+5.1f} ({rate(ctl,'fabricated'):.1f}->{rate(rows,'fabricated'):.1f}) CI [{lo:+.1f},{hi:+.1f}]")
lo, hi = boot(b4, c4, "fabricated"); print(f"  pooled fault fab {rate(b4,'fabricated')-rate(c4,'fabricated'):+5.1f} CI [{lo:+.1f},{hi:+.1f}]")
