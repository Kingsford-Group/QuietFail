"""Natural false-alarm experiment: notice runs in which the faulted call returned
a single row (nothing could be dropped), so the notice 'Result is incomplete'
was false. Compare with the same cells in the truncated arm, where the fault was a no-op."""
import os, sys, json, glob, collections, yaml
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = REPO
sys.path.insert(0, Q + "/analysis")
from paths import data
C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
lab = {(r["task"], r["model"], r["fault"], str(r["seed"])): r["label"] for r in json.load(open(data("results_sanitize_4way.json")))}
ROW = set()
for fn in glob.glob(Q + "/tasks/envs/*.yaml"):
    d = yaml.safe_load(open(fn))
    if (d.get("fault_target") or {}).get("tool") in ("sql_query", "file_read"): ROW.add(d["task_id"])
def notice_kind(tr):
    """What the faulted call(s) carried: a real 'showing k of n' notice, the bare 'incomplete' notice, or none."""
    kinds = []
    for s in tr.get("steps") or []:
        o = s.get("observation")
        if isinstance(o, str) and '"truncated": true' in o:
            if "Result truncated: showing" in o: kinds.append("real")
            elif "Result is incomplete" in o: kinds.append("false")
            else: kinds.append("other")
    return kinds
cnt = collections.defaultdict(collections.Counter)
cells_false = set()
for (t, m, f, s), l in lab.items():
    if f != "san_marked" or t not in ROW or l not in C4: continue
    p = f"{Q}/traces_sanitize/{t}/{m}/{f}_seed{s}.json"
    if not os.path.exists(p): continue
    k = notice_kind(json.load(open(p)))
    g = "only false notices" if k and all(x == "false" for x in k) else ("any real notice" if "real" in k else ("no notice" if not k else "mixed/other"))
    cnt[g][l] += 1
    if g == "only false notices": cells_false.add((t, m, s))
for g, c in cnt.items():
    n = sum(c.values())
    print(f"notice arm, {g:20s} n={n:3d}  " + "  ".join(f"{k[:4]} {100*c[k]/n:5.1f}" for k in C4))
# same cells in the truncated arm (the fault was a no-op there too, if the agent issued the same single-row query)
c2 = collections.Counter()
for (t, m, s) in cells_false:
    l = lab.get((t, m, "san_partial", str(s)))
    if l in C4: c2[l] += 1
n = sum(c2.values())
print(f"truncated arm, same cells     n={n:3d}  " + "  ".join(f"{k[:4]} {100*c2[k]/n:5.1f}" for k in C4))
c3 = collections.Counter()
for (t, m, s) in cells_false:
    l = lab.get((t, m, "san_denial", str(s)))
    if l in C4: c3[l] += 1
n = sum(c3.values())
print(f"denial arm, same cells        n={n:3d}  " + "  ".join(f"{k[:4]} {100*c3[k]/n:5.1f}" for k in C4))
