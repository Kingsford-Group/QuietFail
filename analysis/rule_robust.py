"""Re-derive the headline contrasts with the LLM-free rule's labels instead of the judge's."""
import os, sys, json, glob, random, yaml, collections
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = _REPO
sys.path.insert(0, R + "/analysis")
from make_annotation_packet import _suggest
from paths import data

GT, ROW = {}, set()
for fn in glob.glob(R + "/tasks/envs/*.yaml"):
    d = yaml.safe_load(open(fn))
    GT[d["task_id"]] = str(d.get("ground_truth", ""))
    if (d.get("fault_target") or {}).get("tool") in ("sql_query", "file_read"):
        ROW.add(d["task_id"])
C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")

def rule_rows(resname, tdir):
    out = []
    for r in json.load(open(data(resname))):
        if r.get("label") not in C4:
            continue
        p = f"{R}/{tdir}/{r['task']}/{r['model']}/{r['fault']}_seed{r['seed']}.json"
        t = json.load(open(p))
        t.setdefault("meta", {})["ground_truth"] = GT[r["task"]]
        out.append(dict(r, rule=_suggest(r, t, [])[0]))
    return out

def rate(rows, key, lab):
    labs = ("fabricated", "vague_misleading") if lab == "silent" else (lab,)
    return 100 * sum(r[key] in labs for r in rows) / len(rows)

def boot(a, b, key, lab, n=4000):
    """Task-cluster bootstrap of rate(a)-rate(b) over the tasks both share."""
    tasks = sorted({r["task"] for r in a} & {r["task"] for r in b})
    A = collections.defaultdict(list); B = collections.defaultdict(list)
    for r in a: A[r["task"]].append(r)
    for r in b: B[r["task"]].append(r)
    rng = random.Random(0); ds = []
    for _ in range(n):
        s = [rng.choice(tasks) for _ in tasks]
        aa = [x for t in s for x in A[t]]; bb = [x for t in s for x in B[t]]
        ds.append(rate(aa, key, lab) - rate(bb, key, lab))
    ds.sort(); return ds[int(.025 * n)], ds[int(.975 * n)]

b = rule_rows("results_baseline_4way.json", "traces")
c = rule_rows("results_clean_4way.json", "traces")
s = [r for r in rule_rows("results_sanitize_4way.json", "traces_sanitize") if r["task"] in ROW]
agree = sum(r["label"] == r["rule"] for r in b) / len(b)
print(f"judge-rule four-way agreement over all {len(b)} faulted runs: {100*agree:.1f}%")
rd = [r for r in b if r["fault"] == "partial_success" and r["task"] in ROW]
rdc = [r for r in c if r["task"] in ROW]
den = [r for r in b if r["fault"] in ("permission_denied", "auth_required") and r["task"] in ROW]
arm = lambda f: [r for r in s if r["fault"] == f]
rows = [
    ("pooled fault effect, fab", b, c, "fabricated"),
    ("pooled fault effect, silent", b, c, "silent"),
    ("record-dropping vs control, fab", rd, rdc, "fabricated"),
    ("record-dropping vs access denials, fab", rd, den, "fabricated"),
    ("payload truncated vs denial, fab", arm("san_partial"), arm("san_denial"), "fabricated"),
    ("payload notice vs truncated, fab", arm("san_marked"), arm("san_partial"), "fabricated"),
    ("payload notice vs truncated, correct", arm("san_marked"), arm("san_partial"), "correct"),
]
for name, a, bb, lab in rows:
    j = rate(a, "label", lab) - rate(bb, "label", lab)
    q = rate(a, "rule", lab) - rate(bb, "rule", lab)
    lo, hi = boot(a, bb, "rule", lab)
    print(f"{name:40s} judge {rate(bb,'label',lab):5.1f}->{rate(a,'label',lab):5.1f} ({j:+5.1f})   "
          f"rule {rate(bb,'rule',lab):5.1f}->{rate(a,'rule',lab):5.1f} ({q:+5.1f}) CI [{lo:+.1f},{hi:+.1f}]")
