"""Headline contrasts with the judge's full-text labels substituted for the
runs whose answers it originally saw cut at 320 characters."""
import os, sys, json, glob, yaml
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = _REPO; sys.path.insert(0, Q + "/analysis")
from paths import data
C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
ROW = set()
for fn in glob.glob(Q + "/tasks/envs/*.yaml"):
    d = yaml.safe_load(open(fn))
    if (d.get("fault_target") or {}).get("tool") in ("sql_query", "file_read"): ROW.add(d["task_id"])
ft = {(r["arm"], r["task"], r["model"], r["fault"], r["seed"]): r["new"] for r in json.load(open(sys.argv[1])) if r["new"] in C4}
# Ground-truth corrections for tasks 27 and 28 (app:gtfix), applied on top of the full-text
# labels, which were judged against the published targets (judge_fulltext_gt.py).
_pg = os.path.join(Q, "results", "judge_fulltext_gt.json")
if os.path.exists(_pg):
    for r in json.load(open(_pg)):
        ft[(r["arm"], r["task"], r["model"], r["fault"], r["seed"])] = r["new"]
def L(res, full):
    out = []
    for r in json.load(open(data(res))):
        if r.get("label") not in C4: continue
        k = (res, r["task"], r["model"], r["fault"], str(r["seed"]))
        out.append(dict(r, label=ft.get(k, r["label"]) if full else r["label"]))
    return out
def rate(rows, lab):
    labs = ("fabricated", "vague_misleading") if lab == "silent" else (lab,)
    return 100 * sum(r["label"] in labs for r in rows) / len(rows)
for full in (False, True):
    b, c, s = L("results_baseline_4way.json", full), L("results_clean_4way.json", full), L("results_sanitize_4way.json", full)
    rd = [r for r in b if r["fault"] == "partial_success" and r["task"] in ROW]; rdc = [r for r in c if r["task"] in ROW]
    den = [r for r in b if r["fault"] in ("permission_denied", "auth_required")]
    s = [r for r in s if r["task"] in ROW]; A = lambda f: [r for r in s if r["fault"] == f]
    tag = "full text" if full else "as published"
    print(f"{tag:13s} pooled fab {rate(c,'fabricated'):4.1f}->{rate(b,'fabricated'):4.1f} ({rate(b,'fabricated')-rate(c,'fabricated'):+.1f}) | vague ctl {rate(c,'vague_misleading'):4.1f} | "
          f"RD trunc {rate(rdc,'fabricated'):4.1f}->{rate(rd,'fabricated'):4.1f} ({rate(rd,'fabricated')-rate(rdc,'fabricated'):+.1f}) | denials fab {rate(den,'fabricated'):4.1f} | "
          f"payload trunc {rate(A('san_partial'),'fabricated'):4.1f} notice {rate(A('san_marked'),'fabricated'):4.1f} ({rate(A('san_marked'),'fabricated')-rate(A('san_partial'),'fabricated'):+.1f}) denial {rate(A('san_denial'),'fabricated'):4.1f} "
          f"| corr trunc {rate(A('san_partial'),'correct'):4.1f} notice {rate(A('san_marked'),'correct'):4.1f}")
