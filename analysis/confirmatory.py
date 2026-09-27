"""Confirmatory family: four pre-declared headline contrasts, each tested with a
task-level sign-flip permutation test on within-task differences in the rate of
confident wrong answers (FABRICATED), Holm-corrected across the family."""
import os, sys, json, glob, collections
import numpy as np, yaml
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = RR = _REPO
sys.path.insert(0, Q + "/analysis")
from paths import data
C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
ROW = set()
for fn in glob.glob(Q + "/tasks/envs/*.yaml"):
    d = yaml.safe_load(open(fn))
    if (d.get("fault_target") or {}).get("tool") in ("sql_query", "file_read"): ROW.add(d["task_id"])
def L(path): return [r for r in json.load(open(path)) if r.get("label") in C4 and r["task"] in ROW]
b4, c4 = L(data("results_baseline_4way.json")), L(data("results_clean_4way.json"))
san = L(data("results_sanitize_4way.json"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load as load_new   # new arms: valid traces, full-text labels for long answers
tc8 = [r for r in load_new("results_tc8_4way.json", "traces_tc") if r["task"] in ROW]
def per_task(rows):
    k = collections.Counter(); n = collections.Counter()
    for r in rows: n[r["task"]] += 1; k[r["task"]] += r["label"] == "fabricated"
    return {t: k[t] / n[t] for t in n}
def signflip(a, b, B=200000, seed=0):
    pa, pb = per_task(a), per_task(b); T = sorted(set(pa) & set(pb))
    d = np.array([pa[t] - pb[t] for t in T]); obs = d.mean()
    rng = np.random.default_rng(seed); s = rng.choice([-1, 1], size=(B, len(T)))
    null = (s * d).mean(1)
    return 100 * obs, (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (B + 1), len(T)
fam = [
    ("H1 silent truncation vs fault-free (main grid, 7 agents)", [r for r in b4 if r["fault"] == "partial_success"], c4),
    ("H2 truncated vs denial (payload, 6 agents)", [r for r in san if r["fault"] == "san_partial"], [r for r in san if r["fault"] == "san_denial"]),
    ("H3 notice vs truncated (payload, 6 agents)", [r for r in san if r["fault"] == "san_marked"], [r for r in san if r["fault"] == "san_partial"]),
    ("H4 truncated vs fault-free (Sonnet 5 native, 8 seeds)", [r for r in tc8 if r["fault"] == "san_partial"], [r for r in tc8 if r["fault"] == "none"]),
]
res = [(name, *signflip(a, b)) for name, a, b in fam]
order = sorted(range(len(res)), key=lambda i: res[i][2]); m = len(res); adj = [None] * m; running = 0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (m - rank) * res[i][2])); adj[i] = running
for (name, eff, p, nt), pa in zip(res, adj):
    print(f"{name:58s} mean within-task diff {eff:+5.1f}pp over {nt} tasks  p={p:.2g}  Holm p={pa:.2g}")

def stratified(a, b, B=100000, seed=0):
    """Permute condition labels within task x agent strata (a CMH-style exact test):
    conditions on task and agent heterogeneity, treats seeds within a cell as exchangeable."""
    strata = collections.defaultdict(lambda: [[], []])
    for r in a: strata[(r["task"], r["model"])][0].append(r["label"] == "fabricated")
    for r in b: strata[(r["task"], r["model"])][1].append(r["label"] == "fabricated")
    cells = [(np.array(x + y, float), len(x)) for x, y in strata.values() if x and y]
    na = sum(n for _, n in cells); nb = sum(len(v) - n for v, n in cells)
    def stat(perms=None):
        sa = 0.0; sb = 0.0
        for v, n in cells:
            sa += v[:n].sum(); sb += v[n:].sum()
        return sa / na - sb / nb
    obs = stat()
    rng = np.random.default_rng(seed); cnt = 0
    for _ in range(B // 10):
        sa = 0.0; sb = 0.0
        for v, n in cells:
            p = rng.permutation(len(v)); sa += v[p[:n]].sum(); sb += v[p[n:]].sum()
        cnt += abs(sa / na - sb / nb) >= abs(obs) - 1e-12
    return 100 * obs, (cnt + 1) / (B // 10 + 1)
print()
res2 = [(name, *stratified(a, b)) for name, a, b in fam]
order = sorted(range(len(res2)), key=lambda i: res2[i][2]); adj2 = [None] * m; running = 0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (m - rank) * res2[i][2])); adj2[i] = running
for (name, eff, p), pa in zip(res2, adj2):
    print(f"{name:58s} stratified permutation (task x agent): diff {eff:+5.1f}pp  p={p:.2g}  Holm p={pa:.2g}")
