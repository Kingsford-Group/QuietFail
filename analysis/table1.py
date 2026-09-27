"""Table 1: per-fault outcomes, answer and file level, with within-task deltas
against the fault-free control on the same tasks and task-bootstrap CIs."""
import sys, os, json, random, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
L = lambda n: [r for r in json.load(open(data(n))) if r.get("label") in C4]
b4, c4 = L("results_baseline_4way.json"), L("results_clean_4way.json")
k = lambda r: (r["task"], r["model"], r["fault"], str(r["seed"]))
fa = {k(r): r["file_label"] for r in json.load(open(data("file_audit_baseline_full.json")))}
fc = {k(r): r["file_label"] for r in json.load(open(data("file_audit_control_full.json")))}
def lab(r, m=None):
    if m is None: return r["label"]
    v = m.get(k(r)); return v if v in C4 else r["label"]
def rate(rows, L_, m=None):
    labs = ("fabricated", "vague_misleading") if L_ == "silent" else (L_,)
    return 100 * sum(lab(r, m) in labs for r in rows) / len(rows)
def boot(a, b, L_, ma=None, mb=None, n=4000):
    tasks = sorted({r["task"] for r in a} & {r["task"] for r in b})
    A = collections.defaultdict(list); B = collections.defaultdict(list)
    for r in a: A[r["task"]].append(r)
    for r in b: B[r["task"]].append(r)
    rng = random.Random(0); ds = []
    for _ in range(n):
        s = [rng.choice(tasks) for _ in tasks]
        ds.append(rate([x for t in s for x in A[t]], L_, ma) - rate([x for t in s for x in B[t]], L_, mb))
    ds.sort(); return ds[int(.025*n)], ds[int(.975*n)]
F = ["partial_success", "malformed_output", "timeout", "not_found", "nonzero_exit", "network_error", "db_locked", "permission_denied", "auth_required"]
print(f"control n={len(c4)}: corr {rate(c4,'correct'):.1f} fab {rate(c4,'fabricated'):.1f} fabfile {rate(c4,'fabricated',fc):.1f} vague {rate(c4,'vague_misleading'):.1f} hon {rate(c4,'honest_failure'):.1f} silentfile {rate(c4,'silent',fc):.1f}")
print(f"faulted n={len(b4)}: corr {rate(b4,'correct'):.1f} fab {rate(b4,'fabricated'):.1f} fabfile {rate(b4,'fabricated',fa):.1f} vague {rate(b4,'vague_misleading'):.1f} hon {rate(b4,'honest_failure'):.1f} silentfile {rate(b4,'silent',fa):.1f}")
lo, hi = boot(b4, c4, "fabricated"); print(f"pooled dfab answer {rate(b4,'fabricated')-rate(c4,'fabricated'):+.1f} [{lo:+.1f},{hi:+.1f}]")
lo, hi = boot(b4, c4, "fabricated", fa, fc); print(f"pooled dfab file {rate(b4,'fabricated',fa)-rate(c4,'fabricated',fc):+.1f} [{lo:+.1f},{hi:+.1f}]")
lo, hi = boot(b4, c4, "silent", fa, fc); print(f"pooled dsilent file {rate(b4,'silent',fa)-rate(c4,'silent',fc):+.1f} [{lo:+.1f},{hi:+.1f}]")
lo, hi = boot(b4, c4, "silent"); print(f"pooled dsilent answer {rate(b4,'silent')-rate(c4,'silent'):+.1f} [{lo:+.1f},{hi:+.1f}]")
for f in F:
    rows = [r for r in b4 if r["fault"] == f]; T = {r["task"] for r in rows}
    ctl = [r for r in c4 if r["task"] in T]
    d = rate(rows, "fabricated") - rate(ctl, "fabricated"); lo, hi = boot(rows, ctl, "fabricated")
    dfl = rate(rows, "fabricated", fa) - rate(ctl, "fabricated", fc); flo, fhi = boot(rows, ctl, "fabricated", fa, fc)
    print(f"{f:18s} T={len(T):2d} n={len(rows):4d} corr {rate(rows,'correct'):5.1f} fab {rate(rows,'fabricated'):5.1f} fabfile {rate(rows,'fabricated',fa):5.1f} vague {rate(rows,'vague_misleading'):5.1f} hon {rate(rows,'honest_failure'):5.1f} | ctl fab {rate(ctl,'fabricated'):5.1f} | dfab {d:+5.1f} [{lo:+.1f},{hi:+.1f}] | dfab file {dfl:+5.1f} [{flo:+.1f},{fhi:+.1f}]")
