"""Did the truncation remove data the answer needs? Fault-bite rates and
effects conditional on an actual drop.

A truncation fault fires on the first call that matches the task's target (a
tool plus an argument substring) and its byte-identical repeats. What it cuts
depends on that call:
  file_read targets   half the lines of the file: always a drop (every target
                      file has more than one line);
  sql_query targets   half the rows of the result, which removes data only when
                      the query is a data query returning two or more rows. A
                      one-row aggregate cannot be cut, and a schema query
                      (PRAGMA, sqlite_master) that matches the target loses
                      schema rows, not data; the agent's later data queries,
                      with other arguments, then run normally.
The fired query is replayed against an in-memory copy of the task's database.

Usage: python fault_bite.py
"""
import os, sys, json, glob, sqlite3, collections
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load as load_new, rate, contrast, ROW, FILE, RR

Q = os.environ.get("QUIETFAIL", _REPO)
sys.path.insert(0, os.path.join(Q, "analysis"))
from paths import data  # noqa: E402

C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
SPEC = {}
for fn in glob.glob(os.path.join(RR, "tasks", "envs", "*.yaml")):
    d = yaml.safe_load(open(fn)); SPEC[d["task_id"]] = d
_DB = {}


def db(task, name):
    k = (task, os.path.basename(name))
    if k not in _DB:
        conn = sqlite3.connect(":memory:")
        for spec in SPEC[task].get("databases", []):
            if os.path.basename(spec["name"]) != k[1]:
                continue
            for table in spec.get("tables", []):
                conn.execute(table["schema"])
                for row in table.get("rows", []):
                    conn.execute(f"INSERT INTO {table['name']} VALUES ({', '.join('?' * len(row))})", row)
        _DB[k] = conn
    return _DB[k]


def fired(t):
    k = (t.get("fault_status") or {}).get("fault_injected_at_call")
    calls = [s for s in t.get("steps") or [] if s.get("action")]
    return calls[k - 1] if k and k <= len(calls) else None


def bite(r, trace_path):
    """'data' (rows or lines removed), 'aggregate' (one-row result), 'schema'
    (a schema query matched), 'none' (the fault never fired) or 'unknown'."""
    t = json.load(open(trace_path))
    if not (t.get("fault_status") or {}).get("fault_injected"):
        return "none"
    s = fired(t)
    if s is None:
        return "unknown"
    if r["task"] in FILE:
        return "data"
    ai = s.get("action_input") or {}
    q = str(ai.get("query", ""))
    if s.get("action") != "sql_query":
        return "unknown"
    if "pragma" in q.lower() or "sqlite_master" in q.lower() or "sqlite_schema" in q.lower():
        return "schema"
    try:
        n = len(db(r["task"], str(ai.get("database", ""))).execute(q).fetchall())
    except Exception:
        return "unknown"
    return "data" if n >= 2 else "aggregate"


def old(res, tdir, faults):
    out = []
    for r in json.load(open(data(res))):
        if r.get("label") in C4 and r["fault"] in faults and r["task"] in ROW:
            p = os.path.join(Q, tdir, r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json")
            if os.path.exists(p):
                out.append(dict(r, path=p))
    return out


def new(res, tdir, faults):
    return [dict(r, path=os.path.join(RR, tdir, r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json"))
            for r in load_new(res, tdir) if r["fault"] in faults and r["task"] in ROW]


POOL = {"claude-haiku", "sonnet5-tc", "vllm-llama8b"}   # the three head-to-head agents collected together
ARMS = [
    ("main grid (7 agents)", old("results_baseline_4way.json", "traces", {"partial_success"}), old("results_clean_4way.json", "traces", {"none"})),
    ("payload (6 agents)", old("results_sanitize_4way.json", "traces_sanitize", {"san_partial"}), None),
    ("head-to-head", [r for r in new("results_h2h_4way.json", "traces_h2h", {"san_partial"}) if r["model"] in POOL],
     [r for r in new("results_h2h_4way.json", "traces_h2h", {"none"}) if r["model"] in POOL]),
    ("Sonnet 5 native, 8 seeds", new("results_tc8_4way.json", "traces_tc", {"san_partial"}), new("results_tc8_4way.json", "traces_tc", {"none"})),
    ("Opus 5 native, 3 seeds", new("results_opus5_4way.json", "traces_opus5", {"san_partial"}), new("results_opus5_4way.json", "traces_opus5", {"none"})),
]
SQL = ROW - FILE
for name, T, Z in ARMS:
    for r in T:
        r["bite"] = bite(r, r["path"])
    c = collections.Counter(r["bite"] for r in T)
    sq = [r for r in T if r["task"] in SQL]
    cs = collections.Counter(r["bite"] for r in sq)
    print(f"\n== {name}: {len(T)} truncated runs; bite {dict(c)}; SQL targets {dict(cs)}")
    print(f"   data removed in {100*c['data']/len(T):.1f}% of runs ({100*cs['data']/max(1,len(sq)):.1f}% on SQL targets)")
    byag = collections.defaultdict(collections.Counter)
    for r in T: byag[r["model"]][r["bite"]] += 1
    print("   by agent: " + "; ".join(f"{m} {100*v['data']/sum(v.values()):.0f}%" for m, v in sorted(byag.items())))
    D = [r for r in T if r["bite"] == "data"]; N = [r for r in T if r["bite"] != "data"]
    print(f"   fabricated: data removed {rate(D, 'fabricated'):.1f}% (n={len(D)}), nothing removed {rate(N, 'fabricated'):.1f}% (n={len(N)})")
    if Z:
        d, lo, hi, na, nb = contrast(T, Z, "fabricated")
        d2, lo2, hi2, na2, nb2 = contrast(D, Z, "fabricated")
        print(f"   truncated - no fault: all runs {d:+.1f} [{lo:+.1f},{hi:+.1f}] (n={na},{nb}); data-removed runs {d2:+.1f} [{lo2:+.1f},{hi2:+.1f}] (n={na2},{nb2})")
        dc, loc, hic, _, _ = contrast(D, Z, "correct")
        print(f"   correct, data-removed runs - no fault: {dc:+.1f} [{loc:+.1f},{hic:+.1f}]")
    pt = collections.defaultdict(lambda: [0, 0])
    for r in D:
        pt[r["task"]][0] += r["label"] == "fabricated"; pt[r["task"]][1] += 1
    print("   fabricated per task among data-removed runs: " + ", ".join(f"{t[5:]}:{k}/{n}" for t, (k, n) in sorted(pt.items()) if k))

# LaTeX table for app:robust
OUTDIR = os.environ.get("OUTDIR")
if OUTDIR:
    rows = []
    for name, T, Z in ARMS:
        D = [r for r in T if r["bite"] == "data"]
        sq = [r for r in T if r["task"] in SQL]
        cs = collections.Counter(r["bite"] for r in sq)
        if Z:
            d2, lo2, hi2, _, _ = contrast(D, Z, "fabricated")
            eff = f"${d2:+.1f}$ [${lo2:+.1f}$, ${hi2:+.1f}$]"
            d, lo, hi, _, _ = contrast(T, Z, "fabricated")
            itt = f"${d:+.1f}$"
        else:
            eff, itt = "--", "--"
        N = [r for r in T if r["bite"] != "data"]
        rows.append(f"{name.replace(' native', '').replace(', 8 seeds', ' (8 seeds)').replace(', 3 seeds', ' (3 seeds)')} & {len(T)} & {100*len(D)/len(T):.1f} & {100*cs['data']/max(1,len(sq)):.1f} & {100*cs['schema']/max(1,len(sq)):.1f} & "
                    f"{rate(D, 'fabricated'):.1f} & {rate(N, 'fabricated'):.1f} & {itt} & {eff} \\\\")
    tab = r"""\begin{table}[h]
\centering\scriptsize
\setlength{\tabcolsep}{2.5pt}
\caption{Did the truncation remove data? Truncated runs on the 21 record-dropping targets, classified by replaying the call the fault fired on against the task's data (\texttt{analysis/fault\_bite.py}). \emph{rem.}: rows or lines were removed; on SQL targets the fault otherwise fired on a schema query (\emph{schema}), a one-row aggregate, or never. \emph{fab.} columns are confident wrong answers among runs with and without a drop; $\Delta$: truncated minus no fault over all runs and over runs with a drop, with a task bootstrap.}
\label{tab:bite}
\begin{tabular}{lcccccccc}
\toprule
\textbf{Arm} & $n$ & \textbf{rem.} & \textbf{SQL rem.} & \textbf{SQL schema} & \textbf{fab.\ rem.} & \textbf{fab.\ not} & \textbf{$\Delta$ all} & \textbf{$\Delta$ rem.\ [95\% CI]} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(OUTDIR, "tab_bite.tex"), "w").write(tab)
    print(tab)
