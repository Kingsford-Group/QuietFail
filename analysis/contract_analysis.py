"""The completeness contract under persistent truncation (traces_contract): the
shell is disabled and every call that touches the fault target is degraded, on
the 21 record-dropping tasks. Conditions: no fault, silent truncation, flag and
counts (san_marked), and flag, counts and a working cursor (san_cursor)."""
import os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load, rate, contrast, ROW, FILE, RR, table

C = load("results_contract_4way.json", "traces_contract")
SQL = ROW - FILE
def cursor_use(r):
    t = json.load(open(os.path.join(RR, "traces_contract", r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json")))
    calls = [st for st in t.get("steps") or [] if "cursor-" in json.dumps(st.get("action_input") or {})]
    return len(calls)
AG = sorted({r["model"] for r in C})
for m in AG + [None]:
    rows = [r for r in C if m is None or r["model"] == m]
    tag = m or "POOLED"
    conds = collections.OrderedDict((f, [r for r in rows if r["fault"] == f and r["task"] in ROW]) for f in ("none", "san_partial", "san_marked", "san_cursor"))
    table(conds, f"== {tag}: persistent truncation, 21 record-dropping tasks")
    def show(name, a, b, lab):
        d, lo, hi, na, nb = contrast(a, b, lab)
        print(f"  {name:30s} {lab[:8]:8s} {rate(a, lab):5.1f} vs {rate(b, lab):5.1f} = {d:+5.1f} [{lo:+.1f},{hi:+.1f}]")
    T, N, K, Z = conds["san_partial"], conds["san_marked"], conds["san_cursor"], conds["none"]
    for lab in ("fabricated", "correct", "honest_failure"):
        show("truncated - no fault", T, Z, lab)
        show("notice - truncated", N, T, lab)
        show("cursor - notice", K, N, lab)
        show("cursor - no fault", K, Z, lab)
    used = [cursor_use(r) for r in K]
    print(f"  cursor runs that used the cursor: {sum(u > 0 for u in used)}/{len(K)}; correct among users "
          f"{100*sum(r['label']=='correct' for r, u in zip(K, used) if u)/max(1,sum(u>0 for u in used)):.1f}%")
    for sub, T_ in (("file", FILE), ("sql", SQL)):
        cc = {f: [r for r in rows if r["fault"] == f and r["task"] in T_] for f in ("none", "san_partial", "san_marked", "san_cursor")}
        print(f"  {sub:4s}: " + "  ".join(f"{f}: fab {rate(v,'fabricated'):4.1f} corr {rate(v,'correct'):4.1f} hon {rate(v,'honest_failure'):4.1f}" for f, v in cc.items() if v))

# persistent truncation + the verify-completeness system prompt (traces_contract_warn)
W = load("results_contract_warn_4way.json", "traces_contract_warn")
if W:
    print("\n== persistent truncation + verify-completeness prompt")
    for m in sorted({r["model"] for r in W}):
        wm = [r for r in W if r["model"] == m and r["task"] in ROW]
        cm = [r for r in C if r["model"] == m and r["task"] in ROW]
        T = [r for r in cm if r["fault"] == "san_partial"]; N = [r for r in cm if r["fault"] == "san_marked"]
        table(collections.OrderedDict([("truncated", T), ("truncated + prompt", wm), ("notice", N)]), f"-- {m}")
        for lab in ("fabricated", "correct", "honest_failure"):
            d, lo, hi, na, nb = contrast(wm, T, lab)
            print(f"  prompt - truncated   {lab[:10]:10s} {rate(wm, lab):5.1f} vs {rate(T, lab):5.1f} = {d:+5.1f} [{lo:+.1f},{hi:+.1f}]")
        d, lo, hi, na, nb = contrast(wm, N, "fabricated")
        print(f"  prompt - notice      fabricated {d:+5.1f} [{lo:+.1f},{hi:+.1f}]")
