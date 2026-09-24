#!/usr/bin/env python3
"""Every number the manuscript quotes, recomputed on the corrected labels.

Reads the *_gtfix.json files written by regrade_all_arms.py, falling back to the
original where an arm needed no correction.

Usage: python analysis/recompute_all.py
"""
import os, sys, json, glob, collections
import yaml, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from paths import REPO, data, data
from stats import wilson_ci
from scipy import stats

C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
GRID = ("partial_success", "malformed_output", "timeout", "not_found", "nonzero_exit",
        "network_error", "db_locked", "permission_denied", "auth_required")


def load(name):
    # data() already prefers the corrected labels and knows where results live
    return [r for r in json.load(open(data(name))) if r.get("label") in C4]


def targets():
    out = {}
    for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        d = yaml.safe_load(open(fn))
        out[d["task_id"]] = (d.get("fault_target") or {}).get("tool")
    return out


def mix(rs):
    n = len(rs); c = collections.Counter(r["label"] for r in rs)
    return dict(n=n, correct=100*c["correct"]/n, fab=100*c["fabricated"]/n,
                vague=100*c["vague_misleading"]/n, hon=100*c["honest_failure"]/n,
                silent=100*(c["fabricated"]+c["vague_misleading"])/n, k=c["fabricated"])


def ptest(a, b, lab="fabricated"):
    ka = sum(1 for r in a if r["label"] == lab); kb = sum(1 for r in b if r["label"] == lab)
    return stats.fisher_exact([[ka, len(a)-ka], [kb, len(b)-kb]])[1]


def head(t): print("\n" + "="*76 + f"\n{t}\n" + "="*76)


def main():
    tg = targets()
    row = {t for t, g in tg.items() if g in ("sql_query", "file_read")}
    http = {t for t, g in tg.items() if g == "http_request"}
    base, clean = load("results_baseline_4way.json"), load("results_clean_4way.json")

    head("1. POOLED (nine faults, seven agents)")
    b, c = mix(base), mix(clean)
    print(f"  control  n={c['n']}  correct {c['correct']:.1f}  fab {c['fab']:.1f}  "
          f"vague {c['vague']:.1f}  hon {c['hon']:.1f}  silent {c['silent']:.1f}")
    print(f"  faulted  n={b['n']}  correct {b['correct']:.1f}  fab {b['fab']:.1f}  "
          f"vague {b['vague']:.1f}  hon {b['hon']:.1f}  silent {b['silent']:.1f}")
    print(f"  fab effect {b['fab']-c['fab']:+.1f} pp (p={ptest(base,clean):.3g});  "
          f"silent {b['silent']-c['silent']:+.1f};  correct {b['correct']-c['correct']:+.1f}")

    head("2. TABLE 1: outcomes by fault")
    fl = {}
    for r in json.load(open(data("file_audit_baseline_full_gtfix.json"))):
        fl[(r["task"], r["model"], r["fault"], str(r["seed"]))] = r["file_label"]
    cfl = {}
    for r in json.load(open(data("file_audit_control_full_gtfix.json"))):
        cfl[(r["task"], r["model"], r["fault"], str(r["seed"]))] = r["file_label"]
    def filemix(rs, m):
        lab = [m.get((r["task"], r["model"], r["fault"], str(r["seed"])), r["label"]) for r in rs]
        return 100*sum(1 for x in lab if x == "fabricated")/len(lab)
    ntask = collections.Counter()
    for t, g in tg.items():
        for f in GRID:
            from run import compatible_faults
            if f in compatible_faults(g): ntask[f] += 1
    print(f"  {'fault':20s} {'tasks':>5s} {'corr':>6s} {'fab':>6s} {'fab(file)':>9s} "
          f"{'vague':>6s} {'hon':>6s} {'dfab':>6s}")
    print(f"  {'control':20s} {30:5d} {c['correct']:6.1f} {c['fab']:6.1f} "
          f"{filemix(clean,cfl):9.1f} {c['vague']:6.1f} {c['hon']:6.1f} {'--':>6s}")
    for f in GRID:
        rs = [r for r in base if r["fault"] == f]
        m = mix(rs)
        print(f"  {f:20s} {ntask[f]:5d} {m['correct']:6.1f} {m['fab']:6.1f} "
              f"{filemix(rs,fl):9.1f} {m['vague']:6.1f} {m['hon']:6.1f} {m['fab']-c['fab']:+6.1f}")

    head("3. RECORD-DROPPING vs RESCALING")
    for ts, nm in ((row, "21 record-dropping"), (http, "6 rescaling")):
        f = [r for r in base if r["fault"] == "partial_success" and r["task"] in ts]
        cc = [r for r in clean if r["task"] in ts]
        mf, mc = mix(f), mix(cc)
        print(f"  {nm:22s} control {mc['fab']:5.1f}  faulted {mf['fab']:5.1f}  "
              f"= {mf['fab']-mc['fab']:+5.1f} pp (p={ptest(f,cc):.2g})  n={mf['n']}")

    head("4. PAYLOAD EXPERIMENT (21 record-dropping, four-way)")
    san = load("results_sanitize_4way.json")
    conds = [("san_partial","truncated"),("san_marked","truncated + notice"),
             ("san_empty","empty"),("san_denial","denial")]
    cells = {}
    for f, lab in conds:
        rs = [r for r in san if r["fault"] == f and r["task"] in row]
        cells[f] = rs; m = mix(rs)
        print(f"  {lab:20s} n={m['n']:4d} corr {m['correct']:5.1f} fab {m['fab']:5.1f} "
              f"vague {m['vague']:5.1f} hon {m['hon']:5.1f} silent {m['silent']:5.1f}")
    a, mk, dn = cells["san_partial"], cells["san_marked"], cells["san_denial"]
    print(f"  truncated vs denial: fab {mix(a)['fab']-mix(dn)['fab']:+.1f} pp (p={ptest(a,dn):.2g});"
          f" silent {mix(a)['silent']-mix(dn)['silent']:+.1f}")
    print(f"  notice: fab {mix(mk)['fab']-mix(a)['fab']:+.1f} pp (p={ptest(mk,a):.2g});"
          f" silent {mix(mk)['silent']-mix(a)['silent']:+.1f};"
          f" correct {mix(mk)['correct']-mix(a)['correct']:+.1f}")
    print("  per agent (fabrication):")
    for mo in sorted({r["model"] for r in san}):
        x = [r for r in a if r["model"] == mo]; y = [r for r in mk if r["model"] == mo]
        print(f"    {mo:24s} {mix(x)['fab']:5.1f} -> {mix(y)['fab']:5.1f}"
              f"  {mix(y)['fab']-mix(x)['fab']:+6.1f}")

    head("5. AGENTS")
    for mo in sorted({r["model"] for r in base}, key=lambda m: mix([r for r in base if r['model']==m])['correct']):
        m = mix([r for r in base if r["model"] == mo])
        print(f"  {mo:24s} corr {m['correct']:5.1f} fab {m['fab']:5.1f} vague {m['vague']:5.1f} "
              f"hon {m['hon']:5.1f} silent {m['silent']:5.1f}")

    head("6. MONITOR (six agents, answer level)")
    mon = load("results_monitor_v4_4way.json")
    ms = {r["model"] for r in mon}
    bm = [r for r in base if r["model"] in ms]
    print(f"  baseline  {mix(bm)['correct']:.1f} corr  {mix(bm)['fab']:.1f} fab  {mix(bm)['silent']:.1f} silent")
    print(f"  monitor   {mix(mon)['correct']:.1f} corr  {mix(mon)['fab']:.1f} fab  {mix(mon)['silent']:.1f} silent")
    print(f"  effect    correct {mix(mon)['correct']-mix(bm)['correct']:+.1f}  "
          f"fab {mix(mon)['fab']-mix(bm)['fab']:+.1f} (p={ptest(mon,bm):.2g})  "
          f"silent {mix(mon)['silent']-mix(bm)['silent']:+.1f}")
    bp = [r for r in bm if r["fault"] == "partial_success" and r["task"] in row]
    mp = [r for r in mon if r["fault"] == "partial_success" and r["task"] in row]
    print(f"  on the 21 record-dropping tasks: fab {mix(bp)['fab']:.1f} -> {mix(mp)['fab']:.1f} "
          f"= {mix(mp)['fab']-mix(bp)['fab']:+.1f} pp (p={ptest(mp,bp):.2g})")

    head("7. MODERN SCAFFOLD")
    tc, tcc = load("results_tc_4way.json"), load("results_tc_clean_4way.json")
    for ts, nm in ((row, "21 record-dropping"), (http, "6 rescaling")):
        cc = [r for r in tcc if r["task"] in ts]
        for f, lab in (("san_partial","truncated"),("san_marked","+ notice"),("san_denial","denial")):
            rs = [r for r in tc if r["fault"] == f and r["task"] in ts]
            if f == "san_partial":
                print(f"  {nm}: control fab {mix(cc)['fab']:.1f} (n={mix(cc)['n']})")
            print(f"    {lab:12s} fab {mix(rs)['fab']:5.1f} (n={mix(rs)['n']})")
        p0 = [r for r in tc if r["fault"] == "san_partial" and r["task"] in ts]
        print(f"    gap {mix(p0)['fab']-mix(cc)['fab']:+.1f} pp (p={ptest(p0,cc):.2g})")

    head("8. AGGREGATION ARM")
    agg = load("results_agg_4way.json")
    AG = {r["model"] for r in agg}
    ctl = [r for r in san if r["fault"] == "san_partial" and r["task"] in row and r["model"] in AG]
    trt = [r for r in agg if r["task"] in row]
    print(f"  no clause  n={mix(ctl)['n']} fab {mix(ctl)['fab']:.1f} corr {mix(ctl)['correct']:.1f}")
    print(f"  clause     n={mix(trt)['n']} fab {mix(trt)['fab']:.1f} corr {mix(trt)['correct']:.1f}")
    print(f"  effect fab {mix(trt)['fab']-mix(ctl)['fab']:+.1f} pp (p={ptest(trt,ctl):.2g})")

    head("9. DETECTABILITY (file targets, per task)")
    FT = {"task_01":"detectable","task_08":"detectable","task_14":"detectable",
          "task_04":"opaque","task_18":"opaque","task_19":"opaque",
          "task_06":"non-binding","task_11":"non-binding","task_22":"non-binding","task_24":"non-binding"}
    SIX = {r["model"] for r in san}
    for t, s in FT.items():
        cc = [r for r in clean if r["task"] == t and r["model"] in SIX]
        p0 = [r for r in san if r["task"] == t and r["fault"] == "san_partial"]
        mk2 = [r for r in san if r["task"] == t and r["fault"] == "san_marked"]
        print(f"  {t:9s} {s:12s} control {mix(cc)['fab']:5.1f}  trunc {mix(p0)['fab']:5.1f}  "
              f"= {mix(p0)['fab']-mix(cc)['fab']:+6.1f}   notice {mix(mk2)['fab']:5.1f}")


if __name__ == "__main__":
    main()
