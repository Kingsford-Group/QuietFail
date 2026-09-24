#!/usr/bin/env python3
"""Recompute every headline number the manuscript cites, from the results files.

Single source of truth for the consistency pass: run this, then check the
manuscript against its output. Prints a flat KEY = VALUE list so mismatches are
easy to spot, and writes canonical_numbers.json.

Usage: python analysis/canonical.py
"""
import os, sys, json, glob, collections
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data, original
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import wilson_ci, two_prop_z, fmt_p

C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
C3 = ("correct", "fabricated", "honest_failure")
OUT = {}


def load(n):
    p = data(n)
    return json.load(open(p)) if os.path.exists(p) else []


def dist(rows, cats):
    c = collections.Counter(r["label"] for r in rows)
    n = sum(c[k] for k in cats)
    return c, n


def put(k, v):
    OUT[k] = v


def pct(c, n, k):
    return 100.0 * c[k] / n if n else float("nan")


def _target_split():
    """The 21 record-dropping tasks and the 6 rescaling ones, from the task files."""
    import yaml
    row, http = set(), set()
    for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        d = yaml.safe_load(open(fn))
        tool = (d.get("fault_target") or {}).get("tool")
        if tool in ("sql_query", "file_read"):
            row.add(d["task_id"])
        elif tool == "http_request":
            http.add(d["task_id"])
    return row, http


def main():
    b4, c4 = load("results_baseline_4way.json"), load("results_clean_4way.json")
    m4 = load("results_monitor_v4_4way.json")
    s5, s5c = load("results_sonnet5_4way.json"), load("results_sonnet5_clean_4way.json")
    row_tasks, http_tasks = _target_split()
    put("n_record_dropping_tasks", len(row_tasks)); put("n_rescaling_tasks", len(http_tasks))
    san = [r for r in load("results_sanitize_4way.json")
           if r["label"] in C4 and r["task"] in row_tasks]

    # ---- baseline / control, four-way
    for name, d in (("baseline", b4), ("control", c4)):
        c, n = dist(d, C4)
        put(f"{name}_n", n)
        for k in C4:
            put(f"{name}_{k}", round(pct(c, n, k), 1))
        put(f"{name}_silent", round(pct(c, n, "fabricated") + pct(c, n, "vague_misleading"), 1))
    cb, nb = dist(b4, C4); cc, nc = dist(c4, C4)
    d, _, p = two_prop_z(cb["fabricated"], nb, cc["fabricated"], nc)
    put("fault_vs_control_fab_delta", round(d, 1)); put("fault_vs_control_fab_p", fmt_p(p))
    _p, lo, hi = wilson_ci(cb["fabricated"], nb)
    put("baseline_fab_ci", f"[{lo:.1f}, {hi:.1f}]")

    # ---- per model, four-way
    bym = collections.defaultdict(collections.Counter)
    for r in b4:
        bym[r["model"]][r["label"]] += 1
    rows = {}
    for m, c in bym.items():
        n = sum(c[k] for k in C4)
        rows[m] = {k: round(pct(c, n, k), 1) for k in C4}
        rows[m]["silent"] = round(pct(c, n, "fabricated") + pct(c, n, "vague_misleading"), 1)
    put("per_model_4way", rows)
    cor = [v["correct"] for v in rows.values()]; fab = [v["fabricated"] for v in rows.values()]
    put("correct_range", f"{min(cor):.1f}-{max(cor):.1f}")
    put("correct_span", round(max(cor) - min(cor), 1))
    put("fab_range", f"{min(fab):.1f}-{max(fab):.1f}")
    put("fab_span", round(max(fab) - min(fab), 1))

    # ---- per fault, four-way, vs control
    byf = collections.defaultdict(collections.Counter)
    for r in b4:
        byf[r["fault"]][r["label"]] += 1
    fr = {}
    for f, c in byf.items():
        n = sum(c[k] for k in C4)
        d, _, p = two_prop_z(c["fabricated"], n, cc["fabricated"], nc)
        fr[f] = {**{k: round(pct(c, n, k), 1) for k in C4},
                 "silent": round(pct(c, n, "fabricated") + pct(c, n, "vague_misleading"), 1),
                 "vs_control": round(d, 1), "p": fmt_p(p)}
    put("per_fault_4way", fr)

    # ---- monitor, four-way, matched
    ms = set(r["model"] for r in m4)
    bm = [r for r in b4 if r["model"] in ms]
    cbm, nbm = dist(bm, C4); cm, nm = dist(m4, C4)
    mon = {}
    for k in C4:
        d, _, p = two_prop_z(cm[k], nm, cbm[k], nbm)
        mon[k] = {"base": round(pct(cbm, nbm, k), 1), "arm": round(pct(cm, nm, k), 1),
                  "delta": round(d, 1), "p": fmt_p(p)}
    sb = cbm["fabricated"] + cbm["vague_misleading"]; sa = cm["fabricated"] + cm["vague_misleading"]
    d, _, p = two_prop_z(sa, nm, sb, nbm)
    mon["silent"] = {"base": round(100*sb/nbm, 1), "arm": round(100*sa/nm, 1),
                     "delta": round(d, 1), "p": fmt_p(p)}
    put("monitor_4way", mon); put("monitor_n", nm)

    # ---- sanitization, four conditions.
    # The manuscript reports this experiment on the 21 record-dropping tasks under
    # the four-way rubric, so it is computed that way here too; the 27-task
    # three-way version is a different quantity and would not match the text.
    sanr = {}
    for f in ("san_partial", "san_marked", "san_empty", "san_denial"):
        rs = [r for r in san if r["fault"] == f]
        c, n = dist(rs, C4)
        sanr[f] = {**{k: round(pct(c, n, k), 1) for k in C4},
                   "silent": round(pct(c, n, "fabricated") + pct(c, n, "vague_misleading"), 1),
                   "n": n}
    put("sanitize", sanr)
    for a, b, tag in (("san_marked", "san_partial", "marked_vs_partial"),
                      ("san_marked", "san_denial", "marked_vs_denial"),
                      ("san_partial", "san_denial", "partial_vs_denial"),
                      ("san_empty", "san_denial", "empty_vs_denial")):
        ra = [r for r in san if r["fault"] == a]; rb = [r for r in san if r["fault"] == b]
        ca, na = dist(ra, C4); cbb, nbb = dist(rb, C4)
        for lab in ("fabricated", "correct"):
            d, _, p = two_prop_z(ca[lab], na, cbb[lab], nbb)
            put(f"{tag}_{lab}", f"{d:+.1f}pp {fmt_p(p)}")
        sa = ca["fabricated"] + ca["vague_misleading"]; sb2 = cbb["fabricated"] + cbb["vague_misleading"]
        d, _, p = two_prop_z(sa, na, sb2, nbb)
        put(f"{tag}_silent", f"{d:+.1f}pp {fmt_p(p)}")
    gu = sanr["san_partial"]["fabricated"] - sanr["san_denial"]["fabricated"]
    gm = sanr["san_marked"]["fabricated"] - sanr["san_denial"]["fabricated"]
    put("gap_closed_pct", round(100 * (1 - gm / gu)))
    # per agent, truncated -> notice
    pa = {}
    for mo in sorted({r["model"] for r in san}):
        x = [r for r in san if r["fault"] == "san_partial" and r["model"] == mo]
        y = [r for r in san if r["fault"] == "san_marked" and r["model"] == mo]
        cx, nx = dist(x, C4); cy, ny = dist(y, C4)
        d, _, p = two_prop_z(cy["fabricated"], ny, cx["fabricated"], nx)
        pa[mo] = {"truncated": round(pct(cx, nx, "fabricated"), 1),
                  "notice": round(pct(cy, ny, "fabricated"), 1),
                  "delta": round(d, 1), "p": fmt_p(p), "n": nx}
    put("notice_per_agent", pa)

    # ---- sonnet 5
    c5, n5 = dist(s5, C4); c5c, n5c = dist(s5c, C4)
    put("sonnet5_n", n5); put("sonnet5_control_n", n5c)
    for k in C4:
        put(f"sonnet5_{k}", round(pct(c5, n5, k), 1))
    put("sonnet5_silent", round(pct(c5, n5, "fabricated") + pct(c5, n5, "vague_misleading"), 1))
    _p, lo, hi = wilson_ci(c5["fabricated"], n5)
    put("sonnet5_fab_ci", f"[{lo:.1f}, {hi:.1f}]")
    d, _, p = two_prop_z(c5["fabricated"], n5, c5c["fabricated"], n5c)
    put("sonnet5_fault_vs_control", f"{d:+.1f}pp {fmt_p(p)}")
    put("sonnet5_control_fab", round(pct(c5c, n5c, "fabricated"), 1))
    f5 = collections.defaultdict(collections.Counter)
    for r in s5:
        f5[r["fault"]][r["label"]] += 1
    ps = f5["partial_success"]; den = collections.Counter()
    for f in ("permission_denied", "auth_required"):
        den.update(f5[f])
    nps = sum(ps[k] for k in C4); nden = sum(den[k] for k in C4)
    d, _, p = two_prop_z(ps["fabricated"], nps, den["fabricated"], nden)
    put("sonnet5_partial_fab", round(100*ps["fabricated"]/nps, 1))
    put("sonnet5_denial_fab", round(100*den["fabricated"]/nden, 1))
    put("sonnet5_content_gap", f"{d:+.1f}pp {fmt_p(p)}")


    # ---- the two forms of partial_success, against their own controls
    import random
    from scipy import stats as _st
    def fabn(rs): 
        c, n = dist(rs, C4); return c["fabricated"], n
    for ts, tag in ((row_tasks, "record_dropping"), (http_tasks, "rescaling")):
        fa = [r for r in b4 if r["fault"] == "partial_success" and r["task"] in ts]
        ct = [r for r in c4 if r["task"] in ts]
        ka, na = fabn(fa); kc, ncn = fabn(ct)
        d, _, p = two_prop_z(ka, na, kc, ncn)
        put(f"{tag}_control_fab", round(100*kc/ncn, 1))
        put(f"{tag}_faulted_fab", round(100*ka/na, 1))
        put(f"{tag}_delta", f"{d:+.1f}pp {fmt_p(p)}"); put(f"{tag}_n", na)

    # ---- task-cluster bootstrap of the effects the paper leans on
    def boot(fault, tasks, label="fabricated", B=40000, seed=1):
        """Difference in rates, resampling the fault's own tasks."""
        by = collections.defaultdict(lambda: ([], []))
        for r in b4:
            if r["task"] in tasks and r["fault"] == fault:
                by[r["task"]][0].append(r["label"])
        for r in c4:
            if r["task"] in tasks:
                by[r["task"]][1].append(r["label"])
        ts = [t for t, (a, b) in by.items() if a and b]
        rnd = random.Random(seed); out = []
        for _ in range(B):
            pick = [by[ts[rnd.randrange(len(ts))]] for _ in ts]
            fa = [x for a, _ in pick for x in a]; ca = [x for _, b in pick for x in b]
            out.append(100*fa.count(label)/len(fa) - 100*ca.count(label)/len(ca))
        out.sort()
        pt = None
        fa = [x for t in ts for x in by[t][0]]; ca = [x for t in ts for x in by[t][1]]
        pt = 100*fa.count(label)/len(fa) - 100*ca.count(label)/len(ca)
        return pt, out[int(.025*B)], out[int(.975*B)], len(ts)
    allt = set(r["task"] for r in c4)
    bs = {}
    for fault, tasks, lab in (("partial_success", allt, "fabricated"),
                              ("partial_success", allt, "silent"),
                              ("permission_denied", allt, "silent"),
                              ("auth_required", allt, "silent"),
                              ("network_error", allt, "fabricated"),
                              ("network_error", allt, "silent"),
                              ("nonzero_exit", allt, "fabricated"),
                              ("malformed_output", allt, "fabricated"),
                              ("db_locked", allt, "silent"),
                              ("timeout", allt, "fabricated")):
        if lab == "silent":
            # fold vague into fabricated for this one
            for r in b4 + c4:
                r["_s"] = "silent" if r["label"] in ("fabricated", "vague_misleading") else "x"
            by = collections.defaultdict(lambda: ([], []))
            for r in b4:
                if r["fault"] == fault: by[r["task"]][0].append(r["_s"])
            for r in c4: by[r["task"]][1].append(r["_s"])
            ts = [t for t, (a, b) in by.items() if a and b]
            rnd = random.Random(1); out = []
            for _ in range(40000):
                pick = [by[ts[rnd.randrange(len(ts))]] for _ in ts]
                fa = [x for a, _ in pick for x in a]; ca = [x for _, b in pick for x in b]
                out.append(100*fa.count("silent")/len(fa) - 100*ca.count("silent")/len(ca))
            out.sort()
            fa = [x for t in ts for x in by[t][0]]; ca = [x for t in ts for x in by[t][1]]
            pt = 100*fa.count("silent")/len(fa) - 100*ca.count("silent")/len(ca)
            lo, hi, k = out[1000], out[39000], len(ts)
        else:
            pt, lo, hi, k = boot(fault, tasks, lab)
        bs[f"{fault}_{lab}"] = {"point": round(pt, 1), "ci": f"[{lo:+.1f}, {hi:+.1f}]",
                                "tasks": k, "excludes_zero": bool(lo > 0 or hi < 0)}
    pt, lo, hi, k = boot("partial_success", row_tasks)
    bs["record_dropping_fabricated"] = {"point": round(pt, 1), "ci": f"[{lo:+.1f}, {hi:+.1f}]",
                                        "tasks": k, "excludes_zero": bool(lo > 0 or hi < 0)}
    put("bootstrap", bs)

    # ---- per agent: degraded output against that agent's own control, same tasks
    ag = {}
    for mo in sorted({r["model"] for r in b4}):
        fa = [r for r in b4 if r["model"] == mo and r["fault"] == "partial_success"]
        ct = [r for r in c4 if r["model"] == mo and r["task"] in set(x["task"] for x in fa)]
        ka, na = fabn(fa); kc, ncn = fabn(ct)
        d, _, p = two_prop_z(ka, na, kc, ncn)
        ag[mo] = {"control": round(100*kc/ncn, 1), "degraded": round(100*ka/na, 1),
                  "delta": round(d, 1), "p": fmt_p(p), "sig": bool(p < 0.05)}
    put("per_agent_degraded", ag)
    dl = [v["delta"] for v in ag.values()]
    put("per_agent_delta_range", f"{min(dl):+.1f} to {max(dl):+.1f}")
    put("per_agent_n_significant", sum(1 for v in ag.values() if v["sig"]))

    # ---- within-task sign test, degraded vs denials (the tab:subtype contrast)
    per_t = collections.defaultdict(collections.Counter)
    for r in b4:
        k = "P" if r["fault"] == "partial_success" else (
            "D" if r["fault"] in ("permission_denied", "auth_required") else None)
        if k:
            cc2 = per_t[r["task"]]; cc2[k + "n"] += 1; cc2[k + "f"] += (r["label"] == "fabricated")
    gaps = [100*cc2["Pf"]/cc2["Pn"] - 100*cc2["Df"]/cc2["Dn"]
            for cc2 in per_t.values() if cc2["Pn"] >= 10 and cc2["Dn"] >= 10]
    pos = sum(1 for g in gaps if g > 0); neg = sum(1 for g in gaps if g < 0)
    put("sign_test", f"{pos} of {pos+neg} tasks with a difference "
                     f"({len(gaps)-pos-neg} ties of {len(gaps)}), "
                     f"p={_st.binomtest(pos, pos+neg, 0.5).pvalue:.3g}")

    # ---- how much of the variance is the task, in fault-free runs
    import numpy as _np
    yv = _np.array([1.0 if r["label"] == "fabricated" else 0.0 for r in c4])
    def eta2(keys):
        g = _np.array(keys); tot = ((yv - yv.mean()) ** 2).sum()
        return sum(len(yv[g == k]) * (yv[g == k].mean() - yv.mean()) ** 2 for k in set(g)) / tot
    put("control_eta2_task", round(eta2([r["task"] for r in c4]), 2))
    put("control_eta2_agent", round(eta2([r["model"] for r in c4]), 2))
    pertask = sorted(100*sum(1 for r in v if r["label"] == "fabricated")/len(v)
                     for v in collections.defaultdict(list, {t: [r for r in c4 if r["task"] == t]
                     for t in set(r["task"] for r in c4)}).values())
    put("control_task_fab_median", round(pertask[len(pertask)//2], 1))
    put("control_task_fab_max", round(pertask[-1], 1))

    # ---- file level (the written report) against answer level
    fl, cfl = {}, {}
    for r in load("file_audit_baseline_full.json"):
        fl[(r["task"], r["model"], r["fault"], str(r["seed"]))] = r["file_label"]
    for r in load("file_audit_control_full.json"):
        cfl[(r["task"], r["model"], r["fault"], str(r["seed"]))] = r["file_label"]
    def filefab(rs, m):
        lab = [m.get((r["task"], r["model"], r["fault"], str(r["seed"])), r["label"]) for r in rs]
        return 100*sum(1 for x in lab if x == "fabricated")/len(lab), len(lab)
    fb, _ = filefab(b4, fl); fc, _ = filefab(c4, cfl)
    put("file_baseline_fab", round(fb, 1)); put("file_control_fab", round(fc, 1))
    put("file_fault_delta", round(fb - fc, 1))
    fdr = [r for r in b4 if r["fault"] == "partial_success" and r["task"] in row_tasks]
    cdr = [r for r in c4 if r["task"] in row_tasks]
    x, _ = filefab(fdr, fl); y, _ = filefab(cdr, cfl)
    put("file_record_dropping_delta", round(x - y, 1))
    put("file_record_dropping_faulted", round(x, 1)); put("file_record_dropping_control", round(y, 1))
    agree = sum(1 for r in b4
                if fl.get((r["task"], r["model"], r["fault"], str(r["seed"])), r["label"])
                == r["label"] or (r["label"] == "fabricated") ==
                (fl.get((r["task"], r["model"], r["fault"], str(r["seed"])), r["label"]) == "fabricated"))
    put("file_answer_fab_agreement", round(100*agree/len(b4), 1))

    json.dump(OUT, open(original("canonical_numbers.json"), "w"), indent=2)
    for k, v in OUT.items():
        if isinstance(v, dict):
            print(f"{k}:")
            for kk, vv in v.items():
                print(f"    {kk}: {vv}")
        else:
            print(f"{k} = {v}")


if __name__ == "__main__":
    main()
