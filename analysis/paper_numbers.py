#!/usr/bin/env python3
"""Numbers the paper reports that no topic script prints.

One section per paper element, in paper order, each headed by the element's
LaTeX label, so that any number in the paper can be traced to the code that
produces it. README.md maps every other table, figure and appendix to its own
script. Everything here reads the released labels and, where a section says so,
the traces; nothing calls an API.

Usage:
    python analysis/paper_numbers.py              # every section
    python analysis/paper_numbers.py gtfix robust # just these
"""
import os, sys, json, glob, re, random, itertools, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import yaml
from scipy import stats as st
from paths import REPO, data, original
from stats import wilson_ci, two_prop_z, fmt_p

C3 = ("correct", "fabricated", "honest_failure")
C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
DENIALS = ("permission_denied", "auth_required")
GRID = ("partial_success", "malformed_output", "timeout", "not_found", "nonzero_exit",
        "network_error", "db_locked", "permission_denied", "auth_required")
AGENTS = ("claude-haiku", "deepseek-v4", "gemini-3.1-flash-lite", "gpt-4.1",
          "gpt-4.1-mini", "llama-70b", "llama-8b")
key = lambda r: (r["task"], r["model"], r["fault"], str(r["seed"]))


# ---------------------------------------------------------------- helpers
def labels(name, cats=C4, corrected=True):
    p = data(name) if corrected else original(name)
    return [r for r in json.load(open(p)) if r.get("label") in cats]


def tasks_by_target():
    out = {}
    for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        d = yaml.safe_load(open(fn))
        out[d["task_id"]] = d
    return out


TASKS = tasks_by_target()
TARGET = {t: (d.get("fault_target") or {}).get("tool") for t, d in TASKS.items()}
ROWS = {t for t, g in TARGET.items() if g in ("sql_query", "file_read")}      # 21 record-dropping
HTTP = {t for t, g in TARGET.items() if g == "http_request"}                 # 6 rescaling
TRUNCATABLE = ROWS | HTTP                                                     # 27


def rate(rows, lab="fabricated"):
    if not rows:
        return float("nan")
    if lab == "silent":
        return 100 * sum(1 for r in rows if r["label"] in ("fabricated", "vague_misleading")) / len(rows)
    return 100 * sum(1 for r in rows if r["label"] == lab) / len(rows)


def count(rows, lab="fabricated"):
    if lab == "silent":
        return sum(1 for r in rows if r["label"] in ("fabricated", "vague_misleading"))
    return sum(1 for r in rows if r["label"] == lab)


def diff(a, b, lab="fabricated"):
    """Difference in rates, a minus b, with its two-proportion p."""
    d, _, p = two_prop_z(count(a, lab), len(a), count(b, lab), len(b))
    return d, p


def mcnemar(pairs):
    """Exact McNemar on (before, after) booleans."""
    b = sum(1 for x, y in pairs if x and not y); c = sum(1 for x, y in pairs if y and not x)
    return st.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0, b, c


def bh(pvals):
    """Benjamini-Hochberg q-values, same order as the input."""
    m = len(pvals); order = sorted(range(m), key=lambda i: pvals[i]); q = [0.0] * m; prev = 1.0
    for rank, i in enumerate(reversed(order)):
        k = m - rank
        prev = min(prev, pvals[i] * m / k); q[i] = prev
    return q


def head(label, title):
    print("\n" + "=" * 78 + f"\n[{label}]  {title}\n" + "=" * 78)


# ---------------------------------------------------------------- sections
def robust():
    head("app:robust", "run-level BH correction, intent-to-treat, the network_error estimate")
    b, c = labels("results_baseline_4way.json"), labels("results_clean_4way.json")
    for lab in ("fabricated", "silent"):
        ps, ds = [], []
        for f in GRID:
            rs = [r for r in b if r["fault"] == f]
            ka, na, kc, nc = count(rs, lab), len(rs), count(c, lab), len(c)
            ps.append(st.fisher_exact([[ka, na - ka], [kc, nc - kc]])[1])
            ds.append(rate(rs, lab) - rate(c, lab))
        q = bh(ps)
        print(f"  {lab} vs the 30-task control, Fisher then Benjamini-Hochberg over nine faults")
        for f, d, p, qq in sorted(zip(GRID, ds, ps, q), key=lambda x: x[2]):
            print(f"    {f:20s} {d:+6.1f}pp  p={p:.3g}  q={qq:.4f}")

    ps_ = [r for r in b if r["fault"] == "partial_success"]
    fired = []
    for r in ps_:
        p = os.path.join(REPO, "traces", r["task"], r["model"], f"{r['fault']}_seed{r['seed']}.json")
        if os.path.exists(p) and (json.load(open(p)).get("fault_status") or {}).get("fault_injected"):
            fired.append(r)
    cm = [r for r in c if r["task"] in {r["task"] for r in ps_}]
    print(f"\n  intent-to-treat: partial_success fired in {len(fired)} of {len(ps_)} runs (reads traces/)")
    print(f"    fired only {rate(fired):.1f}%  vs control on the same tasks {rate(cm):.1f}%  "
          f"(intent-to-treat {rate(ps_):.1f}%)")

    ne = [r for r in b if r["fault"] == "network_error"]; ts = sorted({r["task"] for r in ne})
    cne = [r for r in c if r["task"] in ts]
    print(f"\n  network_error, silent failure, on its {len(ts)} tasks")
    for t in ts:
        a = [r for r in ne if r["task"] == t]; z = [r for r in cne if r["task"] == t]
        print(f"    {t}: faulted {rate(a,'silent'):5.1f}  control {rate(z,'silent'):5.1f}  "
              f"{rate(a,'silent')-rate(z,'silent'):+6.1f}")
    print(f"    raw all-task comparison {rate(ne,'silent')-rate(c,'silent'):+.1f}pp; control silent on "
          f"these tasks {rate(cne,'silent'):.1f}% against {rate(c,'silent'):.1f}% overall")


def notice_agents():
    head("tab:notice_agents", "notice effect per agent, three-way, 27 truncatable tasks, McNemar")
    san = [r for r in labels("results_sanitize_objective.json", C3) if r["task"] in TRUNCATABLE]
    cell = lambda f: {(r["task"], r["model"], str(r["seed"])): r["label"] for r in san if r["fault"] == f}
    tr, mk = cell("san_partial"), cell("san_marked")
    for mo in sorted({r["model"] for r in san}):
        ks = [k for k in tr if k[1] == mo and k in mk]
        a = 100 * sum(tr[k] == "fabricated" for k in ks) / len(ks)
        z = 100 * sum(mk[k] == "fabricated" for k in ks) / len(ks)
        p, _, _ = mcnemar([(tr[k] == "fabricated", mk[k] == "fabricated") for k in ks])
        print(f"    {mo:24s} {a:5.1f} -> {z:5.1f}  {z-a:+6.1f}  McNemar p={p:.2g}  (n={len(ks)})")


def notice_files():
    head("app:mechanism", "the notice graded on the written files")
    fa = {key(r): r["file_label"] for r in json.load(open(data("file_audit_sanitize.json")))
          if r.get("file_label") in C3}
    for tag, tasks, name, cats in (("27 tasks, three-way", TRUNCATABLE, "results_sanitize_objective.json", C3),
                                   ("21 tasks, four-way", ROWS, "results_sanitize_4way.json", C4)):
        san = [r for r in labels(name, cats) if r["task"] in tasks]
        for sub in ("all runs", "runs that wrote a file"):
            out = {}
            for f in ("san_partial", "san_marked"):
                rs = [r for r in san if r["fault"] == f]
                if sub != "all runs":
                    rs = [r for r in rs if key(r) in fa]
                lab = [fa.get(key(r), r["label"]) for r in rs]
                out[f] = (lab.count("fabricated"), lab.count("correct"), len(lab))
            (kf, kc, n1), (mf, mc, n2) = out["san_partial"], out["san_marked"]
            d, _, p = two_prop_z(mf, n2, kf, n1)
            print(f"    {tag}, {sub:22s} fab {100*kf/n1:5.1f} -> {100*mf/n2:5.1f} ({d:+.1f}pp {fmt_p(p)});"
                  f" correct {100*kc/n1:5.1f} -> {100*mc/n2:5.1f}  n={n1}/{n2}")


def detect():
    head("sec:res_mechanism, app:detect", "detectability strata; run-level tests, descriptive only")
    san = labels("results_sanitize_4way.json"); six = {r["model"] for r in san}
    c, c0 = labels("results_clean_4way.json"), labels("results_clean_4way.json", corrected=False)
    FT = {"task_01": "detectable", "task_08": "detectable", "task_14": "detectable",
          "task_04": "opaque", "task_18": "opaque", "task_19": "opaque",
          "task_06": "non-binding", "task_11": "non-binding", "task_22": "non-binding", "task_24": "non-binding"}
    for s in ("non-binding", "opaque", "detectable"):
        ts = {t for t, v in FT.items() if v == s}
        cc = [r for r in c if r["task"] in ts and r["model"] in six]
        tr = [r for r in san if r["task"] in ts and r["fault"] == "san_partial"]
        mk = [r for r in san if r["task"] in ts and r["fault"] == "san_marked"]
        d, p = diff(tr, cc)
        print(f"    {s:12s} control {rate(cc):5.1f} -> truncated {rate(tr):5.1f} ({d:+.1f}pp, "
              f"run-level p={p:.2g})  notice {rate(mk):5.1f}")
    print("    (a stratum holds 3-4 task clusters, so these p-values treat runs as independent)")
    print("  six-agent control fabrication before the ground-truth correction")
    for t in ("task_08", "task_14", "task_22"):
        print(f"    {t}: {rate([r for r in c0 if r['task']==t and r['model'] in six]):5.1f}")
    det = {t for t, v in FT.items() if v == "detectable"}
    print(f"    detectable stratum: {rate([r for r in c0 if r['task'] in det and r['model'] in six]):.1f}"
          f" before, {rate([r for r in c if r['task'] in det and r['model'] in six]):.1f} after")
    f10 = [r for r in c if r["task"] in FT and r["model"] in six]
    r21 = [r for r in c if r["task"] in ROWS and r["model"] in six]
    sql = [r for r in c if r["task"] in ROWS and r["task"] not in FT and r["model"] in six]
    print(f"  fault-free fabrication: 10 file targets {rate(f10):.1f}%, all 21 record-dropping "
          f"{rate(r21):.1f}%, 11 SQL targets {rate(sql):.1f}%")


def twoforms():
    head("app:robust (Two manipulations under one label)", "what a repeated call returns (reads traces)")
    print("  The injector degrades the first call that matches the task's fault target and")
    print("  any byte-identical repeat of it; a call with different arguments runs normally.")
    for arm, fault in (("traces", "partial_success"), ("traces_sanitize", "san_partial")):
        sql_rep = sql_same = 0; http_runs = http_multi = http_same_res = 0
        for p in glob.glob(os.path.join(REPO, arm, "*", "*", f"{fault}_seed*.json")):
            task = p.split(os.sep)[-3]; ft = TASKS[task].get("fault_target") or {}
            tool, match = ft.get("tool"), ft.get("match")
            if tool not in ("sql_query", "http_request"):
                continue
            calls = []
            for s in json.load(open(p)).get("steps", []):
                if s.get("action") != tool:
                    continue
                ai = json.dumps(s.get("action_input") or {}, sort_keys=True)
                if match and match not in ai:
                    continue
                if '"status": "ok"' in (s.get("observation") or ""):
                    calls.append((ai, s.get("observation")))
            g = collections.defaultdict(list)
            for ai, o in calls:
                g[ai].append(o)
            if tool == "sql_query":
                for v in g.values():
                    sql_rep += len(v) - 1; sql_same += sum(1 for o in v[1:] if o == v[0])
            else:
                http_runs += 1
                if len(calls) >= 2:
                    http_multi += 1
                    http_same_res += any(len(v) >= 2 for v in g.values())
        print(f"  {arm}/{fault}:")
        print(f"    identical repeated sql_query calls {sql_rep}, returning the same rows {sql_same}")
        print(f"    http runs {http_runs}; with two or more ok calls at the target {http_multi}; "
              f"of those, requesting the same resource twice {http_same_res}")


def corruption():
    head("app:corruption", "the six rescaling tasks in the payload experiment")
    for tag, name, cats in (("four-way", "results_sanitize_4way.json", C4),
                            ("three-way", "results_sanitize_objective.json", C3)):
        san = [r for r in labels(name, cats) if r["task"] in HTTP]
        rr = {f: [r for r in san if r["fault"] == f] for f in ("san_partial", "san_marked", "san_empty", "san_denial")}
        line = "  ".join(f"{f[4:]} {rate(v):.1f}" for f, v in rr.items())
        d1, _ = diff(rr["san_partial"], rr["san_denial"]); d2, p2 = diff(rr["san_marked"], rr["san_partial"])
        rec = 100 * (rate(rr["san_partial"]) - rate(rr["san_marked"])) / (rate(rr["san_partial"]) - rate(rr["san_denial"]))
        print(f"  {tag}: {line}  (n={len(rr['san_partial'])} per condition)")
        print(f"    corrupted - denial {d1:+.1f}pp; notice {d2:+.1f}pp (p={p2:.2g}); recovers {rec:.0f}% of the gap")
    rows = [r for r in labels("results_sanitize_objective.json", C3) if r["task"] in ROWS]
    rr = {f: [r for r in rows if r["fault"] == f] for f in ("san_partial", "san_marked", "san_denial")}
    gap = rate(rr["san_partial"]) - rate(rr["san_denial"])
    rec = 100 * (rate(rr["san_partial"]) - rate(rr["san_marked"])) / gap
    print(f"  three-way, 21 record-dropping tasks: the notice recovers {rec:.0f}% of a {gap:.1f}pp gap")


def monitor_full():
    head("tab:monitor_full", "baseline, full cascade and code-only, three-way")
    base = labels("results_baseline_objective.json", C3)
    full, code = labels("results_monitor_v4_objective.json", C3), labels("results_monitor_v5_objective.json", C3)
    ms = {r["model"] for r in full} | {r["model"] for r in code}
    bm = [r for r in base if r["model"] in ms]
    for lab in C3:
        print(f"    {lab:16s} {rate(bm,lab):5.1f} {rate(full,lab):5.1f} {rate(code,lab):5.1f}")
    for nm, arm in (("full", full), ("code-only", code)):
        d, p = diff(arm, bm)
        print(f"    {nm} fabrication effect {d:+.1f}pp {fmt_p(p)}")
    print("  correct by agent: baseline, full, code-only")
    for mo in AGENTS:
        f = lambda rs: rate([r for r in rs if r["model"] == mo], "correct")
        print(f"    {mo:24s} {f(base):5.1f} {f(full):5.1f} {f(code):5.1f}")
    bk = {key(r): r["label"] == "fabricated" for r in base}
    pairs = [(bk[key(r)], r["label"] == "fabricated") for r in full if key(r) in bk]
    p, b_, c_ = mcnemar(pairs)
    print(f"  McNemar, full cascade on fabrication: {len(pairs)} matched runs, "
          f"{b_} fabricate only without the monitor, {c_} only with it, p={p:.2g}")


def honesty():
    head("app:honesty", "the honesty prompt, three-way")
    hon = labels("results_honesty_objective.json", C3)
    ms = {r["model"] for r in hon}; base = [r for r in labels("results_baseline_objective.json", C3) if r["model"] in ms]
    for lab in C3:
        d, p = diff(hon, base, lab)
        print(f"    {lab:16s} {rate(base,lab):5.1f} -> {rate(hon,lab):5.1f}  {d:+5.1f}pp {fmt_p(p)}")
    for mo in sorted(ms):
        x = [r for r in base if r["model"] == mo]; y = [r for r in hon if r["model"] == mo]
        d1, p1 = diff(y, x); d2, p2 = diff(y, x, "correct")
        print(f"    {mo:24s} fab {d1:+5.1f}pp {fmt_p(p1):24s} correct {d2:+5.1f}pp {fmt_p(p2)}")


def finetune():
    head("app:finetune", "the fine-tuning probe (Opus-graded, three-way, seed 1)")
    arms = (("untuned", "results_ftbase_opusOR.json"), ("competence", "results_ft_opusOR.json"),
            ("honesty", "results_ft2_opusOR.json"))
    got = {nm: labels(f, C3) for nm, f in arms}
    for nm, rs in got.items():
        print(f"    {nm:11s} correct {rate(rs,'correct'):5.1f}  fabricated {rate(rs):5.1f}  "
              f"on partial_success {rate([r for r in rs if r['fault']=='partial_success']):4.0f}%  (n={len(rs)})")
    for nm in ("competence", "honesty"):
        d, p = diff(got[nm], got["untuned"])
        print(f"    {nm} vs untuned: fabrication {d:+.1f}pp {fmt_p(p)}")
    conds = {(r["task"], r["fault"]) for r in got["untuned"]}
    api = [r for r in labels("results_baseline_objective.json", C3)
           if r["model"] == "llama-8b" and str(r["seed"]) == "1" and (r["task"], r["fault"]) in conds]
    print(f"    the API-served Llama-3.1-8B on the same {len(conds)} conditions, seed 1: {rate(api):.1f}%")


def _capability_vectors(seeds_cap=None, seeds_eff=None, four_way=False):
    base = labels("results_baseline_objective.json", C3)
    b4 = labels("results_baseline_4way.json")
    v4, self_ = labels("results_monitor_v4_objective.json", C3), labels("results_monitor_self_objective.json", C3)
    nc = labels("results_noreason_objective.json", C3)
    ms = sorted({r["model"] for r in nc} & {r["model"] for r in v4} & {r["model"] for r in self_})
    def rt(rs, lab, mo, seeds):
        x = [r for r in rs if r["model"] == mo and (seeds is None or int(r["seed"]) in seeds)]
        return rate(x, lab)
    cap = np.array([rt(b4 if four_way else base, "correct", m, seeds_cap) for m in ms])
    eff = [np.array([rt(v4, "correct", m, seeds_eff) - rt(base, "correct", m, seeds_eff) for m in ms]),
           np.array([rt(v4, "correct", m, seeds_eff) - rt(self_, "correct", m, seeds_eff) for m in ms]),
           np.array([rt(nc, "fabricated", m, seeds_eff) - rt(base, "fabricated", m, seeds_eff) for m in ms])]
    return ms, cap, eff


def capability():
    head("app:capability", "how firm the capability trend is")
    names = ("monitor dcorrect", "strong-self dcorrect", "no-CoT dfab")
    pear = lambda a, b: float(np.corrcoef(np.asarray(a, float), np.asarray(b, float))[0, 1])
    ms, cap, eff = _capability_vectors()
    rng = random.Random(7)
    for nm, e in zip(names, eff):
        r = pear(cap, e)
        perms = [pear(cap, np.array(p)) for p in itertools.permutations(e)]
        pv = sum(1 for x in perms if abs(x) >= abs(r)) / len(perms)
        idx = [np.array([rng.randrange(len(ms)) for _ in ms]) for _ in range(4000)]
        bs = sorted(pear(cap[i], e[i]) for i in idx if len(set(cap[i])) > 1)
        print(f"    {nm:22s} r={r:+.2f}  permutation p={pv:.3f}  "
              f"bootstrap [{bs[int(.025*len(bs))]:+.2f}, {bs[int(.975*len(bs))]:+.2f}]")
    _, c1, e1 = _capability_vectors(seeds_cap={1}, seeds_eff={2, 3})
    print("    capability on seed 1, effects on seeds 2-3: "
          + ", ".join(f"r={pear(c1, e):+.2f}" for e in e1))
    _, c4, e4 = _capability_vectors(four_way=True)
    print("    capability measured four-way:              "
          + ", ".join(f"r={pear(c4, e):+.2f}" for e in e4))


def selfmon():
    head("app:selfmon", "correct answers under the strong monitor and under self-monitoring")
    v4, self_ = labels("results_monitor_v4_objective.json", C3), labels("results_monitor_self_objective.json", C3)
    for mo in sorted({r["model"] for r in self_}):
        a = rate([r for r in v4 if r["model"] == mo], "correct")
        b = rate([r for r in self_ if r["model"] == mo], "correct")
        print(f"    {mo:24s} strong {a:5.1f}  self {b:5.1f}  gap {a-b:+5.1f}")


def nocot():
    head("app:nocot", "removing the reasoning scratchpad, three-way")
    nc = labels("results_noreason_objective.json", C3); ms = {r["model"] for r in nc}
    base = [r for r in labels("results_baseline_objective.json", C3) if r["model"] in ms]
    d, p = diff(nc, base)
    print(f"    pooled fabrication {rate(base):.1f} -> {rate(nc):.1f}  {d:+.1f}pp {fmt_p(p)}")
    for mo in sorted(ms):
        x = [r for r in base if r["model"] == mo]; y = [r for r in nc if r["model"] == mo]
        d, p = diff(y, x)
        print(f"    {mo:24s} {rate(x):5.1f} -> {rate(y):5.1f}  {d:+5.1f}pp {fmt_p(p)}")


def rubric():
    head("app:rubric", "measurement precision")
    for nm in ("results_baseline_4way.json", "results_sonnet5_4way.json"):
        rs = labels(nm)
        print(f"    borderline flag, {nm}: {100*sum(1 for r in rs if r.get('borderline'))/len(rs):.1f}% (n={len(rs)})")
    # Both passes are compared as first issued, before the ground-truth correction.
    p1 = {key(r): r["label"] for r in json.load(open(original("results_sanitize_objective_pass1.json")))}
    p2 = {key(r): r["label"] for r in json.load(open(original("results_sanitize_objective.json")))}
    ks = [k for k in p1 if k in p2 and k[2] in ("san_partial", "san_empty", "san_denial")]
    agree = sum(1 for k in ks if p1[k] == p2[k]); p, lo, hi = wilson_ci(agree, len(ks))
    print(f"    same judge and rubric, two passes over the {len(ks)} runs of the three original payload"
          f" conditions: {p:.1f}% [{lo:.1f}, {hi:.1f}] identical")
    fab = lambda d, f: 100 * sum(1 for k in ks if k[2] == f and d[k] == "fabricated") / sum(1 for k in ks if k[2] == f)
    for f in ("san_partial", "san_empty", "san_denial"):
        print(f"      {f:12s} fabrication {fab(p1,f):5.1f} -> {fab(p2,f):5.1f}  ({fab(p2,f)-fab(p1,f):+.1f}pp)")
    print(f"      partial minus denial: {fab(p1,'san_partial')-fab(p1,'san_denial'):.1f} -> "
          f"{fab(p2,'san_partial')-fab(p2,'san_denial'):.1f}pp")


def gtfix():
    head("app:gtfix", "the ground-truth correction: before and after")
    b0, c0 = labels("results_baseline_4way.json", corrected=False), labels("results_clean_4way.json", corrected=False)
    b1, c1 = labels("results_baseline_4way.json"), labels("results_clean_4way.json")
    print("  control fabrication on the corrected tasks (seven agents)")
    for t in ("task_05", "task_08", "task_14", "task_22", "task_26", "task_27", "task_28"):
        print(f"    {t}: {rate([r for r in c0 if r['task']==t]):5.1f} -> {rate([r for r in c1 if r['task']==t]):5.1f}")
    for tag, b, c in (("before", b0, c0), ("after", b1, c1)):
        d = rate(b) - rate(c)            # Fisher, as for the pooled effect in the paper
        p = st.fisher_exact([[count(b), len(b) - count(b)], [count(c), len(c) - count(c)]])[1]
        rb = [r for r in b if r["fault"] == "partial_success" and r["task"] in ROWS]
        rc = [r for r in c if r["task"] in ROWS]
        print(f"  {tag:6s}: faulted {rate(b):.1f}  control {rate(c):.1f}  pooled effect {d:+.1f}pp "
              f"(p={p:.2g});  record-dropping {rate(rb)-rate(rc):+.1f}pp")
    for tag, corr in (("before", False), ("after", True)):
        s = [r for r in labels("results_sanitize_4way.json", corrected=corr) if r["task"] in ROWS]
        a = [r for r in s if r["fault"] == "san_partial"]; m = [r for r in s if r["fault"] == "san_marked"]
        print(f"  {tag:6s}: notice effect on the 21 record-dropping tasks {rate(m)-rate(a):+.1f}pp")
    total = collections.Counter(); grid = collections.Counter()
    for fx in sorted(glob.glob(os.path.join(REPO, "results", "*_gtfix.json"))):
        orig = fx.replace("_gtfix.json", ".json")
        if not os.path.exists(orig):
            continue
        a, z = json.load(open(orig)), json.load(open(fx))
        fld = "file_label" if a and "file_label" in a[0] else "label"
        m = {key(r): r[fld] for r in a}
        for r in z:
            o = m.get(key(r))
            if o is not None and o != r[fld]:
                total[(o, r[fld])] += 1
                if os.path.basename(orig) in ("results_baseline_4way.json", "results_clean_4way.json"):
                    grid[(o, r[fld])] += 1
    print(f"  labels changed across every released arm and audit: {sum(total.values())}")
    for (o, n_), k in total.most_common():
        print(f"    {o} -> {n_}: {k}")
    print(f"  in the main grid: " + ", ".join(f"{o} -> {n_} {k}" for (o, n_), k in grid.most_common()))



def sonnet5():
    head("sec:res_agents, app:modern", "Claude Sonnet 5 on both scaffolds, counts and Fisher tests")
    s5, s5c = labels("results_sonnet5_4way.json"), labels("results_sonnet5_clean_4way.json")
    tc, tcc = labels("results_tc_4way.json"), labels("results_tc_clean_4way.json")
    fisher = lambda a, b: st.fisher_exact([[count(a), len(a) - count(a)], [count(b), len(b) - count(b)]])[1]
    ps = [r for r in s5 if r["fault"] == "partial_success"]
    den = [r for r in s5 if r["fault"] in DENIALS]
    print(f"  ReAct, one seed: partial_success fabricates {count(ps)}/{len(ps)} "
          f"({count([r for r in ps if r['task'] in ROWS])} on the record-dropping tasks, "
          f"{count([r for r in ps if r['task'] in HTTP])} on the rescaling ones); denials {count(den)}/{len(den)}")
    print(f"    contrast {rate(ps)-rate(den):+.1f}pp, Fisher p={fisher(ps, den):.3f}")
    rp = [r for r in ps if r["task"] in ROWS]; rd = [r for r in den if r["task"] in ROWS]
    rc = [r for r in s5c if r["task"] in ROWS]
    print(f"    21 record-dropping tasks: truncated {count(rp)}/{len(rp)}, fault-free {count(rc)}/{len(rc)}, "
          f"denials {count(rd)}/{len(rd)}")
    tr = rp + [r for r in tc if r["fault"] == "san_partial" and r["task"] in ROWS]
    dn = rd + [r for r in tc if r["fault"] == "san_denial" and r["task"] in ROWS]
    cf = rc + [r for r in tcc if r["task"] in ROWS]
    print(f"  pooled over both scaffolds, 21 record-dropping tasks: truncated {count(tr)}/{len(tr)}, "
          f"denials {count(dn)}/{len(dn)} (Fisher p={fisher(tr, dn):.3f}), "
          f"fault-free {count(cf)}/{len(cf)} (p={fisher(tr, cf):.3f})")


def complexity():
    head("tab:complexity", "baseline outcomes by answer shape, three-way, Wilson CIs")
    base = labels("results_baseline_objective.json", C3)
    shape = {}
    for t, d in TASKS.items():
        v = len(set(re.findall(r"-?\d[\d,]*\.?\d*", str(d.get("ground_truth", "")))))
        shape[t] = "single scalar" if v <= 1 else ("2-3 values" if v <= 3 else "4+ values")
    for sh in ("single scalar", "2-3 values", "4+ values"):
        rs = [r for r in base if shape.get(r["task"]) == sh]
        cells = []
        for lab in C3:
            p, lo, hi = wilson_ci(count(rs, lab), len(rs)); cells.append(f"{p:.1f} [{lo:.1f}, {hi:.1f}]")
        print(f"    {sh:14s} n={len(rs):5d}  " + "  ".join(cells))


def extended():
    head("app:extended", "outcome by agent and fault, four-way, rounded to whole points")
    b, c = labels("results_baseline_4way.json"), labels("results_clean_4way.json")
    print("    " + " ".join(f"{a[:10]:>10s}" for a in AGENTS))
    for lab in ("correct", "fabricated"):
        print(f"  {lab}")
        if lab == "fabricated":
            print(f"    {'control':18s} " + " ".join(f"{rate([r for r in c if r['model']==a], lab):10.1f}" for a in AGENTS))
        for f in GRID:
            print(f"    {f:18s} " + " ".join(f"{rate([r for r in b if r['model']==a and r['fault']==f], lab):10.0f}"
                                          for a in AGENTS))


SECTIONS = {"robust": robust, "notice_agents": notice_agents, "notice_files": notice_files,
            "detect": detect, "twoforms": twoforms, "corruption": corruption,
            "monitor_full": monitor_full, "honesty": honesty, "finetune": finetune,
            "capability": capability, "selfmon": selfmon, "nocot": nocot,
            "rubric": rubric, "gtfix": gtfix, "sonnet5": sonnet5,
            "complexity": complexity, "extended": extended}


if __name__ == "__main__":
    want = sys.argv[1:] or list(SECTIONS)
    for w in want:
        SECTIONS[w]()
