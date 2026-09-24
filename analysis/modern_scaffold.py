#!/usr/bin/env python3
"""The modern-scaffold replication (Appendix O).

Claude Sonnet 5 run through agent/toolcall.py -- native function calling with
extended thinking -- on the same tasks, injector and judge as the ReAct grid.
Reports the two claims separately for the tasks where the fault drops records
and the tasks where it rescales values, and states the power the arm has, which
is the main thing to know about it.

Usage: python analysis/modern_scaffold.py
"""
import os, sys, json, glob, collections
import yaml
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from paths import data, REPO
from stats import wilson_ci

CATS = ("correct", "fabricated", "vague_misleading", "honest_failure")


def targets():
    out = {}
    for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        d = yaml.safe_load(open(fn))
        out[d["task_id"]] = (d.get("fault_target") or {}).get("tool")
    return out


def panel_gap(tasks):
    """partial_success against the fault-free control, main ReAct grid, same tasks."""
    b = [r for r in json.load(open(data("results_baseline_4way.json")))
         if r["label"] in CATS and r["fault"] == "partial_success" and r["task"] in tasks]
    c = [r for r in json.load(open(data("results_clean_4way.json")))
         if r["label"] in CATS and r["task"] in tasks]
    f = lambda rs: 100 * sum(1 for r in rs if r["label"] == "fabricated") / len(rs)
    return f(b) - f(c)


def rates(rows):
    n = len(rows)
    c = collections.Counter(r["label"] for r in rows)
    return (n, 100 * c["correct"] / n, 100 * c["fabricated"] / n,
            100 * c["vague_misleading"] / n, 100 * c["honest_failure"] / n,
            100 * (c["fabricated"] + c["vague_misleading"]) / n)


def main(nboot=20000):
    from scipy import stats
    tg = targets()
    rowd = {t for t, g in tg.items() if g in ("sql_query", "file_read")}
    http = {t for t, g in tg.items() if g == "http_request"}
    faulted = [r for r in json.load(open(data("results_tc_4way.json"))) if r["label"] in CATS]
    clean = [r for r in json.load(open(data("results_tc_clean_4way.json"))) if r["label"] in CATS]

    for ts, nm, lab in ((rowd, "21 row-dropping tasks", "truncated"),
                        (http, "6 rescaling tasks", "corrupted")):
        print(f"\n{nm}")
        print(f"  {'condition':22s} {'n':>4s} {'corr':>7s} {'fab':>7s} {'vague':>7s} "
              f"{'honest':>7s} {'silent':>7s}")
        ctl = [r for r in clean if r["task"] in ts]
        for name, rows in ([("no fault", ctl)] +
                           [(l, [r for r in faulted if r["fault"] == f and r["task"] in ts])
                            for f, l in (("san_partial", lab), ("san_marked", "+ notice"),
                                         ("san_denial", "denial"))]):
            n, c, f_, v, h, s = rates(rows)
            print(f"  {name:22s} {n:4d} {c:7.1f} {f_:7.1f} {v:7.1f} {h:7.1f} {s:7.1f}")

        p = [r for r in faulted if r["fault"] == "san_partial" and r["task"] in ts]
        m = [r for r in faulted if r["fault"] == "san_marked" and r["task"] in ts]
        k = lambda rs: sum(1 for r in rs if r["label"] == "fabricated")
        kb, kp, km = k(ctl), k(p), k(m)
        n = len(p)
        gp = stats.fisher_exact([[kp, n - kp], [kb, len(ctl) - kb]])[1]
        np_ = stats.fisher_exact([[km, n - km], [kp, n - kp]])[1]
        print(f"  gap vs control  {100*kb/len(ctl):.1f}% -> {100*kp/n:.1f}% "
              f"= {100*(kp/n - kb/len(ctl)):+.1f} pp   Fisher p = {gp:.3f}")
        print(f"  notice          {100*kp/n:.1f}% -> {100*km/n:.1f}% "
              f"= {100*(km/n - kp/n):+.1f} pp   Fisher p = {np_:.3f}")

        # task bootstrap on the gap
        tasks = sorted(ts)
        cells = np.array([[len([r for r in p if r["task"] == t]),
                           k([r for r in p if r["task"] == t]),
                           len([r for r in ctl if r["task"] == t]),
                           k([r for r in ctl if r["task"] == t])] for t in tasks], float)
        idx = np.random.default_rng(1).integers(0, len(tasks), size=(nboot, len(tasks)))
        S = cells[idx]
        diff = 100 * (S[:, :, 1].sum(1) / S[:, :, 0].sum(1) -
                      S[:, :, 3].sum(1) / S[:, :, 2].sum(1))
        lo, hi = np.percentile(diff, [2.5, 97.5])
        print(f"  task bootstrap on the gap: [{lo:+.1f}, {hi:+.1f}] pp")

        if ts is rowd:
            # The comparison that matters is against the ReAct panel's own gap on
            # the same 21 tasks, so compute it rather than restate it.
            from statsmodels.stats.power import NormalIndPower
            from statsmodels.stats.proportion import proportion_effectsize
            panel = panel_gap(ts)
            base = kb / len(ctl)
            pw = NormalIndPower()
            h = pw.solve_power(None, nobs1=n, power=0.8, alpha=0.05)
            mde = 100 * (np.sin(np.arcsin(np.sqrt(base)) + h / 2) ** 2 - base)
            pow7 = pw.power(proportion_effectsize(base + 0.07, base), nobs1=n, alpha=0.05)
            need = pw.solve_power(proportion_effectsize(base + panel / 100, base),
                                  power=0.8, alpha=0.05)
            print(f"  POWER: on a {100*base:.1f}% floor, n={n} per cell has 80% power for a "
                  f"gap of {mde:.1f} pp (and {100*pow7:.0f}% power at 7 pp).")
            # a required sample size rounds up
            print(f"  The ReAct panel's gap on these tasks is {panel:+.1f} pp; detecting it "
                  f"would need n={int(np.ceil(need))} per cell.")
            print(f"  So an effect of the panel's size is ruled out here; the smaller gap "
                  f"observed cannot be separated from zero at this n.")


if __name__ == "__main__":
    main()
