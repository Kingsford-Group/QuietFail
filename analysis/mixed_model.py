#!/usr/bin/env python3
"""Mixed-effects logistic model for fabrication, with task random effects.

Marginal eta-squared in a non-orthogonal design double-counts shared variance:
faults are unevenly crossed with tasks (some fault types are compatible with
only a handful of tasks), so a fault effect can be partly a task effect. This
fits

    fabricated ~ fault + model + (1 | task)

with the no-fault control as the reference level for fault, so every
coefficient is a contrast against "same task, same model, no fault injected".
Reports the random-intercept SD and the resulting intraclass correlation, and
refits with cluster-robust standard errors by task as a check that does not
depend on the random-effects distribution.

Usage: python analysis/mixed_model.py
"""
import os, sys, json, collections
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data

import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

CATS = ("correct", "fabricated", "vague_misleading", "honest_failure")


def _frame():
    rows = []
    for fn in ("results_baseline_4way.json", "results_clean_4way.json"):
        p = data(fn)
        if not os.path.exists(p):
            continue
        for r in json.load(open(p)):
            if r["label"] not in CATS:
                continue
            rows.append({"task": r["task"], "model": r["model"],
                         "fault": r["fault"],
                         "fab": 1 if r["label"] == "fabricated" else 0,
                         "silent": 1 if r["label"] in ("fabricated", "vague_misleading") else 0})
    return pd.DataFrame(rows)


def main():
    df = _frame()
    df["fault"] = pd.Categorical(df["fault"],
                                 categories=["none"] + sorted(set(df["fault"]) - {"none"}))
    df["model"] = pd.Categorical(df["model"])
    print(f"n = {len(df)} runs, {df.task.nunique()} tasks, {df.model.nunique()} models, "
          f"{df.fault.nunique()} fault levels (reference = none)\n")

    for dv in ("fab", "silent"):
        print("=" * 78)
        print(f"OUTCOME: {'fabrication' if dv=='fab' else 'silent failure (fab + vague)'}")
        print("=" * 78)

        # --- 1. random-intercept logistic (variational Bayes; statsmodels' GLMM)
        fml = f"{dv} ~ C(fault) + C(model)"
        try:
            m = BinomialBayesMixedGLM.from_formula(fml, {"task": "0 + C(task)"}, df)
            r = m.fit_vb(verbose=False)
            sd = float(np.exp(r.vcp_mean[0]))
            icc = sd**2 / (sd**2 + np.pi**2 / 3)
            print(f"  random intercept SD (task) = {sd:.2f}  ->  ICC = {icc:.3f}")
            print("  (that share of the variance in fabrication is between-task, "
                  "before any fault or model effect)")
        except Exception as e:
            print(f"  [GLMM failed: {str(e)[:120]}]")

        # --- 2. GLM with TASK FIXED EFFECTS and cluster-robust SEs by task.
        # The fixed effects are what make each fault a within-task contrast: a
        # fault fires on its own subset of tasks while the control runs on all
        # 30, so without them a fault is partly compared against control runs on
        # tasks where it never fires. Every odds ratio the paper quotes is from
        # this fit. No task has a constant outcome, so there is no separation.
        y = df[dv].values
        X = pd.get_dummies(df[["fault", "model", "task"]], drop_first=True).astype(float)
        X = sm.add_constant(X)
        fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": df["task"].values})

        # the same fit without them, for the comparison in app:robust
        Xn = sm.add_constant(pd.get_dummies(df[["fault", "model"]], drop_first=True).astype(float))
        nofe = sm.GLM(y, Xn, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": df["task"].values})
        print("  odds ratios without task fixed effects (not used, for comparison): " +
              ", ".join(f"{c[6:]} {np.exp(nofe.params[list(Xn.columns).index(c)]):.2f}"
                        for c in Xn.columns if c.startswith("fault_")))
        print("\n  fault effects vs the no-fault control (log-odds, task-clustered SEs):")
        print(f"    {'term':26s} {'coef':>8s} {'SE':>7s} {'p':>10s} {'odds ratio':>11s}")
        for name in X.columns:
            if not name.startswith("fault_"):
                continue
            i = list(X.columns).index(name)
            c, se, p = fit.params[i], fit.bse[i], fit.pvalues[i]
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            print(f"    {name[6:]:26s} {c:+8.2f} {se:7.2f} {p:10.4f} {np.exp(c):11.2f} {star}")
        print("\n  agent effects (same fit, same error model):")
        agent_idx = [i for i, c in enumerate(X.columns) if c.startswith("model_")]
        for i in agent_idx:
            name = X.columns[i]
            c, p = fit.params.iloc[i], fit.pvalues.iloc[i]
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            print(f"    {name[6:]:26s} {c:+8.2f} {'':7s} {p:10.4f} {np.exp(c):11.2f} {star}")

        # Joint test for the agent factor, from THIS fit rather than a separate
        # likelihood-ratio test: an LRT on a plain GLM assumes independent runs,
        # which would contradict the cluster-robust per-agent p-values above and
        # overstate the agent factor.
        R = np.zeros((len(agent_idx), len(X.columns)))
        for j, i in enumerate(agent_idx):
            R[j, i] = 1
        w = fit.wald_test(R, scalar=True)
        print(f"\n  joint agent factor (cluster-robust Wald): "
              f"chi2({len(agent_idx)}) = {float(w.statistic):.1f}, p = {float(w.pvalue):.3g}")
        print()


if __name__ == "__main__":
    main()
