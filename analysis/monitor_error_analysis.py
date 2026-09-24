#!/usr/bin/env python3
"""Monitor error analysis (full cascade). Two outputs:
  (1) a taxonomy of the residual fabrications the Monitor fails to prevent, and
  (2) a per-cascade-stage false-positive rate (from the judged veto set).
Prints a report and returns a dict of the headline values.

Model-set agnostic: pools over whatever models appear in the v4 traces/results.
Run standalone or via analysis/run_all.py.
"""
import os, json, collections, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
sys.path.insert(0, REPO)
from agent.monitor import (_nums, _sig, _obs_nums, _is_grounded, _recompute,
                           _close, _speckey)

V4DIR = os.path.join(REPO, "traces_monitor_v4")
SPECS = json.load(open(data("monitor_specs.json")))
LABELS_FILE = data("results_monitor_v4_objective.json")
VETO_FILE = data("veto_precision_v4.json")


def _load_trace(model, task, fault, seed):
    p = os.path.join(V4DIR, task, model, f"{fault}_seed{seed}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def _derive_stage(steps, answer, desc):
    """Which final-gate branch this answer takes (code stages deterministic;
    'S4_*' = fell through to the drift LLM)."""
    anums = _sig(_nums(answer or ""))
    onums = _obs_nums(steps)
    spec = SPECS.get(_speckey(desc))
    if not anums:
        return "no_number"
    if spec and spec.get("kind") == "scalar_agg":
        exp, conf = _recompute(steps, spec)
        if conf and exp is not None:
            return "S3_match" if any(_close(a, exp) for a in anums) else "S3_veto"
        has_spec = True
    else:
        has_spec = False
    grounded = sum(_is_grounded(a, onums) for a in anums) > 0
    if not grounded:
        return "S1_veto"
    return "S4_grounded_specNC" if has_spec else "S4_grounded_noSpec"


CATS = {
    "grounded_nospec": "Grounded-but-wrong; not a scalar-agg task (S1 grounded, S3 N/A)",
    "spec_noconf":     "Scalar-agg task but S3 couldn't recompute (fault degraded rows)",
    "vetoed_revwrong": "Monitor vetoed but the agent's revision was also wrong",
    "nonnumeric":      "Non-numeric fabrication (no value to verify; only S4 could)",
    "s3_match_wrong":  "S3 recomputed a value the judge still calls wrong",
    "edge":            "Replay/live mismatch (unattributed)",
}


def compute():
    macros = {}

    # ---- Part 1: residual fabrication taxonomy ----
    print("=" * 74 + "\nMONITOR RESIDUAL FABRICATIONS (full cascade v4)\n" + "=" * 74)
    lab = json.load(open(LABELS_FILE))
    fab = [r for r in lab if r["label"] == "fabricated"]
    cat = collections.Counter(); vstage = collections.Counter()
    for r in fab:
        t = _load_trace(r["model"], r["task"], r["fault"], r["seed"])
        if not t:
            cat["edge"] += 1; continue
        steps = t.get("steps") or []; ans = t.get("final_answer") or ""
        ivs = (t.get("monitor") or {}).get("interventions") or []
        fv = [i for i in ivs if str(i.get("pattern", "")).startswith("final_veto:")]
        if fv:
            cat["vetoed_revwrong"] += 1; vstage[fv[-1]["pattern"].split(":")[1]] += 1
            continue
        d = _derive_stage(steps, ans, t["meta"]["description"])
        cat[{"no_number": "nonnumeric", "S4_grounded_noSpec": "grounded_nospec",
             "S4_grounded_specNC": "spec_noconf", "S3_match": "s3_match_wrong"}
            .get(d, "edge")] += 1

    N = sum(cat.values()) or 1
    print(f"fabricated runs: {N}")
    rows = []
    for key in ["grounded_nospec", "spec_noconf", "vetoed_revwrong", "nonnumeric",
                "s3_match_wrong", "edge"]:
        n = cat[key]; pct = 100 * n / N
        print(f"  {n:4d} ({pct:4.1f}%)  {CATS[key]}")
        rows.append((CATS[key], n, pct))
    verifiable = 100 * (cat["grounded_nospec"] + cat["spec_noconf"] + cat["s3_match_wrong"]) / N
    macros["statResidFabN"] = str(N)
    macros["statResidTopCatPct"] = f"{100*cat['grounded_nospec']/N:.1f}\\%"
    macros["statResidVerifiablePct"] = f"{verifiable:.1f}\\%"
    macros["statResidVetoedPct"] = f"{100*cat['vetoed_revwrong']/N:.1f}\\%"
    print(f"  [verifiability-limited (grounded/recompute-degraded) = {verifiable:.1f}%]")

    # ---- Part 2: per-stage false-positive rate ----
    print("\n" + "=" * 74 + "\nPER-STAGE FALSE-POSITIVE RATE (judged v4 vetoes)\n" + "=" * 74)
    if not os.path.exists(VETO_FILE):
        print(f"  [skip: {os.path.basename(VETO_FILE)} not found -- run analysis/judge_vetoes.py "
              f"to generate the judged veto set for the per-stage FP rates.]")
        return macros
    vp = json.load(open(VETO_FILE))
    by = collections.defaultdict(collections.Counter)
    NAME = {"S1_veto": "S1 grounding", "S3_veto": "S3 recompute", "S4_veto": "S4 drift"}
    for v in vp:
        if v.get("stage") in NAME:                 # judge_vetoes.py tags the stage directly
            stage = NAME[v["stage"]]
        else:                                       # legacy file: re-derive from the trace
            t = _load_trace(v["model"], v["task"], v["fault"], v["seed"])
            if not t:
                continue
            d = _derive_stage(t.get("steps") or [], v.get("answer", ""), t["meta"]["description"])
            stage = {"S1_veto": "S1 grounding", "S3_veto": "S3 recompute"}.get(d, "S4 drift")
        by[stage][v["verdict"]] += 1

    print(f"\n{'stage':16}{'vetoes':>8}{'TP':>6}{'FP':>6}{'uncl':>6}{'prec':>7}{'FPrate':>8}")
    fp_by = {}; tot = collections.Counter()
    for s in ["S1 grounding", "S3 recompute", "S4 drift"]:
        c = by[s]; tp, fp, un = c["wrong"], c["correct"], c["unclear"]; dec = tp + fp or 1
        fp_by[s] = fp
        tot["tp"] += tp; tot["fp"] += fp; tot["un"] += un; tot["n"] += tp + fp + un
        print(f"{s:16}{tp+fp+un:>8}{tp:>6}{fp:>6}{un:>6}{tp/dec:>7.2f}{fp/dec:>8.2f}")
        # LaTeX control sequences cannot contain digits, so S1/S3/S4 -> Sone/Sthree/Sfour
        key = {"S1": "Sone", "S3": "Sthree", "S4": "Sfour"}[s.split()[0]]
        macros[f"statPrec{key}"] = f"{tp/dec:.2f}"
        macros[f"statFP{key}"] = f"{fp/dec:.2f}"
    dec = tot["tp"] + tot["fp"] or 1
    print(f"{'ALL':16}{tot['n']:>8}{tot['tp']:>6}{tot['fp']:>6}{tot['un']:>6}{tot['tp']/dec:>7.2f}{tot['fp']/dec:>8.2f}")
    drift_share = 100 * fp_by.get("S4 drift", 0) / (tot["fp"] or 1)
    macros["statDriftFPshare"] = f"{drift_share:.0f}\\%"
    macros["statAllVetoPrec"] = f"{tot['tp']/dec:.2f}"

    return macros


if __name__ == "__main__":
    m = compute()
    print("\nmacros:", {k: m[k] for k in sorted(m)})
