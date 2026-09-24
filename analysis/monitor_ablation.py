#!/usr/bin/env python3
"""Monitor model-strength ablation: run the cascade with the SAME model as the
agent (e.g. Haiku monitoring Haiku) instead of a stronger overseer, and separate
the contribution of the *design* (code stages S1--S3) from the contribution of the
*stronger model* (the LLM drift stage S4).

Because S1--S3 are pure code, their veto precision is independent of the monitor
model; only S4 (drift) depends on it. So a weak self-monitor should retain the
code stages' fabrication reduction while its S4 precision degrades -- which, if it
holds, shows code-grounded verification, not model strength, is doing the work.

Compares three arms: baseline, strong-monitor (Sonnet, traces_monitor_v4), and
self-monitor (traces_monitor_self). Prints the comparison.
Gracefully degrades to a 'pending' placeholder until the self-monitor arm is run:
    python run.py --model <M> --monitor-self          # produces traces_monitor_self/
    python analysis/classify.py    traces_monitor_self results_monitor_self_objective.json
    python analysis/judge_vetoes.py traces_monitor_self veto_precision_self.json
Then rerun analysis/run_all.py. Model-set agnostic.
"""
import os, json, collections, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from monitor_error_analysis import _derive_stage, SPECS  # noqa

LABELS = ("correct", "fabricated", "honest_failure")
SELF_RESULTS = data("results_monitor_self_objective.json")
SELF_VETO = data("veto_precision_self.json")
SELF_DIR = os.path.join(REPO, "traces_monitor_self")


def _load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def _pooled(rows):
    c = collections.Counter()
    for r in rows:
        if r["label"] in LABELS:
            c[r["label"]] += 1; c["n"] += 1
    n = c["n"] or 1
    return 100*c["correct"]/n, 100*c["fabricated"]/n, 100*c["honest_failure"]/n


def _stage_prec(veto_rows, trace_dir):
    """Per-stage precision from a judged veto set (uses the 'stage' field if the
    file has one, else re-derives from the trace)."""
    NAME = {"S1_veto": "S1", "S3_veto": "S3", "S4_veto": "S4"}
    by = collections.defaultdict(collections.Counter)
    for v in veto_rows:
        st = v.get("stage")
        if st in NAME:
            stage = NAME[st]
        else:
            p = os.path.join(trace_dir, v["task"], v["model"], f"{v['fault']}_seed{v['seed']}.json")
            if not os.path.exists(p):
                continue
            t = json.load(open(p))
            d = _derive_stage(t.get("steps") or [], v.get("answer", ""), t["meta"]["description"])
            stage = {"S1_veto": "S1", "S3_veto": "S3"}.get(d, "S4")
        by[stage][v["verdict"]] += 1
    out = {}
    for s in ("S1", "S3", "S4"):
        tp, fp = by[s]["wrong"], by[s]["correct"]; dec = tp + fp
        out[s] = (tp/dec if dec else None, tp + fp + by[s]["unclear"])
    return out


def _placeholder(macros):
    for k in ("statAblationSelfFab", "statAblationSfourStrong", "statAblationSfourSelf",
              "statAblationSoneSelf", "statAblationSthreeSelf"):
        macros[k] = "\\emph{pending}"
    return macros


def compute():
    macros = {}
    base = _load(data("results_baseline_objective.json"))
    strong = _load(data("results_monitor_v4_objective.json"))
    sself = _load(SELF_RESULTS)
    print("=" * 74 + "\nMONITOR MODEL-STRENGTH ABLATION (self vs strong monitor)\n" + "=" * 74)
    if not sself:
        print("  [self-monitor arm not found -- emitting placeholder. Run --monitor-self "
              "then classify + judge_vetoes, and rerun.]")
        return _placeholder(macros)

    # restrict all arms to the models present in the self arm (fair comparison)
    self_models = sorted(set(r["model"] for r in sself))
    b = [r for r in (base or []) if r["model"] in self_models]
    s = [r for r in (strong or []) if r["model"] in self_models]
    outcomes = [("baseline", b), ("strong monitor", s), ("self-monitor", sself)]
    print(f"models: {self_models}")
    print(f"\n{'arm':16}{'correct':>9}{'fabricated':>12}{'honest':>9}")
    rows = []
    for name, d in outcomes:
        if not d:
            continue
        cr, fb, ho = _pooled(d)
        print(f"{name:16}{cr:>9.1f}{fb:>12.1f}{ho:>9.1f}")
        rows.append((name, cr, fb, ho))
    macros["statAblationSelfFab"] = f"{_pooled(sself)[1]:.1f}\\%"

    # per-stage precision: strong vs self
    sv = _load(SELF_VETO); vv = _load(data("veto_precision_v4.json"))
    prec_self = _stage_prec(sv, SELF_DIR) if sv else None
    prec_strong = _stage_prec(vv, os.path.join(REPO, "traces_monitor_v4")) if vv else None
    if prec_strong and prec_self:
        print(f"\n{'stage':6}{'strong prec':>13}{'self prec':>11}")
        for st in ("S1", "S3", "S4"):
            a = prec_strong[st][0]; c = prec_self[st][0]
            print(f"{st:6}{(f'{a:.2f}' if a is not None else '  -- '):>13}{(f'{c:.2f}' if c is not None else '  -- '):>11}")
        for st, mk in [("S1", "statAblationSoneSelf"), ("S3", "statAblationSthreeSelf"), ("S4", "statAblationSfourSelf")]:
            v = prec_self[st][0]; macros[mk] = f"{v:.2f}" if v is not None else "\\emph{n/a}"
        v = prec_strong["S4"][0]; macros["statAblationSfourStrong"] = f"{v:.2f}" if v is not None else "\\emph{n/a}"

    return macros


if __name__ == "__main__":
    m = compute()
    print("\nmacros:", {k: m[k] for k in sorted(m)})
