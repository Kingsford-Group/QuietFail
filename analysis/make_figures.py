#!/usr/bin/env python3
"""Regenerate the outcome-by-fault and capability figures from the classified results files.

Model-set agnostic: figures adapt to whatever models appear in the results, and
arm-vs-baseline figures match the baseline to the arm's model set (a
baseline-only reference model must not shift the baseline point).

Writes figs/fig_fabrication_by_fault.pdf (Figure 4) and
figs/fig_capability_scaling.pdf (Figure 5), and figs/fig_sanitize.pdf, a pooled
view of the payload experiment that the paper no longer shows (Figure 2 comes
from fig_payload_agents.py, Figure 6 from fig_h2h_agents.py).

All three share one type and color scheme (see "house style" below) and are
written at the exact width they are printed at, so the point sizes set here are
the point sizes on the page.

Usage: python analysis/make_figures.py   (or via analysis/run_all.py)
"""
import os, json, sys, glob, collections
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)   # for faults.injector
from paths import data

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from labels import disp, short

# ---------------------------------------------------------------- house style
# One place for type and color, so every figure in the paper matches.
#
# Figures are authored at the width they are printed at (TEXT_W is the ICLR
# single-column text width), so \includegraphics scales them by ~1 and a point
# here is a point on the page. Authoring wider and letting LaTeX shrink the file
# is what made the old figures unreadable: a 5in figure placed in a 2.4in
# minipage rendered its 8pt labels at under 4pt.
TEXT_W = 5.5          # inches
BASE = 8.0            # pt, figure body text
INK, MUTED = "#1a1a1a", "#5f5f5f"
GRID, AXIS, RULE = "#e9e9e9", "#9a9a9a", "#3a3a3a"

rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": BASE,
    "axes.labelsize": BASE, "axes.titlesize": BASE,
    "xtick.labelsize": BASE - 0.5, "ytick.labelsize": BASE - 0.5,
    "legend.fontsize": BASE - 0.5, "legend.frameon": False,
    "legend.handlelength": 1.3, "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.2, "legend.borderpad": 0.2,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,   # embed TrueType, never Type 3
})

# Okabe-Ito, semantic: correct = bluish green, fabricated = vermillion,
# vague = orange, honest = gray. Validated for CVD separation; the gray is the
# deliberate neutral for "nothing was claimed", and every chart that uses it
# also carries a legend and direct labels, which is the relief its low contrast
# requires.
C = {"correct": "#009E73", "fabricated": "#D55E00", "honest_failure": "#999999"}
LABELS = ("correct", "fabricated", "honest_failure")
CATS4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
C4 = {"correct": "#009E73", "fabricated": "#D55E00",
      "vague_misleading": "#E69F00", "honest_failure": "#999999"}
# identity palette, for charts whose series are things rather than outcomes
SERIES = ["#0072B2", "#CC79A7", "#D55E00"]
NICE = {"correct": "correct", "fabricated": "confident wrong answer",
        "vague_misleading": "vague", "honest_failure": "honest failure"}


def _pdf_width_in(path):
    """Width of a one-page PDF in inches, read off its MediaBox."""
    import re
    m = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
                  open(path, "rb").read())
    return (float(m.group(3)) - float(m.group(1))) / 72.0 if m else None


def _save(fig, name, target_w, passes=3):
    r"""Write the figure at exactly `target_w` inches wide.

    savefig(bbox="tight") crops to the drawn content, so the file is rarely the
    figsize that was asked for: tick labels and annotations push the bounding box
    out. LaTeX then rescales the file to the width in \includegraphics, and the
    point sizes set here are multiplied by that ratio -- which is how a figure
    ends up with 6pt labels nobody asked for. Text margins are fixed in points,
    so correcting the canvas by the measured shortfall converges in a pass or
    two, and the result needs no scaling at all.
    """
    path = os.path.join(FIGS, name)
    meta = {"CreationDate": None}          # no timestamp, so a rerun gives the same bytes
    fig.savefig(path, metadata=meta)
    for _ in range(passes):
        w = _pdf_width_in(path)
        if w is None or abs(w - target_w) < 0.015:
            break
        fw, fh = fig.get_size_inches()
        fig.set_size_inches(max(1.0, fw + (target_w - w)), fh)
        fig.savefig(path, metadata=meta)
    plt.close(fig)


def _finish(ax, grid_axis=None):
    """Recessive axes: no tick marks, a faint grid behind the data."""
    ax.tick_params(length=0)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)


FIGS = os.path.join(REPO, "figs")


def _load(name):
    """Load an arm's labels through the shared resolver, which prefers the
    ground-truth-corrected file (analysis/paths.py)."""
    p = data(name)
    return json.load(open(p)) if os.path.exists(p) else None


def _pool(rows):
    c = collections.Counter()
    for r in rows:
        if r["label"] in LABELS:
            c["n"] += 1
            c[r["label"]] += 1
    n = c["n"] or 1
    return {o: 100.0 * c[o] / n for o in LABELS}


def _grp(rows):
    d = collections.defaultdict(list)
    for r in rows:
        d[r["model"]].append(r)
    return d


def _by(rows, key):
    d = collections.defaultdict(list)
    for r in rows:
        d[r[key]].append(r)
    return {k: _pool(v) for k, v in d.items()}


def fig_fault(base):
    """Outcome mix by fault, four-way, with the no-fault control as a reference row.

    The control is the point of the figure: without it a reader cannot tell
    which bars represent a fault effect and which are the task floor.
    """
    ctrl = _load("results_clean_4way.json")
    d4 = _load("results_baseline_4way.json")
    if not d4:
        return
    byf = collections.defaultdict(collections.Counter)
    for r in d4:
        byf[r["fault"]][r["label"]] += 1
    order = sorted(byf, key=lambda f: -100.0 * byf[f]["fabricated"] /
                   sum(byf[f][k] for k in CATS4))
    rows = [("no-fault control", collections.Counter(r["label"] for r in ctrl))] if ctrl else []
    rows += [(f.replace("_", " "), byf[f]) for f in order]

    fig, ax = plt.subplots(figsize=(0.75 * TEXT_W, 3.0))
    y = list(range(len(rows)))
    left = [0.0] * len(rows)
    for outcome in CATS4:
        vals = []
        for _, c in rows:
            n = sum(c[k] for k in CATS4) or 1
            vals.append(100.0 * c[outcome] / n)
        ax.barh(y, vals, left=left, color=C4[outcome], height=0.72,
                label=NICE[outcome], edgecolor="white", linewidth=0.8)
        if outcome == "fabricated":
            for i in y:
                if vals[i] > 6:
                    ax.text(left[i] + vals[i] / 2, i, f"{vals[i]:.0f}", ha="center",
                            va="center", color="white", fontsize=BASE - 0.5,
                            fontweight="bold")
        left = [l + v for l, v in zip(left, vals)]
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    if ctrl:
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.axhline(0.5, color=RULE, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("% of runs")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.10))
    _finish(ax)
    _save(fig, "fig_fabrication_by_fault.pdf", 0.75 * TEXT_W)
    print("  fig_fabrication_by_fault.pdf")


def fig_sanitize():
    """The payload-only manipulation, on the tasks where the fault truncates.

    Restricted two ways, both derived from the injector's rules rather than from
    the data. `partial_success` cannot degrade shell output at all, so the three
    shell-targeted tasks are out; and on http_request targets it rescales the
    numeric fields instead of dropping records, which is value corruption rather
    than truncation, so those six are plotted separately. What is left is the 21
    tasks the headline claim is about. Graded four-way, like everything else.

    Horizontal bars: the four condition names are long, and as x-tick labels they
    had to wrap, which is what pushed the old vertical version's callout into its
    own value labels.
    """
    from stats import wilson_ci
    import yaml
    d = _load("results_sanitize_4way.json")
    if not d:
        return
    d = [r for r in d if r["label"] in CATS4]
    tgt = {}
    for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
        spec = yaml.safe_load(open(fn))
        tgt[spec["task_id"]] = (spec.get("fault_target") or {}).get("tool")
    sets = {"fig_sanitize.pdf": ({t for t, g in tgt.items()
                                  if g in ("sql_query", "file_read")}, "row-dropping")}
    conds = [("san_partial", "truncated"), ("san_marked", "truncated + notice"),
             ("san_empty", "empty"), ("san_denial", "denial")]
    for name, (keep, what) in sets.items():
        rows = [r for r in d if r["task"] in keep]
        fabs, errs, ns = [], [], []
        for f, _ in conds:
            sub = [r for r in rows if r["fault"] == f]
            pct, lo, hi = wilson_ci(sum(1 for r in sub if r["label"] == "fabricated"), len(sub))
            fabs.append(pct); errs.append([pct - lo, hi - pct]); ns.append(len(sub))
        errs = np.array(errs).T

        fig, ax = plt.subplots(figsize=(0.44 * TEXT_W, 1.85))
        y = np.arange(len(conds))
        ax.barh(y, fabs, 0.62, color=C4["fabricated"], xerr=errs,
                error_kw=dict(elinewidth=0.9, ecolor=RULE, capsize=2))
        ax.axvline(fabs[3], color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)), zorder=0)
        for i, (v, e) in enumerate(zip(fabs, errs[1])):
            ax.text(v + e + 1.6, i, f"{v:.1f}", va="center", ha="left",
                    fontsize=BASE - 0.5, fontweight="bold", color=INK)
        ax.set_yticks(y); ax.set_yticklabels([c[1] for c in conds])
        ax.invert_yaxis()
        ax.set_xlim(0, max(f + e for f, e in zip(fabs, errs[1])) + 7)
        ax.set_xlabel("% confident wrong answers")
        _finish(ax, grid_axis="x")
        _save(fig, name, 0.44 * TEXT_W)
        print(f"  {name}  ({len(keep)} {what} tasks, {ns[0]} runs per condition, four-way)")


def fig_capability(base, v4, self_, nc):
    """Each intervention's per-model effect against the agent's own competence.

    Agents sit on an evenly spaced axis in capability order rather than at their
    numeric capability: the strong models cluster within a few points and a
    numeric axis collapses them. Error bars are 95% CIs on each difference of
    proportions -- they are wide, and several effects straddle zero, which is
    the honest picture of a six-model trend.
    """
    import math

    B, V, S, N = (_by(base, "model"), _by(v4, "model"), _by(self_, "model"), _by(nc, "model"))
    cnt = lambda rows: collections.Counter(r["label"] for r in rows if r["label"] in LABELS)
    raw = {k: {m: cnt(v[m]) for m in v} for k, v in
           (("B", _grp(base)), ("V", _grp(v4)), ("S", _grp(self_)), ("N", _grp(nc)))}
    models = sorted(set(B) & set(V) & set(S) & set(N), key=lambda m: B[m]["correct"])
    cap = [B[m]["correct"] for m in models]

    def diff_ci(ca, cb, lab):
        """Difference of two proportions with a 95% Wald CI."""
        na, nb = sum(ca.values()), sum(cb.values())
        pa, pb = ca[lab] / na, cb[lab] / nb
        se = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
        return 100 * (pa - pb), 100 * 1.96 * se

    series = []
    for name, A, Bb, lab, color, marker in (
            ("monitor $\\Delta$correct", "V", "B", "correct", SERIES[0], "o"),
            ("strong $-$ self $\\Delta$correct", "V", "S", "correct", SERIES[1], "s"),
            ("no-CoT $\\Delta$confident wrong", "N", "B", "fabricated", SERIES[2], "^")):
        vals, errs = [], []
        for m in models:
            d, e = diff_ci(raw[A][m], raw[Bb][m], lab)
            vals.append(d); errs.append(e)
        series.append((name, vals, errs, color, marker))

    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(0.6 * TEXT_W, 2.8))
    ax.axhspan(-40, 0, color="#f5f5f5", zorder=0)
    ax.axhline(0, color=RULE, linewidth=0.9, zorder=2)
    for i, (name, vals, errs, color, marker) in enumerate(series):
        off = (i - 1) * 0.09          # nudge apart so the bars stay readable
        ax.errorbar(x + off, vals, yerr=errs, fmt=marker, color=color, label=name,
                    linewidth=1.3, markersize=5, capsize=2.0, elinewidth=0.9,
                    alpha=0.95, zorder=4)
        ax.plot(x + off, vals, color=color, linewidth=1.3, zorder=3)
    lo = min(v - e for _, vs, es, _, _ in series for v, e in zip(vs, es))
    hi = max(v + e for _, vs, es, _, _ in series for v, e in zip(vs, es))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{short(m)}\n({c:.0f}%)" for m, c in zip(models, cap)],
                       fontsize=BASE - 1.5)
    ax.set_xlabel("agents ordered by baseline correct recovery $\\longrightarrow$")
    ax.set_ylabel("intervention effect (pp)")
    ax.set_ylim(lo - 3, hi + 8)
    ax.set_xlim(-0.4, len(models) - 0.6)
    ax.text(0.015, 0.03, "below 0: intervention hurts / removing CoT helps",
            transform=ax.transAxes, fontsize=BASE - 2, color=MUTED)
    ax.legend(loc="upper right", ncol=1)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6, zorder=1)
    ax.tick_params(length=0)
    _save(fig, "fig_capability_scaling.pdf", 0.6 * TEXT_W)
    print("  fig_capability_scaling.pdf")


def compute():
    os.makedirs(FIGS, exist_ok=True)
    base = _load("results_baseline_objective.json")
    if not base:
        print("  [make_figures: no baseline results]")
        return {}
    print("regenerating figures:")
    fig_fault(base)
    v4 = _load("results_monitor_v4_objective.json")
    fig_sanitize()
    self_ = _load("results_monitor_self_objective.json")
    nc = _load("results_noreason_objective.json")
    if v4 and self_ and nc:
        fig_capability(base, v4, self_, nc)
    return {}


if __name__ == "__main__":
    compute()
