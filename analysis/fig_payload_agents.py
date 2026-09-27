import os
"""Per-agent payload experiment: fabrication and correct answers under four
conditions, plus the fault-free control on the same 21 record-dropping tasks."""
import sys, json, glob, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data, REPO
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

C4 = ("correct", "fabricated", "vague_misleading", "honest_failure")
def load(n): return [r for r in json.load(open(data(n))) if r.get("label") in C4]
row = set()
for fn in glob.glob(os.path.join(REPO, "tasks", "envs", "*.yaml")):
    d = yaml.safe_load(open(fn)); t = (d.get("fault_target") or {}).get("tool")
    if t in ("sql_query", "file_read"): row.add(d["task_id"])
san = [r for r in load("results_sanitize_4way.json") if r["task"] in row]
models = sorted({r["model"] for r in san})
ctl = [r for r in load("results_clean_4way.json") if r["task"] in row and r["model"] in models]

NAME = {"claude-haiku": "Claude Haiku 4.5", "deepseek-v4": "DeepSeek-V4",
        "gemini-3.1-flash-lite": "Gemini 3.1 FL", "gpt-4.1-mini": "GPT-4.1-mini",
        "llama-70b": "Llama-3.1-70B", "llama-8b": "Llama-3.1-8B"}
def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z*z/n
    c = (p + z*z/(2*n)) / den; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return 100*(c-h), 100*(c+h)
def stat(rows, lab):
    k = sum(r["label"] == lab for r in rows); return 100*k/len(rows), k, len(rows)

conds = [("ctl", "no fault", None), ("san_partial", "truncated", None),
         ("san_marked", "truncated + notice", None), ("san_denial", "denial", None)]
def rows_for(m, c):
    base = ctl if c == "ctl" else [r for r in san if r["fault"] == c]
    return base if m is None else [r for r in base if r["model"] == m]

# order agents by truncated fabrication, largest first
order = sorted(models, key=lambda m: -stat(rows_for(m, "san_partial"), "fabricated")[0])
labels = ["All six agents"] + [NAME[m] for m in order]
keys = [None] + order

ORANGE, BLUE, AQUA, GRAY, INK, MUTED, GRID = "#eb6834", "#2a78d6", "#1baf7a", "#898781", "#0b0b0b", "#52514e", "#e1e0d9"
style = {"ctl": dict(marker="o", mfc="white", mec=GRAY, ms=5.2, mew=1.2),
         "san_partial": dict(marker="o", mfc=ORANGE, mec="white", ms=6.4, mew=0.8),
         "san_marked": dict(marker="D", mfc=BLUE, mec="white", ms=5.6, mew=0.8),
         "san_denial": dict(marker="^", mfc=AQUA, mec="white", ms=6.0, mew=0.8)}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6})
fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.25), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, lab, title, xmax in ((axes[0], "fabricated", "Confident wrong answers (%)", 42), (axes[1], "correct", "Correct (%)", 100)):
    for i, (name, m) in enumerate(zip(labels, keys)):
        y = -i - (0.5 if i > 0 else 0)          # a little air below the pooled row
        vals = {c: stat(rows_for(m, c), lab) for c, _, _ in conds}
        dodge = {"ctl": 0.24, "san_partial": 0.08, "san_marked": -0.08, "san_denial": -0.24} if m is None else {c: 0 for c, _, _ in conds}
        # connector from truncated to notice: the effect of the one field
        ax.annotate("", xy=(vals["san_marked"][0], y + dodge["san_marked"]), xytext=(vals["san_partial"][0], y + dodge["san_partial"]),
                    arrowprops=dict(arrowstyle="-|>", color="#b9b8b2", lw=1.0, shrinkA=3.5, shrinkB=3.5, mutation_scale=7))
        for c, _, _ in conds:
            v, k, n = vals[c]
            if m is None:
                lo, hi = wilson(k, n)
                ax.plot([lo, hi], [y + dodge[c]] * 2, color=style[c]["mfc"] if c != "ctl" else GRAY, lw=1.1, alpha=0.8, solid_capstyle="round", zorder=2)
            ax.plot([v], [y + dodge[c]], linestyle="none", zorder=3, clip_on=False, **style[c])
    ax.set_xlim(-1.2 if xmax < 50 else -2.5, xmax)
    ax.set_xlabel(title, color=INK, labelpad=2)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(axis="both", length=0, colors=MUTED, pad=2)
    ax.axhline(-0.75, color="#c3c2b7", lw=0.6)
ys = [0] + [-i - 0.5 for i in range(1, len(labels))]
axes[0].set_yticks(ys); axes[0].set_yticklabels(labels, color=INK)
axes[0].get_yticklabels()[0].set_fontweight("bold")
axes[0].set_ylim(ys[-1] - 0.6, 0.55)
handles = [Line2D([], [], linestyle="none", **style[c]) for c, _, _ in conds]
fig.legend(handles, [t for _, t, _ in conds], loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.56, 1.03), handletextpad=0.3, columnspacing=1.2)
fig.subplots_adjust(left=0.2, right=0.985, top=0.86, bottom=0.17)
out = sys.argv[1] if len(sys.argv) > 1 else "fig_payload_agents.pdf"
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=200)
for name, m in zip(labels, keys):
    print(name, *(f"{stat(rows_for(m,c),'fabricated')[0]:.1f}" for c,_,_ in conds), "|", *(f"{stat(rows_for(m,c),'correct')[0]:.1f}" for c,_,_ in conds))
