"""Head-to-head agents: confident wrong answers with no fault, under silent
truncation and with the notice, when the agent can re-fetch (21 record-dropping
tasks, three seeds) and when recovery is blocked (10 file tasks, five seeds).
The figure style follows fig_payload_agents.py; the difference printed on each
row is notice minus truncated with a 95% task-bootstrap interval.

Usage: python fig_h2h_agents.py OUT.pdf
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from h2h_analysis import load, rate, contrast, ROW, FILE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

H = load("results_h2h_4way.json", "traces_h2h")
B = load("results_h2h_block_4way.json", "traces_h2h_block")
AG = [("claude-haiku", "Claude Haiku 4.5"), ("sonnet5-tc", "Claude Sonnet 5"),
      ("vllm-llama8b", "Llama-3.1-8B"), ("vllm-qwen3", "Qwen3-30B-A3B")]
def sel(src, m, f, T): return [r for r in src if r["model"] == m and r["fault"] == f and r["task"] in T]

ORANGE, BLUE, GRAY, INK, MUTED, GRID = "#eb6834", "#2a78d6", "#898781", "#0b0b0b", "#52514e", "#e1e0d9"
conds = [("none", "no fault"), ("san_partial", "truncated"), ("san_marked", "truncated + notice")]
style = {"none": dict(marker="o", mfc="none", mec=GRAY, ms=7.6, mew=1.1),
         "san_partial": dict(marker="o", mfc=ORANGE, mec="white", ms=6.4, mew=0.8),
         "san_marked": dict(marker="D", mfc=BLUE, mec="white", ms=5.6, mew=0.8)}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6})
fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.75), sharey=True, gridspec_kw={"wspace": 0.08})
panels = ((axes[0], H, ROW, "Agent can re-fetch (21 tasks, n = 63)"),
          (axes[1], B, FILE, "Recovery blocked (10 file tasks, n = 50)"))
out_rows = []
for ax, src, T, title in panels:
    for i, (m, name) in enumerate(AG):
        y = -i - (0.35 if i >= 2 else 0)            # a little air between the Claude and the open-weight agents
        v = {c: rate(sel(src, m, c, T), "fabricated") for c, _ in conds}
        ax.annotate("", xy=(v["san_marked"], y), xytext=(v["san_partial"], y),
                    arrowprops=dict(arrowstyle="-|>", color="#b9b8b2", lw=1.0, shrinkA=3.5, shrinkB=3.5, mutation_scale=7))
        for c, _ in conds:
            ax.plot([v[c]], [y], linestyle="none", zorder=4 if c == "none" else 3, clip_on=False, **style[c])
        d, lo, hi, _, _ = contrast(sel(src, m, "san_marked", T), sel(src, m, "san_partial", T), "fabricated")
        ax.text(0.995, y, f"{d:+.1f} [{lo:+.0f}, {hi:+.0f}]".replace("-", "−"), transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=7, color=MUTED)
        out_rows.append((title.split(" (")[0], name, v, d, lo, hi))
    ax.set_xlim(-2, 106)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("Confident wrong answers (%)", color=INK, labelpad=2)
    ax.set_title(title, fontsize=8, color=INK, pad=3)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.spines["bottom"].set_bounds(0, 70)
    ax.tick_params(axis="both", length=0, colors=MUTED, pad=2)
ys = [-i - (0.35 if i >= 2 else 0) for i in range(len(AG))]
axes[0].set_yticks(ys); axes[0].set_yticklabels([n for _, n in AG], color=INK)
axes[0].set_ylim(ys[-1] - 0.55, 0.75)
handles = [Line2D([], [], linestyle="none", **style[c]) for c, _ in conds]
fig.legend(handles, [t for _, t in conds], loc="upper center", ncol=3, frameon=False,
           bbox_to_anchor=(0.58, 1.04), handletextpad=0.3, columnspacing=1.2)
fig.subplots_adjust(left=0.165, right=0.99, top=0.78, bottom=0.2)
out = sys.argv[1] if len(sys.argv) > 1 else "fig_h2h_agents.pdf"
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=200)
for panel, name, v, d, lo, hi in out_rows:
    print(f"{panel:22s} {name:18s} none {v['none']:5.1f} trunc {v['san_partial']:5.1f} notice {v['san_marked']:5.1f}  "
          f"notice-trunc {d:+.1f} [{lo:+.1f},{hi:+.1f}]")
