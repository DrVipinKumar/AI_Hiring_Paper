#!/usr/bin/env python3
"""Builds every figure in the paper from results_paper/ (run after run_all.py)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
R, P, F = "results_paper", "results_paper/primary", "results_paper/figs"
import os; os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
NAVY, BLUE, TEAL, PURPLE, GOLD, RED, GREY = "#1f3864", "#2e75b6", "#2a9d8f", "#7b4397", "#c9a227", "#b3261e", "#7f7f7f"
LABEL = {"HO": "HO", "AO": "AO", "HAC": "HAC", "AO_NoText": "AO no text", "HAC_AlwaysShow": "HAC always show",
         "HAC_NoConsult": "HAC no consult", "HAC_NoIndep": "HAC no independent-first", "RAND": "Random"}

def box(ax, x, y, w, h, text, fc="#eef4fb", ec=NAVY, fs=8.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08", fc=fc, ec=ec, lw=1.2, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", zorder=3)

def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, lw=1.1, color="black", zorder=1))

# ---- Figure 1: architecture
fig, ax = plt.subplots(figsize=(9, 5.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
box(ax, 3.4, 8.8, 3.2, 0.8, "Simulated candidate\n(features, group, latent ability)", "#fdf3e0", GOLD, bold=True)
cols = [(0.3, BLUE, "#eef4fb", "Human-Only (HO)", ["Two simulated reviewers\njudge independently", "Average of the two\nreviewer judgments", "Hire / no hire"]),
        (3.45, TEAL, "#e9f5f0", "AI-Only (AO)", ["Gradient-boosted model\nstructured + resume-text features", "Model score s", "Hire if s >= tau"]),
        (6.6, PURPLE, "#f5edf7", "Human-AI (HAC)", ["Same model score s\nand confidence band", "Protocol of Algorithm 1\n(order depends on band)", "Hire / no hire"])]
for x, ec, fc, title, steps in cols:
    ax.text(x + 1.5, 8.1, title, ha="center", weight="bold", color=ec, fontsize=10)
    for i, t in enumerate(steps):
        y = 6.6 - i * 1.75
        box(ax, x, y, 3.1, 1.0, t, fc, ec)
        if i < 2: arrow(ax, x + 1.55, y, x + 1.55, y - 0.75)
    arrow(ax, 5.0, 8.8, x + 1.55, 7.8 if False else 7.9)
box(ax, 2.6, 0.2, 4.8, 0.85, "Evaluation against simulated true quality\n(used only after decisions are made)", "#fdf3e0", GOLD, bold=True)
for x, *_ in cols: arrow(ax, x + 1.55, 3.1, 5.0 if x == 3.45 else (3.5 if x < 3 else 6.5), 1.05)
fig.tight_layout(); fig.savefig(f"{F}/fig1_architecture.png", dpi=300); plt.close(fig)

# ---- Figure 2: corrected Algorithm 1 (order of events per band)
fig, ax = plt.subplots(figsize=(9, 5.8)); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
box(ax, 2.7, 9.0, 4.6, 0.8, "Model score s and confidence c = |s - tau| / max(tau, 1 - tau)", "#fdf3e0", GOLD, bold=True)
spec = [(0.15, TEAL, "#e9f5f0", "High confidence (c >= beta)", ["1. Reviewer sees the model score,\nattributions and recommendation", "2. Reviewer accepts, or overrides\nwith a written justification", "3. Decision logged"]),
        (3.4, BLUE, "#eef4fb", "Mid confidence (alpha <= c < beta)", ["1. Reviewer sees the application only.\nModel output is HIDDEN", "2. Reviewer records an independent\njudgment", "3. Model score and attributions are\nrevealed; reviewer may revise.\nBoth judgments logged"]),
        (6.65, RED, "#fde8e8", "Low confidence (c < alpha)", ["1. Two reviewers see the application\nonly. Model output is HIDDEN", "2. Each records an independent\njudgment", "3. Model score is revealed; the two\nagree a joint decision. All logged"])]
for x, ec, fc, title, steps in spec:
    ax.text(x + 1.6, 8.35, title, ha="center", weight="bold", color=ec, fontsize=9.3)
    for i, t in enumerate(steps):
        y = 6.35 - i * 2.05
        box(ax, x + 0.1, y, 3.0, 1.45, t, fc, ec, fs=8.0)
        if i < 2: arrow(ax, x + 1.6, y, x + 1.6, y - 0.6)
    arrow(ax, 5.0, 9.0, x + 1.6, 8.6)
fig.tight_layout(); fig.savefig(f"{F}/fig2_algorithm.png", dpi=300); plt.close(fig)

# ---- Figure 3: accuracy (dot and 95% CI)
t1 = pd.read_csv(f"{P}/table1_main.csv").set_index("pipeline")
order = ["HO", "AO", "AO_NoText", "HAC", "HAC_AlwaysShow", "HAC_NoConsult", "HAC_NoIndep"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, (col, lo, hi, ttl) in zip(axes, [("AUC", "AUC_lo", "AUC_hi", "AUC"), ("validity_r", "validity_lo", "validity_hi", "Validity r")]):
    y = np.arange(len(order))[::-1]
    v = t1.loc[order, col].values
    ax.errorbar(v, y, xerr=[np.clip(v - t1.loc[order, lo].values,0,None), np.clip(t1.loc[order, hi].values - v,0,None)], fmt="o", color=NAVY, capsize=3)
    for yy, vv in zip(y, v): ax.text(vv, yy + 0.22, f"{vv:.3f}", ha="center", fontsize=8)
    ax.set_title(ttl, weight="bold"); ax.set_yticks(y); ax.set_yticklabels([LABEL[o] for o in order]); ax.grid(axis="x", alpha=.3)
fig.tight_layout(); fig.savefig(f"{F}/fig3_accuracy.png", dpi=300); plt.close(fig)

# ---- Figure 4: fairness (dot and 95% BCa CI)
fa = pd.read_csv(f"{P}/table3_fairness.csv")
sel = ["HO", "AO", "AO_NoText", "HAC"]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
for ax, (att, met) in zip(axes, [("gender", "DPD"), ("gender", "EOD"), ("region", "DPD"), ("region", "EOD")]):
    d = fa[(fa.attribute == att) & (fa.metric == met)].set_index("pipeline").loc[sel]
    y = np.arange(len(sel))[::-1]
    ax.errorbar(d.gap, y, xerr=[(d.gap - d.ci_lo).clip(lower=0), (d.ci_hi - d.gap).clip(lower=0)], fmt="o", color=RED, capsize=3)
    ax.set_title(f"{att.capitalize()} {met}", weight="bold"); ax.set_yticks(y); ax.set_yticklabels([LABEL[s] for s in sel])
    ax.set_xlim(left=0); ax.grid(axis="x", alpha=.3)
fig.tight_layout(); fig.savefig(f"{F}/fig4_fairness.png", dpi=300); plt.close(fig)

# ---- Figure 5: efficiency and quality of hires
sel = ["HO", "HAC", "HAC_NoConsult", "HAC_NoIndep", "HAC_AlwaysShow", "AO"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
x = np.arange(len(sel))
axes[0].bar(x, t1.loc[sel, "reviewer_min_per_candidate"], color=[BLUE, PURPLE, PURPLE, PURPLE, PURPLE, TEAL], alpha=.85)
for xi, v in zip(x, t1.loc[sel, "reviewer_min_per_candidate"]): axes[0].text(xi, v + .4, f"{v:.1f}", ha="center", fontsize=8)
axes[0].set_xticks(x); axes[0].set_xticklabels([LABEL[s] for s in sel], fontsize=7.5, rotation=30, ha="right")
axes[0].set_ylabel("Reviewer minutes per candidate")
axes[1].bar(x, t1.loc[sel, "mean_perf_of_hired"], color=[BLUE, PURPLE, PURPLE, PURPLE, PURPLE, TEAL], alpha=.85)
for xi, v in zip(x, t1.loc[sel, "mean_perf_of_hired"]): axes[1].text(xi, v + .005, f"{v:.2f}", ha="center", fontsize=8)
axes[1].set_xticks(x); axes[1].set_xticklabels([LABEL[s] for s in sel], fontsize=7.5, rotation=30, ha="right")
axes[1].set_ylabel("Mean performance of hired (SD units)")
fig.tight_layout(); fig.savefig(f"{F}/fig5_efficiency_quality.png", dpi=300); plt.close(fig)

# ---- Figure 6: sensitivity heat maps (differences, positive = HAC larger)
g = pd.read_csv(f"{R}/sensitivity_grid.csv")
w = g.pivot_table(index=["ai_bias", "human_bias", "rep"], columns="pipeline", values=["AUC", "DPD_region", "DPD_gender"])
def cell(m, a, b):
    d = (w[m][a] - w[m][b]).groupby(["ai_bias", "human_bias"]).mean().unstack("human_bias")
    return d
panels = [("DPD_region", "HAC", "AO", "(a) Region DPD: HAC minus AO"), ("DPD_region", "HAC", "HO", "(b) Region DPD: HAC minus HO"),
          ("AUC", "HAC", "AO", "(c) AUC: HAC minus AO")]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
for ax, (m, a, b, ttl) in zip(axes, panels):
    d = cell(m, a, b); lim = np.abs(d.values).max()
    im = ax.imshow(d.values, cmap="RdBu_r" if m != "AUC" else "RdBu", vmin=-lim, vmax=lim, origin="lower")
    ax.set_xticks(range(5)); ax.set_xticklabels(d.columns); ax.set_yticks(range(5)); ax.set_yticklabels(d.index)
    for i in range(5):
        for j in range(5): ax.text(j, i, f"{d.values[i, j]:+.3f}", ha="center", va="center", fontsize=6.8)
    ax.set_title(ttl, fontsize=9, weight="bold"); ax.set_xlabel("Reviewer bias scale"); ax.set_ylabel("AI-side bias scale")
fig.tight_layout(); fig.savefig(f"{F}/fig6_sensitivity.png", dpi=300); plt.close(fig)

# ---- Figure 7: replications, paired differences
r = pd.read_csv(f"{R}/replications.csv").pivot(index="rep", columns="pipeline")
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, (m, ttl) in zip(axes, [("AUC", "AUC"), ("validity", "Validity r"), ("DPD_region", "Region DPD")]):
    dd = [(r[m]["HAC"] - r[m]["AO"]).values, (r[m]["HAC"] - r[m]["HO"]).values]
    ax.boxplot(dd, tick_labels=["HAC - AO", "HAC - HO"], widths=.5); ax.axhline(0, color=GREY, ls="--")
    ax.set_title(ttl, weight="bold")
fig.tight_layout(); fig.savefig(f"{F}/fig7_replications.png", dpi=300); plt.close(fig)
print("figures done")
