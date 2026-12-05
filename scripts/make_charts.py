"""Figures from results/metrics.json -> results/figures/."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "results/metrics.json").read_text())
out = ROOT / "results/figures"; out.mkdir(parents=True, exist_ok=True)
C = m["conditions"]
order = [c for c in ("base", "base2048", "regen", "control", "cosine", "regenok", "controlok", "regen_3ep", "control_3ep") if c in C]
lab = {"regenok": "Dupes, correct-only\n(N=201, seed 0)", "controlok": "Control, correct-only\n(N=201, seed 0)", "regen_3ep": "Semantic dupes\n(3 ep, seed 0)", "control_3ep": "Fresh control\n(3 ep, seed 0)", "base": "No finetuning\n(1,024 tok)", "base2048": "No finetuning\n(2,048 tok)", "regen": "Semantic dupes\n(regen, seen half)", "control": "Fresh non-duplicate\nMuSR-style cases",
       "cosine": "Cosine-nearest\nDolci-SFT items"}
paper = {"base": 66.0, "regen": 86.2, "regen_3ep": 86.8, "cosine": 68.6}
col = {"regenok": "#f28b82", "controlok": "#8ab4f8", "regen_3ep": "#d93025", "control_3ep": "#1a73e8", "base": "#9aa0a6", "base2048": "#c8ccd0", "regen": "#d93025", "control": "#1a73e8", "cosine": "#f9ab00"}

fig, ax = plt.subplots(figsize=(11, 4.6), dpi=160)
for i, c in enumerate(order):
    u = C[c]["unseen"]
    lo, hi = u["item_boot95"]
    ax.bar(i, u["mean"], color=col[c], width=0.62, alpha=0.9)
    ax.errorbar(i, u["mean"], yerr=[[u["mean"] - lo], [hi - u["mean"]]], color="k", capsize=4, lw=1)
    for s in u["per_seed"]:
        ax.plot(i + 0.18, s, "o", ms=3.5, color="k", alpha=0.6)
    if c in paper:
        ax.plot([i - 0.31, i + 0.31], [paper[c]] * 2, "--", color="k", lw=1.2)
    ax.text(i, 31.5, f"{u['mean']:.1f}", ha="center", color="white", fontsize=10, weight="bold")
ax.set_xticks(range(len(order))); ax.set_xticklabels([lab[c] for c in order], fontsize=8.5)
ax.set_ylim(30, 100); ax.set_ylabel("Unseen-half MuSR accuracy (%)")
ax.set_title("MuSR unseen half: ours (bars, 95% item-bootstrap CI, dots = seeds) vs paper (dashed)", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(out / "unseen_accuracy.png"); plt.close(fig)

# parse rate vs accuracy
fig, ax = plt.subplots(figsize=(5.6, 4.0), dpi=160)
for c in order:
    for sp, mk in (("unseen", "o"), ("seen", "s")):
        x = C[c][sp]
        ax.plot(100 * x["parse_rate"], x["mean"], mk, color=col[c], ms=8, label=f"{lab[c].replace(chr(10), ' ')} ({sp})")
ax.set_xlabel("Generations ending in a parsable ANSWER line (%)"); ax.set_ylabel("Accuracy (%)")
ax.set_title("Accuracy tracks answer-format compliance", fontsize=9)
ax.legend(fontsize=6.5, frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(out / "parse_rate_vs_accuracy.png"); plt.close(fig)
print("figures ->", out)
