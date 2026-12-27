"""Figure 5: pairwise cross-method agreement (Spearman, 48 region-level attribution scores per method).

Usage: python code/plot_agreement.py results/method_region_scores.csv paper/figures/11_agreement.png
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

rows = list(csv.DictReader(open(sys.argv[1], newline="")))
cols = [c for c in rows[0] if c != "region"]
X = np.array([[float(r[c]) for c in cols] for r in rows])
n = len(cols)
C = np.eye(n)
for i in range(n):
    for j in range(i + 1, n):
        C[i, j] = C[j, i] = spearmanr(X[:, i], X[:, j])[0]
labels = [c.split("_")[0] for c in cols]

fig, ax = plt.subplots(figsize=(6.6, 5.4))
im = ax.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(n), labels, fontsize=9)
ax.set_yticks(range(n), labels, fontsize=9)
for i in range(n):
    for j in range(n):
        ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(C[i, j]) > 0.6 else "black")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label("Spearman correlation")
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=200, bbox_inches="tight")
print("wrote", sys.argv[2], "mean off-diagonal", round(float(C[np.triu_indices(n, 1)].mean()), 3))
