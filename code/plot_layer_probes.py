"""Figure 7: depth profile of the linear probe (exploratory), blocks 1-6 = conv_0..conv_5.

Usage: python code/plot_layer_probes.py results/layer_probe_metrics.csv paper/figures/14_layer_probes.png
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

rows = list(csv.DictReader(open(sys.argv[1], newline="")))
x = list(range(1, len(rows) + 1))
auc = [float(r["auc"]) for r in rows]
lo = [float(r["auc"]) - float(r["auc_ci_lo"]) for r in rows]
hi = [float(r["auc_ci_hi"]) - float(r["auc"]) for r in rows]
acc = [float(r["accuracy"]) for r in rows]
fig, ax = plt.subplots(figsize=(6, 2.6))
ax.errorbar(x, auc, yerr=[lo, hi], fmt="o-", color="#4C72B0", capsize=3, label="ROC AUC (95% CI over children)")
ax.plot(x, acc, "s--", color="#999999", label="accuracy")
ax.axhline(0.5, color="r", ls=":", lw=1, label="chance")
ax.set_xticks(x, [f"block {i}\n(conv_{i-1})" for i in x], fontsize=8)
ax.set_ylabel("probe performance")
ax.set_ylim(0.25, 0.92)
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=200, bbox_inches="tight")
print("wrote", sys.argv[2])
