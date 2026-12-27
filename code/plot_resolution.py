"""Figure 4: resolution. Mean top-5% attribution mass vs. mean blob count (log scale) per method.

Usage: python code/plot_resolution.py results/resolution.csv paper/figures/12_resolution.png
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

rows = list(csv.DictReader(open(sys.argv[1], newline="")))
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for r in rows:
    x, y = float(r["top5_mass"]), float(r["blobs"])
    ax.scatter(x, y, s=45, zorder=3)
    m = r["method"].split("_")[0]
    ax.annotate(m, (x, y), fontsize=9, xytext=(-16, -12) if m == "M6" else (4, 4), textcoords="offset points")
ax.set_yscale("log")
ax.set_xlabel("top-5% attribution mass (higher = more concentrated)")
ax.set_ylabel("blob count (log scale)")
ax.grid(True, which="major", alpha=0.3)
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=200, bbox_inches="tight")
print("wrote", sys.argv[2])
