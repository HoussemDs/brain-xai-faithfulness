"""QC contact sheet: mid-sagittal slice of every preprocessed volume, sized to fill one page.

Usage: python code/make_fig_qc_sheet.py <preproc dir> <output.png>
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ids = [r["scan_id"] for r in csv.DictReader(open("data/manifest.csv", newline=""))]
fig, axes = plt.subplots(12, 8, figsize=(6.5, 8.8))
for ax in axes.ravel():
    ax.axis("off")
for ax, sid in zip(axes.ravel(), ids):
    v = np.load(f"{sys.argv[1]}/{sid}.npy")
    ax.imshow(v[v.shape[0] // 2].T, origin="lower", cmap="gray")
    ax.set_title(sid, fontsize=7, pad=2)
fig.subplots_adjust(left=0, right=1, bottom=0.005, top=0.98, wspace=0.04, hspace=0.22)
fig.savefig(sys.argv[2], dpi=250)
print("wrote", sys.argv[2], len(ids), "scans")
