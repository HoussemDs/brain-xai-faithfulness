# Draws the methods example figure (paper/figures/15_methods_example.png): one scan, all nine methods, mid-sagittal slice.
# Usage: python code/make_fig_methods_example.py <example_maps.npz> <output.png>
# The npz holds the preprocessed volume ("volume") and the nine attribution maps of CL_DEV_023.
# Brain = voxels with non-zero intensity after brain extraction. Overlay = top 10% of |attribution| among brain voxels in the slice.
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data, out = np.load(sys.argv[1]), sys.argv[2]
names = {
    "M1": "M1 Grad-CAM (final)", "M2": "M2 Grad-CAM (early)", "M3": "M3 Saliency",
    "M4": "M4 Integrated Gradients", "M5": "M5 SmoothGrad", "M6": "M6 VarGrad",
    "M7": "M7 LRP", "M8": "M8 Guided Backprop", "M9": "M9 box occlusion",
}
v = data["volume"]
brain = v > 0
z = v.shape[0] // 2
sl_brain = brain[z]
ys, xs = np.where(sl_brain.T)
pad = 8
y0, y1, x0, x1 = ys.min() - pad, ys.max() + pad, xs.min() - pad, xs.max() + pad

fig, axes = plt.subplots(2, 5, figsize=(11, 4.9))
for ax in axes.ravel():
    ax.axis("off")
for ax, key in zip(axes.ravel(), names):
    a = np.abs(data[next(k for k in data.files if k.startswith(key + "_"))])
    ax.imshow(v[z].T, origin="lower", cmap="gray")
    if a.sum() == 0:  # early Grad-CAM can be empty after its ReLU
        ax.set_title(f"{names[key]}\nempty map for this scan", fontsize=8)
    else:
        outside = a[~brain].sum() / a.sum()
        s = a[z]
        thr = np.percentile(s[sl_brain], 90)
        m = np.ma.masked_where(~(s >= thr) | ~sl_brain, s).T
        ax.imshow(m, origin="lower", cmap="YlOrRd", vmin=thr, vmax=s[sl_brain].max(), alpha=0.85)
        ax.set_title(f"{names[key]}\n{outside*100:.0f}% of attribution outside brain", fontsize=8)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
fig.tight_layout()
fig.savefig(out, dpi=200, bbox_inches="tight")
