"""Result figures, drawn from the saved result files only (no model is run).

Usage (from the repo root):
    python code/make_result_figures.py work/kaggle_fix/ds_new work/kaggle_fix/cpu_out/example_maps.npz paper/figures
DATA_DIR (first argument) supplies the Harvard-Oxford atlas and the preprocessed volumes.
"""
import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

DATA, EXAMPLE, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
R = Path("results")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "savefig.dpi": 250})

NAMES = {"M1": "Grad-CAM (final)", "M2": "Grad-CAM (early)", "M3": "Saliency", "M4": "Integrated Gradients",
         "M5": "SmoothGrad", "M6": "VarGrad", "M7": "LRP", "M8": "Guided Backprop", "M9": "Box occlusion"}
FAMILY = {"M1": "CAM", "M2": "CAM", "M3": "gradient", "M4": "gradient", "M5": "gradient", "M6": "gradient",
          "M7": "propagation", "M8": "propagation", "M9": "perturbation"}
COLOR = {"CAM": "#c44e52", "gradient": "#4c72b0", "propagation": "#55a868", "perturbation": "#8172b3"}
IDS = list(NAMES)
label = lambda m: f"{m}  {NAMES[m]}"  # noqa: E731


def read(name):
    with open(R / name, newline="") as f:
        return list(csv.DictReader(f))


def by_method(rows):
    return {r["method"].split("_")[0]: r for r in rows}


def done(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


faith = {f: by_method([r for r in read("faithfulness_ci_by_fill.csv") if r["fill"] == f]) for f in ("zero", "mean", "blur")}
rand = {r["fill"]: r for r in read("random_order_ci_by_fill.csv")}
per_scan = read("faithfulness_per_scan_fills.csv")
sanity = by_method(read("sanity.csv"))
resolution = by_method(read("resolution.csv"))
masking = by_method(read("method_vs_masking_correlation.csv"))


def scorecard():
    cols = [("Deletion\nzero", "del", "zero"), ("Deletion\nmean", "del", "mean"), ("Deletion\nblur", "del", "blur"),
            ("Insertion\nzero", "ins", "zero"), ("Insertion\nblur", "ins", "blur"),
            ("Weight\nrandom.", "san", None), ("Match with\nmasking", "mask", None),
            ("Blobs per\nmap", "blob", None)]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    good, bad, flat = "#8fd19e", "#f2a6a0", "#e9e9e9"
    for i, m in enumerate(IDS):
        for j, (_, kind, fill) in enumerate(cols):
            if kind in ("del", "ins"):
                key, lo, hi = (("deletion_auc", "del_ci_lo", "del_ci_hi") if kind == "del"
                               else ("insertion_auc", "ins_ci_lo", "ins_ci_hi"))
                v, ref = float(faith[fill][m][key]), rand[fill]
                clear = float(faith[fill][m][hi]) < float(ref[lo]) or float(faith[fill][m][lo]) > float(ref[hi])
                better = v < float(ref[key]) if kind == "del" else v > float(ref[key])
                c, text, alpha = good if better else bad, f"{v:.2f}", 1.0 if clear else 0.35
            elif kind == "san":
                ok = sanity[m]["verdict"].startswith("PASS")
                c, text, alpha = good if ok else bad, ("pass" if ok else "fail") + f"\n{float(sanity[m]['spearman_trained_vs_random']):.2f}", 1.0
            elif kind == "mask":
                v = float(masking[m]["spearman_attr_vs_masking"])
                c, text, alpha = flat, f"{v:.2f}", 1.0
            else:
                v = float(resolution[m]["blobs"])
                c, text, alpha = flat, f"{v:,.0f}", 1.0
            ax.add_patch(Rectangle((j, i), 0.96, 0.92, color=c, alpha=alpha, lw=0))
            ax.text(j + 0.48, i + 0.46, text, ha="center", va="center", fontsize=7)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(IDS), 0)
    ax.set_xticks(np.arange(len(cols)) + 0.48, [c[0] for c in cols], fontsize=7)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(IDS)) + 0.46, [label(m) for m in IDS])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, color=c, alpha=a) for c, a in ((good, 1), (bad, 1), (good, 0.35), (flat, 1))]
    ax.legend(handles, ["better than random / pass", "worse than random / fail", "faint: CIs overlap random",
                        "descriptive only"], ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.01), fontsize=7)
    done(fig, "00_scorecard.png")


def faithfulness():
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.6), sharey=True)
    ypos = np.arange(len(IDS))
    for row, (kind, key, lo, hi) in enumerate((("Deletion", "deletion_auc", "del_ci_lo", "del_ci_hi"),
                                              ("Insertion", "insertion_auc", "ins_ci_lo", "ins_ci_hi"))):
        for col, fill in enumerate(("zero", "mean", "blur")):
            ax, ref = axes[row][col], rand[fill]
            ax.axvspan(float(ref[lo]), float(ref[hi]), color="0.85", lw=0)
            ax.axvline(float(ref[key]), color="0.4", ls=":", lw=1)
            for i, m in enumerate(IDS):
                r = faith[fill][m]
                v = float(r[key])
                ax.errorbar(v, i, xerr=[[v - float(r[lo])], [float(r[hi]) - v]], fmt="o", ms=4.5,
                            color=COLOR[FAMILY[m]], capsize=2, lw=1.3)
            arrow = "lower is better" if row == 0 else "higher is better"
            ax.set_title(f"{kind}, {fill} fill")
            ax.set_xlabel(f"AUC ({arrow})", fontsize=7)
            ax.set_xlim(0, 1)
            if row == 1 and fill == "mean":
                ax.text(0.04, 4, "uninformative:\nall equal\nrandom", fontsize=6.5, style="italic", va="center")
    axes[0][0].set_yticks(ypos, [label(m) for m in IDS])
    axes[0][0].set_ylim(len(IDS) - 0.3, -0.6)
    fig.tight_layout()
    done(fig, "08_faithfulness.png")


def per_scan_distribution():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, fill in zip(axes, ("zero", "mean", "blur")):
        for i, m in enumerate(IDS):
            v = np.array([float(r["deletion_auc"]) for r in per_scan if r["fill"] == fill and r["method"].startswith(m + "_")])
            ax.scatter(v, i + rng.uniform(-0.28, 0.28, v.size), s=4, alpha=0.45, lw=0, color=COLOR[FAMILY[m]])
            ax.plot([np.median(v)] * 2, [i - 0.38, i + 0.38], color="black", lw=1.6)
        ax.axvline(float(rand[fill]["deletion_auc"]), color="0.4", ls=":", lw=1)
        ax.set_title(f"{fill} fill")
        ax.set_xlabel("deletion AUC per scan")
    axes[0].set_yticks(range(len(IDS)), [label(m) for m in IDS])
    axes[0].set_ylim(len(IDS) - 0.4, -0.6)
    fig.tight_layout()
    done(fig, "16_per_scan.png")


def sanity_fig():
    rows = read("sanity_per_scan.csv")
    keys = {k.split("_")[0]: k for k in rows[0]}
    order = sorted(IDS, key=lambda m: float(sanity[m]["spearman_trained_vs_random"]))
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        v = np.array([float(r[keys[m]] or "nan") for r in rows])
        v = v[np.isfinite(v)]
        ok = sanity[m]["verdict"].startswith("PASS")
        c = "#2e8b57" if ok else "#c0392b"
        ax.scatter(v, i + rng.uniform(-0.25, 0.25, v.size), s=5, alpha=0.4, lw=0, color=c)
        mean = float(sanity[m]["spearman_trained_vs_random"])
        ax.plot([mean] * 2, [i - 0.38, i + 0.38], color="black", lw=1.6)
        ax.text(1.04, i, f"{mean:+.2f}  {'pass' if ok else 'FAIL'}", va="center", color=c, fontsize=7.5, fontweight="bold")
    ax.axvline(0, color="0.6", lw=0.8)
    for t in (-0.3, 0.3):
        ax.axvline(t, color="0.3", ls=":", lw=1)
    ax.set_yticks(range(len(order)), [label(m) for m in order])
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Spearman correlation: map from trained model vs map from random weights\n(dots: scans; bar: mean)")
    done(fig, "09_sanity.png")


def resolution_fig():
    order = sorted(IDS, key=lambda m: float(resolution[m]["blobs"]))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, key, title, fmt in ((axes[0], "blobs", "Fragmentation: blobs per map (log scale)", "{:,.0f}"),
                                (axes[1], "top5_mass", "Concentration: mass in top 5% of voxels", "{:.0%}")):
        for i, m in enumerate(order):
            v = float(resolution[m][key])
            ax.barh(i, v, color=COLOR[FAMILY[m]], height=0.7)
            ax.text(v * (1.25 if key == "blobs" else 1) + (0 if key == "blobs" else 0.01), i, fmt.format(v), va="center", fontsize=7)
        ax.set_title(title, fontsize=8.5)
    axes[0].set_xscale("log")
    axes[0].set_xlim(1, 3e5)
    axes[1].set_xlim(0, 0.75)
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_yticks(range(len(order)), [label(m) for m in order])
    axes[0].invert_yaxis()
    fig.legend([Rectangle((0, 0), 1, 1, color=c) for c in COLOR.values()], list(COLOR), ncol=4, frameon=False,
               loc="lower center", bbox_to_anchor=(0.55, -0.05))
    fig.tight_layout()
    done(fig, "12_resolution.png")


def agreement_fig():
    rows = read("agreement.csv")
    cols = [c for c in rows[0] if c in NAMES]
    C = np.array([[float(r[c]) for c in cols] for r in rows])
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    cmap = plt.get_cmap("RdBu_r")
    norm = Normalize(-1, 1)
    n = len(cols)
    for i in range(1, n):
        for j in range(i):
            v = C[i, j]
            side = 0.25 + 0.7 * abs(v) ** 0.5
            ax.add_patch(Rectangle((j - side / 2, i - side / 2), side, side, color=cmap(norm(v)), lw=0))
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.55 else "black")
    ax.add_patch(Rectangle((1.5, 1.5), 4, 4, fill=False, ec="black", lw=1.2, ls="--"))
    ax.text(5.6, 2.3, "gradient family\n(M3 to M6) agree\nwith each other:\n0.83 to 0.99", fontsize=7.5, va="center")
    ax.set_xlim(-0.6, n - 1.4)
    ax.set_ylim(n - 0.5, 0.4)
    ax.set_aspect("equal")
    ax.set_xticks(range(n - 1), cols[:-1])
    ax.set_yticks(range(1, n), [label(m) for m in cols[1:]])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, fraction=0.035, label="Spearman correlation")
    done(fig, "11_agreement.png")


def regions():
    reg = {(r["region"], r["fill"]): r for r in read("region_masking_registered.csv")}
    sen = {(r["region"], r["fill"]): r for r in read("region_masking_sensitivity.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 8.2))
    for ax, fill in zip(axes, ("mean", "zero")):
        names = sorted((k[0] for k in reg if k[1] == fill), key=lambda n: float(reg[n, fill]["effect"]), reverse=True)
        for i, n in enumerate(names):
            v = float(reg[n, fill]["effect"])
            if float(sen[n, fill]["fdr_p"]) < 0.05:
                c = "#c0392b"
            elif float(reg[n, fill]["fdr_p"]) < 0.05:
                c = "#f0a35e"
            else:
                c = "#c8c8c8"
            ax.barh(i, v, color=c, height=0.75)
        ax.axvline(0, color="black", lw=0.6)
        ax.set_yticks(range(len(names)), [n if len(n) < 34 else n[:32] + "..." for n in names], fontsize=5.6)
        ax.set_ylim(len(names) - 0.4, -0.6)
        ax.set_title(f"{fill.capitalize()} fill")
        ax.set_xlabel("drop in target probability when masked")
    fig.legend([Rectangle((0, 0), 1, 1, color=c) for c in ("#c0392b", "#f0a35e", "#c8c8c8")],
               ["passes both nulls", "passes random-voxel null only", "passes neither"], ncol=3, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    done(fig, "10_region_nulls.png")


def atlas_grid():
    atlas_dir = DATA / "atlas/atlas"
    atlas = np.asarray(nib.load(atlas_dir / "HarvardOxford-cort-maxprob-thr25-1mm.nii").dataobj).astype(np.int16)
    grid = np.zeros((160, 192, 160), np.int16)
    src = tuple(slice(max(0, (a - t) // 2), max(0, (a - t) // 2) + min(a, t)) for a, t in zip(atlas.shape, grid.shape))
    dst = tuple(slice(max(0, (t - a) // 2), max(0, (t - a) // 2) + min(a, t)) for a, t in zip(atlas.shape, grid.shape))
    grid[dst] = atlas[src]
    items = sorted((int(e.get("index")), e.text) for e in ET.parse(atlas_dir / "HarvardOxford-Cortical.xml").iter("label"))
    return grid, {name: i + 1 for i, (_, name) in enumerate(items)}


def brain_map(volume):
    """Masking effect of each cortical region painted back onto the brain."""
    grid, ids = atlas_grid()
    rows = read("region_masking_registered.csv")
    views = [(0, 55), (0, 72), (1, 80), (2, 80), (2, 110)]
    view_names = ["sagittal, lateral", "sagittal, medial", "coronal", "axial", "axial, superior"]
    fig, axes = plt.subplots(2, len(views), figsize=(7.2, 3.4))
    cmap = LinearSegmentedColormap.from_list("eff", ["#2b6cb0", "#f7f7f7", "#f6c445", "#e8602c", "#8b0a1a"])
    for row, fill in enumerate(("mean", "zero")):
        effects = {ids[r["region"]]: float(r["effect"]) for r in rows if r["fill"] == fill}
        lut = np.full(int(grid.max()) + 1, np.nan)
        for k, v in effects.items():
            lut[k] = v
        vals = lut[grid]
        vmax = max(effects.values())
        norm = TwoSlopeNorm(vcenter=vmax * 0.25, vmin=-vmax * 0.25, vmax=vmax)
        for col, (axis, idx) in enumerate(views):
            ax = axes[row][col]
            bg = np.take(volume, idx, axis=axis).T
            ov = np.ma.masked_invalid(np.take(vals, idx, axis=axis).T)
            ax.imshow(bg, origin="lower", cmap="gray")
            ax.imshow(np.ma.masked_where(bg == 0, ov), origin="lower", cmap=cmap, norm=norm, alpha=0.85, interpolation="nearest")
            ax.axis("off")
            if row == 0:
                ax.set_title(view_names[col], fontsize=7.5, fontweight="normal")
        cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=axes[row], fraction=0.015, pad=0.01)
        cb.set_label(f"{fill} fill\nprobability drop", fontsize=7)
        cb.ax.tick_params(labelsize=6)
    done(fig, "17_region_brain.png")


def methods_example():
    data = np.load(EXAMPLE)
    v = data["volume"]
    brain = v > 0
    z = v.shape[0] // 2
    ys, xs = np.where(brain[z].T)
    fig, axes = plt.subplots(3, 3, figsize=(6.8, 6.3))
    cmap = plt.get_cmap("inferno")
    for ax, m in zip(axes.ravel(), IDS):
        a = np.abs(data[next(k for k in data.files if k.startswith(m + "_"))]).astype(np.float32)
        ax.imshow(v[z].T, origin="lower", cmap="gray")
        ax.axis("off")
        ax.set_xlim(xs.min() - 8, xs.max() + 8)
        ax.set_ylim(ys.min() - 8, ys.max() + 8)
        if a.sum() == 0:
            ax.set_title(f"{label(m)}\nempty: nothing survives the ReLU", fontsize=7.5)
            continue
        outside = a[~brain].sum() / a.sum()
        smooth = m not in ("M1", "M2", "M9")
        s = gaussian_filter(a, 1.5)[z] if smooth else a[z]
        s = np.where(brain[z], s, 0)
        s = np.clip(s / max(np.percentile(s[brain[z]], 99.5), 1e-12), 0, 1).T
        rgba = cmap(s)
        rgba[..., 3] = np.clip(s * 1.3, 0, 0.85)
        ax.imshow(rgba, origin="lower", interpolation="nearest")
        ax.set_title(f"{label(m)}\n{outside:.0%} of attribution outside brain", fontsize=7.5)
    fig.tight_layout()
    fig.colorbar(plt.cm.ScalarMappable(Normalize(0, 1), cmap), ax=axes, fraction=0.025, pad=0.02,
                 label="absolute attribution (scaled per panel)")
    done(fig, "15_methods_example.png")


scorecard()
faithfulness()
per_scan_distribution()
sanity_fig()
resolution_fig()
agreement_fig()
regions()
volume = np.load(EXAMPLE)["volume"]
brain_map(volume)
methods_example()
