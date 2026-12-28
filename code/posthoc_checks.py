"""Post-hoc (exploratory) checks, run on CPU after the registered analyses.

1. train     accuracy of the explained classifier on its own training scans
2. flat      why mean-fill insertion is flat: target probability along the curve
3. regions   per-child bootstrap CIs for the candidate-region masking effects
4. layer     early Grad-CAM one block deeper (conv_3), next to conv_2

Usage: python code/posthoc_checks.py DATA_DIR HEAD.pt OUT_DIR
DATA_DIR holds manifest.csv, preproc/, features/, atlas/atlas/, weights/weights/.
"""
import copy
import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from captum.attr import LayerAttribution, LayerGradCam
from scipy.stats import spearmanr

from sfcn import AgeSFCN, load_pretrained_feature_extractor

torch.set_num_threads(8)
DATA, HEAD, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
FRACTIONS = (0.0, 0.05, 0.1, 0.2, 0.3)

rows = list(csv.DictReader(open(DATA / "manifest.csv")))
median = np.median([float(r["age"]) for r in rows])
scans = [r["scan_id"] for r in rows]
child = np.array([r["child_id"] for r in rows])
y = np.array([int(float(r["age"]) > median) for r in rows])

model = AgeSFCN(load_pretrained_feature_extractor(DATA / "weights/weights/sfcn_brainage.p"))
model.head.load_state_dict(torch.load(HEAD, map_location="cpu"))
model.eval()


def load(scan):
    return torch.from_numpy(np.load(DATA / "preproc" / f"{scan}.npy").astype(np.float32))[None, None]


@torch.no_grad()
def prob(x, target):
    return torch.softmax(model(x), -1)[0, target].item()


def ci_by_child(values, ids, n_boot=10000):
    groups = [values[ids == c] for c in np.unique(ids)]
    rng = np.random.default_rng(0)
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
             for _ in range(n_boot)]
    return (values.mean(), *np.percentile(means, [2.5, 97.5]))


def save(name, header, data):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(data)


# 1. training accuracy
with torch.no_grad():
    feats = np.stack([np.load(DATA / "features" / f"{s}.npy") for s in scans]).astype(np.float32)
    p = torch.softmax(model.head(torch.from_numpy(feats)), -1).numpy()
pred = p.argmax(1)
print(f"TRAIN accuracy {(pred == y).mean():.4f} ({(pred == y).sum()}/{len(y)}) | "
      f"median target prob {np.median(p[np.arange(len(y)), y]):.4f}", flush=True)


# 2. mean-fill insertion with a random voxel order
def curve(x, order, target, fill, mode):
    pts = []
    for frac in FRACTIONS:
        idx = torch.from_numpy(order[:int(round(frac * order.size))].copy())
        base = x if mode == "deletion" else torch.full_like(x, fill)
        src = torch.full_like(x, fill) if mode == "deletion" else x
        v = base.clone()
        v.view(-1)[idx] = src.view(-1)[idx]
        pts.append(prob(v, target))
    return pts


def auc(pts):
    return np.trapezoid(pts, FRACTIONS) / FRACTIONS[-1]


ones = torch.ones(1, 1, 160, 192, 160)
print(f"FLAT uniform-ones volume: P(class0)={prob(ones, 0):.6f} P(class1)={prob(ones, 1):.6f}", flush=True)
x = load(scans[0])
brain_mean = float(x[x > 0].mean())
order = np.random.default_rng(0).permutation(x.numel())
print(f"FLAT {scans[0]} brain mean {brain_mean:.6f} target {y[0]} insertion probs "
      f"{[round(v, 6) for v in curve(x, order, y[0], brain_mean, 'insertion')]}", flush=True)

# 3. candidate regions
atlas_dir = DATA / "atlas/atlas"
atlas = np.asarray(nib.load(atlas_dir / "HarvardOxford-cort-maxprob-thr25-1mm.nii").dataobj).astype(np.int16)
grid = np.zeros((160, 192, 160), np.int16)
src = tuple(slice(max(0, (a - t) // 2), max(0, (a - t) // 2) + min(a, t)) for a, t in zip(atlas.shape, grid.shape))
dst = tuple(slice(max(0, (t - a) // 2), max(0, (t - a) // 2) + min(a, t)) for a, t in zip(atlas.shape, grid.shape))
grid[dst] = atlas[src]
items = sorted((int(e.get("index")), e.text) for e in ET.parse(atlas_dir / "HarvardOxford-Cortical.xml").iter("label"))
ids = {name: i + 1 for i, (_, name) in enumerate(items)}
targets = [("Precentral Gyrus", "mean"), ("Superior Parietal Lobule", "mean"),
           ("Middle Frontal Gyrus", "mean"), ("Subcallosal Cortex", "zero")]
drops = np.zeros((len(targets), len(scans)))
for j, s in enumerate(scans):
    x = load(s)
    base = prob(x, y[j])
    for k, (name, fill) in enumerate(targets):
        m = torch.from_numpy(grid == ids[name])[None, None]
        v = x.masked_fill(m, 0.0 if fill == "zero" else float(x[m].mean()))
        drops[k, j] = base - prob(v, y[j])
    if j % 16 == 15:
        print(f"regions {j + 1}/{len(scans)}", flush=True)
save("region_drops_per_scan.csv", ["scan", "child"] + [f"{n} ({f})" for n, f in targets],
     [[s, child[j], *drops[:, j]] for j, s in enumerate(scans)])
summary = []
for k, (name, fill) in enumerate(targets):
    mean, lo, hi = ci_by_child(drops[k], child)
    summary.append([name, fill, mean, lo, hi])
    print(f"REGION {name} ({fill}) effect {mean:.4f} CI [{lo:.4f}, {hi:.4f}]", flush=True)
save("region_candidate_ci.csv", ["region", "fill", "effect", "ci_lo", "ci_hi"], summary)

# 4. early Grad-CAM, conv_2 versus conv_3
random_model = copy.deepcopy(model)
torch.manual_seed(0)
for mod in random_model.modules():
    if hasattr(mod, "reset_parameters"):
        mod.reset_parameters()
random_model.eval()


def gradcam(net, layer, x, target):
    a = LayerGradCam(net, getattr(net.feature_extractor, layer)).attribute(x, target=target, relu_attributions=True)
    return LayerAttribution.interpolate(a, x.shape[2:]).detach().abs().sum(1)[0].numpy().astype(np.float32)


out = []
for j, s in enumerate(scans):
    x, t = load(s), int(y[j])
    blur = None
    for layer in ("conv_3", "conv_2"):
        a = gradcam(model, layer, x, t)
        r = spearmanr(a.ravel(), gradcam(random_model, layer, x, t).ravel())[0]
        if layer == "conv_2":  # already reported; only its sanity value, as a reproduction check
            out.append([s, child[j], layer, "", "", "", r])
            continue
        order = np.argsort(-a.ravel())
        if blur is None:
            from scipy.ndimage import gaussian_filter
            blur = torch.from_numpy(gaussian_filter(x[0, 0].numpy(), 4.0, mode="nearest"))[None, None]
        for name, fill in (("zero", 0.0), ("mean", float(x[x > 0].mean())), ("blur", None)):
            res = {}
            for mode in ("deletion", "insertion"):
                if fill is not None:
                    res[mode] = auc(curve(x, order, t, fill, mode))
                    continue
                pts = []
                for frac in FRACTIONS:
                    idx = torch.from_numpy(order[:int(round(frac * order.size))].copy())
                    base, other = (x, blur) if mode == "deletion" else (blur, x)
                    v = base.clone()
                    v.view(-1)[idx] = other.view(-1)[idx]
                    pts.append(prob(v, t))
                res[mode] = auc(pts)
            out.append([s, child[j], layer, name, res["deletion"], res["insertion"], r])
    save("gradcam_layer_per_scan.csv", ["scan", "child", "layer", "fill", "deletion_auc", "insertion_auc",
                                        "spearman_vs_random"], out)
    if j % 8 == 7:
        print(f"layer {j + 1}/{len(scans)}", flush=True)

for layer in ("conv_2", "conv_3"):
    r = np.array([o[6] for o in out if o[2] == layer and o[3] in ("", "zero")])
    print(f"LAYER {layer} sanity spearman {np.nanmean(r):.4f} (defined {np.isfinite(r).sum()}/{len(r)})")
for name in ("zero", "mean", "blur"):
    sel = [o for o in out if o[2] == "conv_3" and o[3] == name]
    ids_ = np.array([o[1] for o in sel])
    for col, label in ((4, "deletion"), (5, "insertion")):
        mean, lo, hi = ci_by_child(np.array([o[col] for o in sel]), ids_)
        print(f"LAYER conv_3 {name} {label} {mean:.3f} CI [{lo:.3f}, {hi:.3f}]")
print("DONE")
