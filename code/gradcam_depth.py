"""Post-hoc (exploratory): Grad-CAM at every block, and why early maps come out empty.

For each scan one forward/backward pass gives the signed Grad-CAM map of all six blocks
(before the ReLU). Faithfulness is computed for the blocks not already scored (conv_0,
conv_1, conv_4) and for the absolute value of the signed conv_2 map.
Group-mean maps (each map scaled to a maximum of 1) are saved per age group.

Usage: python code/gradcam_depth.py DATA_DIR HEAD.pt OUT_DIR   (run from the repo root)
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).parent))
# reuse the model, data and helpers of posthoc_checks.py without running its analyses
src = (Path(__file__).parent / "posthoc_checks.py").read_text()
exec(src.split("# 1. training accuracy")[0])
exec("def curve" + src.split("def curve")[1].split("ones = torch.ones")[0])

BLOCKS = [f"conv_{i}" for i in range(6)]


def signed_maps(x, target):
    acts, h = [], x
    for name in BLOCKS:
        h = getattr(model.feature_extractor, name)(h if h.requires_grad else h.requires_grad_(True))
        acts.append(h)
    logp = F.log_softmax(model.head(h), -1)
    logits = model.head(h)
    grads = torch.autograd.grad(logits[0, target], acts)  # captum differentiates the model output (logit)
    return [(g.mean((2, 3, 4), keepdim=True) * a).sum(1)[0].detach() for a, g in zip(acts, grads)]


def upsample(m):
    return F.interpolate(m[None, None], size=(160, 192, 160), mode="nearest")[0, 0].numpy()


def blurred_curve(x, order, t, blur, mode):
    pts = []
    for frac in FRACTIONS:
        idx = torch.from_numpy(order[:int(round(frac * order.size))].copy())
        base, other = (x, blur) if mode == "deletion" else (blur, x)
        v = base.clone()
        v.view(-1)[idx] = other.view(-1)[idx]
        pts.append(prob(v, t))
    return pts


stats, faith, means = [], [], {}
for j, s in enumerate(scans):
    x, t = load(s), int(y[j])
    maps = signed_maps(x.clone(), t)
    for name, m in zip(BLOCKS, maps):
        pos = m.clamp(min=0)
        stats.append([s, child[j], t, name, int(pos.max() == 0), float((m > 0).float().mean())])
        if pos.max() > 0:
            key = f"{name}_class{t}"
            acc = means.setdefault(key, [np.zeros(tuple(m.shape)), 0])
            acc[0] += (pos / pos.max()).numpy()
            acc[1] += 1
    save("depth_maps_stats.csv", ["scan", "child", "older", "block", "empty", "positive_fraction"], stats)
    np.savez_compressed(OUT / "depth_group_means.npz", **{k: v[0] / v[1] for k, v in means.items()})

    blur = torch.from_numpy(gaussian_filter(x[0, 0].numpy(), 4.0, mode="nearest"))[None, None]
    mean_fill = float(x[x > 0].mean())
    for variant, m in (("conv_0", maps[0].clamp(min=0)), ("conv_1", maps[1].clamp(min=0)),
                       ("conv_4", maps[4].clamp(min=0)), ("conv_2_abs", maps[2].abs())):
        order = np.argsort(-upsample(m).ravel())
        faith.append([s, child[j], variant,
                      auc(curve(x, order, t, 0.0, "deletion")), auc(curve(x, order, t, 0.0, "insertion")),
                      auc(curve(x, order, t, mean_fill, "deletion")),
                      auc(blurred_curve(x, order, t, blur, "deletion")),
                      auc(blurred_curve(x, order, t, blur, "insertion"))])
    save("depth_faithfulness_per_scan.csv",
         ["scan", "child", "variant", "zero_deletion", "zero_insertion", "mean_deletion",
          "blur_deletion", "blur_insertion"], faith)
    print(f"depth {j + 1}/{len(scans)}", flush=True)
print("DONE")
