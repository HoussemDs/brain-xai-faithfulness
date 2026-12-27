"""Exploratory depth profile of age information in the frozen SFCN, beyond plain accuracy.

For each of the six convolutional blocks (blocks 1-6 = conv_0..conv_5 in the module names) the block's
activations are average-pooled to the 5x6x5 grid of the last block, then a linear probe is evaluated with
10x repeated 5-fold child-grouped stratified CV: accuracy, balanced accuracy, ROC AUC, plus Ridge on
continuous age (R2 and Spearman between out-of-fold prediction and age). Paired bootstrap over children
gives 95% CIs for AUC and for AUC differences between blocks.

Usage (run from the repo root):
    python code/layer_probe_metrics.py --out results/layer_probe_metrics.csv
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from sfcn import load_pretrained_feature_extractor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="data/manifest.csv")
ap.add_argument("--preproc", default="prep_output/preproc", help="volumes from preprocess.py")
ap.add_argument("--weights", default="weights/sfcn_brainage.p")
ap.add_argument("--cache", default=None, help="optional .npz cache path for pooled block features")
ap.add_argument("--out", required=True)
ap.add_argument("--repeats", type=int, default=10)
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()

import csv  # noqa: E402

rows = list(csv.DictReader(open(a.manifest, newline="")))
sid = [r["scan_id"] for r in rows]
age = np.array([float(r["age"]) for r in rows])
groups = np.array([r["child_id"] for r in rows])
y = (age >= np.median(age)).astype(int)
print("n =", len(sid), "older =", int(y.sum()), "median age =", round(float(np.median(age)), 3))

if a.cache and os.path.exists(a.cache):
    feats = dict(np.load(a.cache))
else:
    torch.set_num_threads(os.cpu_count() or 4)
    fe = load_pretrained_feature_extractor(a.weights, "cpu", freeze=True)
    names = [n for n, _ in fe.named_children()]  # conv_0 .. conv_5
    feats = {n: [] for n in names}
    with torch.no_grad():
        for k, s in enumerate(sid):
            x = torch.from_numpy(np.load(os.path.join(a.preproc, s + ".npy")).astype(np.float32))[None, None]
            for n, m in fe.named_children():
                x = m(x)
                feats[n].append(F.adaptive_avg_pool3d(x, (5, 6, 5)).flatten().numpy())
            print("features", k + 1, "/", len(sid), flush=True)
    feats = {n: np.stack(v) for n, v in feats.items()}
    if a.cache:
        np.savez(a.cache, **feats)

blocks = sorted(feats)
res, oof_mean = [], {}
for b in blocks:
    X = feats[b]
    accs, bals, aucs, r2s, sps = [], [], [], [], []
    scores = np.zeros((a.repeats, len(y)))
    for rep in range(a.repeats):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=rep)
        d = np.zeros(len(y)); p = np.zeros(len(y)); ag = np.zeros(len(y))
        for tr, te in cv.split(X, y, groups):
            clf = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
            d[te] = clf.decision_function(X[te]); p[te] = clf.predict(X[te])
            ag[te] = Ridge().fit(X[tr], age[tr]).predict(X[te])
        scores[rep] = d
        accs.append((p == y).mean()); bals.append(balanced_accuracy_score(y, p))
        aucs.append(roc_auc_score(y, d)); sps.append(spearmanr(ag, age)[0])
        r2s.append(1 - ((age - ag) ** 2).sum() / ((age - age.mean()) ** 2).sum())
    oof_mean[b] = scores.mean(0)
    res.append(dict(block=b, features=X.shape[1],
                    accuracy=np.mean(accs), accuracy_sd=np.std(accs, ddof=1),
                    balanced_accuracy=np.mean(bals), auc=np.mean(aucs), auc_sd=np.std(aucs, ddof=1),
                    age_r2=np.mean(r2s), age_spearman=np.mean(sps)))
    print(res[-1], flush=True)

rng = np.random.default_rng(0)
idx = [rng.integers(0, len(y), len(y)) for _ in range(a.boot)]
def boot_auc(sc):
    out = []
    for i in idx:
        if len(np.unique(y[i])) < 2:
            continue
        out.append(roc_auc_score(y[i], sc[i]))
    return np.percentile(out, [2.5, 97.5])
for r in res:
    lo, hi = boot_auc(oof_mean[r["block"]]); r["auc_ci_lo"], r["auc_ci_hi"] = lo, hi

def diff_ci(b1, b2):
    d = []
    for i in idx:
        if len(np.unique(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], oof_mean[b1][i]) - roc_auc_score(y[i], oof_mean[b2][i]))
    return roc_auc_score(y, oof_mean[b1]) - roc_auc_score(y, oof_mean[b2]), *np.percentile(d, [2.5, 97.5])

with open(a.out, "w", newline="") as f:
    cols = ["block", "features", "accuracy", "accuracy_sd", "balanced_accuracy", "auc", "auc_sd",
            "auc_ci_lo", "auc_ci_hi", "age_r2", "age_spearman"]
    w = csv.writer(f); w.writerow(cols)
    for r in res:
        w.writerow([r[c] if isinstance(r[c], str) else round(float(r[c]), 4) for c in cols])
    print("paired AUC differences (rep-averaged OOF scores, bootstrap over children):")
    for b1, b2 in [("conv_5", "conv_1"), ("conv_5", "conv_2"), ("conv_5", "conv_0")]:
        dd = diff_ci(b1, b2)
        print(f"  {b1} - {b2}: {dd[0]:+.3f} [{dd[1]:+.3f}, {dd[2]:+.3f}]")
