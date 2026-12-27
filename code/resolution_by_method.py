"""Mean top-5% attribution mass and 95th-percentile 6-connected blob count per method, over all scans.

Usage: python code/resolution_by_method.py <explanations_dir> <out.csv>
"""
import csv, glob, os, sys
from multiprocessing import Pool

import numpy as np
from scipy import ndimage


def one(path):
    a = np.abs(np.load(path))
    k = max(int(0.05 * a.size), 1)
    thr = np.partition(a.ravel(), -k)[-k]
    mass = float(a[a >= thr].sum() / (a.sum() + 1e-12))
    blobs = int(ndimage.label(a >= np.percentile(a, 95))[1])
    method = os.path.basename(path).split("__")[1].split("_")[0]
    return method, mass, blobs


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    files = [f for f in sorted(glob.glob(os.path.join(src, "*__M*.npy"))) if "randomized" not in f]
    with Pool(4) as p:
        res = p.map(one, files)
    rows = {}
    for m, mass, b in res:
        rows.setdefault(m, []).append((mass, b))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n_maps", "top5_mass_mean", "blob_count_mean", "blob_count_median"])
        for m in sorted(rows):
            v = np.array(rows[m])
            w.writerow([m, len(v), round(v[:, 0].mean(), 4), round(v[:, 1].mean(), 1), float(np.median(v[:, 1]))])
