"""Exploratory check: does mutual information (MI) find cross-method agreement that Spearman misses?

For each of the 36 method pairs, MI (kNN estimator, k=3) is computed between the two methods' 48
region-level attribution scores after rank-transforming each to [0, 1]. A permutation null (1,000 shuffles)
gives a p-value per pair. Spearman is reported alongside. Exploratory only: Spearman is the registered
agreement measure (H3).

Usage: python code/mutual_information_agreement.py results/method_region_scores.csv \
           results/method_agreement_mutual_information.csv
"""
import csv
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.feature_selection import mutual_info_regression

rows = list(csv.DictReader(open(sys.argv[1], newline="")))
cols = [c for c in rows[0] if c != "region"]
X = np.array([[float(r[c]) for c in cols] for r in rows])
R = np.stack([(rankdata(X[:, j]) - 0.5) / len(X) for j in range(X.shape[1])], axis=1)
labels = [c.split("_")[0] for c in cols]
rng = np.random.default_rng(0)
NPERM = 1000

def mi(a, b):
    return float(mutual_info_regression(a.reshape(-1, 1), b, n_neighbors=3, random_state=0)[0])

out = []
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        obs = mi(R[:, i], R[:, j])
        null = np.array([mi(R[:, i], rng.permutation(R[:, j])) for _ in range(NPERM)])
        p = (1 + (null >= obs).sum()) / (NPERM + 1)
        out.append((labels[i], labels[j], round(obs, 3), round(float(null.mean()), 3), round(p, 4),
                    round(float(spearmanr(X[:, i], X[:, j])[0]), 3)))
        print(out[-1], flush=True)

with open(sys.argv[2], "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method_a", "method_b", "mi", "mi_null_mean", "mi_perm_p", "spearman"])
    w.writerows(out)
mi_v = np.array([o[2] for o in out]); sp = np.abs(np.array([o[5] for o in out]))
print("corr(MI, |Spearman|) over 36 pairs: %.3f" % spearmanr(mi_v, sp)[0])
print("pairs with MI p<0.05: %d / 36; with |Spearman| < 0.3 and MI p<0.05: %d" % (
    sum(o[4] < 0.05 for o in out), sum(o[4] < 0.05 and abs(o[5]) < 0.3 for o in out)))
