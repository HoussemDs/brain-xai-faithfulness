"""Sex decoding from the frozen features (decision log D11): L2 logistic regression (C=1) on
standardized features, stratified 5-fold CV, one scan per child, 1000 label permutations.

Usage: python code/sex_decoding.py <features dir> data/manifest.csv
"""
import csv
import sys

import numpy as np


def fit_predict(Xtr, ytr, Xte, C=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    # exact reduction: the L2 solution lies in the row space of the training data
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    Z = np.c_[A @ Vt.T, np.ones(len(A))]
    pen = np.r_[np.ones(len(Vt)), 0.0] / C
    w = np.zeros(Z.shape[1])

    def loss(w):
        t = Z @ w
        return np.sum(np.logaddexp(0, t) - ytr * t) + 0.5 * np.sum(pen * w * w)

    for _ in range(100):
        p = 0.5 * (1 + np.tanh(0.5 * (Z @ w)))
        g = Z.T @ (p - ytr) + pen * w
        if np.abs(g).max() < 1e-4:
            break
        step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + np.diag(pen) + 1e-10 * np.eye(len(w)), g)
        a, f = 1.0, loss(w)
        while loss(w - a * step) > f and a > 1e-3:
            a /= 2
        w -= a * step
    return (np.c_[B @ Vt.T, np.ones(len(B))] @ w > 0).astype(int)


def cv_accuracy(X, y, seed=0):
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), int)
    for c in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == c))
        fold[idx] = np.arange(len(idx)) % 5
    hit = sum((fit_predict(X[fold != k], y[fold != k], X[fold == k]) == y[fold == k]).sum() for k in range(5))
    return hit / len(y)


if __name__ == "__main__":
    with open(sys.argv[2], newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({r["child_id"] for r in rows}) == len(rows) == 96
    X = np.stack([np.load(f"{sys.argv[1]}/{r['scan_id']}.npy").ravel() for r in rows]).astype(np.float64)
    y = np.array([int(float(r["sex"])) for r in rows])
    acc = cv_accuracy(X, y)
    # repeat the split 20 times so the number does not rest on one partition
    reps = [cv_accuracy(X, y, s) for s in range(20)]
    rng = np.random.default_rng(1)
    null = [cv_accuracy(X, rng.permutation(y)) for _ in range(1000)]
    p = (1 + sum(v >= acc for v in null)) / (len(null) + 1)
    print(f"accuracy {acc:.3f} | 20 splits mean {np.mean(reps):.3f} sd {np.std(reps):.3f} | permutation p {p:.3f}")
