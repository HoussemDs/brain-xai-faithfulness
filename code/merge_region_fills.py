"""Merge the mean-fill and zero-fill region results.

Writes, for each null, BH-FDR pooled over all 96 region-by-fill tests (and per fill over 48),
then the method-vs-masking Spearman correlation on the zero-fill effect.

Usage:
    python code/merge_region_fills.py results <mean results dir> <zero results dir>
"""
import csv
import math
import random
import sys


PERMS = 10000


def bh(pvals):
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    q = [0.0] * n
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        v = min(prev, pvals[i] * n / rank)
        q[i] = v
        prev = v
    return q


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def pearson(x, y):
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    out, mean_dir, zero_dir = sys.argv[1:4]
    for null in ("registered", "sensitivity"):
        rows = read(f"{mean_dir}/region_{null}_mean.csv") + read(f"{zero_dir}/region_{null}_zero.csv")
        assert len(rows) == 96, len(rows)
        for r, q in zip(rows, bh([float(r["raw_p"]) for r in rows])):
            r["fdr_p"] = f"{q:.6g}"
        for fill in ("mean", "zero"):
            g = [r for r in rows if r["fill"] == fill]
            for r, q in zip(g, bh([float(r["raw_p"]) for r in g])):
                r["fdr_p_perfill"] = f"{q:.6g}"
            print(null, fill, "pooled", sum(float(r["fdr_p"]) < 0.05 for r in g),
                  "perfill", sum(float(r["fdr_p_perfill"]) < 0.05 for r in g))
        write(f"{out}/region_masking_{null}.csv", list(rows[0]), [list(r.values()) for r in rows])

    eff = {r["region"]: float(r["effect"]) for r in rows if r["fill"] == "zero"}
    scores = read(f"{out}/method_region_scores.csv")
    y = [eff[r["region"]] for r in scores]
    rng = random.Random(0)
    table = []
    for m in [k for k in scores[0] if k != "region"]:
        x = [float(r[m]) for r in scores]
        rho = spearman(x, y)
        perm = y[:]
        hits = 0
        for _ in range(PERMS):
            rng.shuffle(perm)
            hits += abs(spearman(x, perm)) >= abs(rho)
        table.append([m, f"{rho:.3f}", f"{(hits + 1) / (PERMS + 1):.4f}"])
        print(*table[-1])
    write(f"{out}/method_vs_masking_correlation.csv",
          ["method", "spearman_attr_vs_masking", "perm_p_two_sided"], table)


if __name__ == "__main__":
    main()
