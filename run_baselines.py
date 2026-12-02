#!/usr/bin/env python3
"""
Section 7.3: one-parameter baselines t = 0 and t = 1.

For t in {0, 1}, the distance between two shapes F, G is
    d_B(Dgm_k(F^t), Dgm_k(G^t)),   F^t = (1 - t) F_1 + t F_2,
that is, persistence of F_1 = x alone (t = 0) or of F_2 = y alone (t = 1),
on the same bifiltration files used by the CMD and MD runs.

The diagram of every shape is computed once for each t and k with
Bifiltration.diagram of ../cost_experiment/run_cmd.py, and the bottleneck
distance with bottleneck of the same file: these are exactly the evaluations
d(0) and d(1) performed by the CMD runs, so the CMD lower bound must be at
least max(d(0), d(1)) on every pair; the script checks it.

Then it prints bull's eye and one-shot accuracy for t = 0, t = 1, MD and CMD,
with the functions of make_results.py; MD and CMD are read from
../results/retrieval_results.csv.

Output: a single file, ../results/retrieval_baselines.csv, one row per
(t, pair, degree), with columns method (t0 or t1), pair_id, i, j, class_i,
class_j, dim, distance. No other file is written.

Usage (from this folder, conda environment with GUDHI):
  python run_baselines.py
"""
import sys
sys.dont_write_bytecode = True   # no __pycache__ in this folder or in ../cost_experiment

import argparse
import csv
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cost_experiment"))
from run_cmd import Bifiltration, bottleneck             # noqa: E402
from make_results import bullseye, one_shot, read_results  # noqa: E402

TS = {"t0": 0.0, "t1": 1.0}
DIMS = [0, 1]
FIELDS = ["method", "pair_id", "i", "j", "class_i", "class_j", "dim", "distance"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_retrieval")
    ap.add_argument("--results", default="../results/retrieval_results.csv")
    ap.add_argument("--out", default="../results/retrieval_baselines.csv")
    args = ap.parse_args()

    with open(os.path.join(args.data, "shapes.csv")) as fh:
        shapes = list(csv.DictReader(fh))
    with open(os.path.join(args.data, "pairs.csv")) as fh:
        pairs = list(csv.DictReader(fh))
    labels = np.array([int(s["class"]) for s in shapes])
    n, n_classes = len(shapes), int(labels.max()) + 1

    # step 1: one diagram per shape, t and degree
    t0 = time.perf_counter()
    dgm = {}
    for s in shapes:
        bif = Bifiltration(s["file"])
        for m, t in TS.items():
            for k in DIMS:
                dgm[m, k, int(s["shape"])] = bif.diagram(t, k)
    print(f"diagrams of {n} shapes: {time.perf_counter() - t0:.1f} s", flush=True)

    # step 2: bottleneck distance on every pair
    D = {(m, k): np.zeros((n, n)) for m in TS for k in DIMS}
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for c, p in enumerate(pairs):
            i, j = int(p["i"]), int(p["j"])
            for m in TS:
                for k in DIMS:
                    d = bottleneck(dgm[m, k, i], dgm[m, k, j])
                    D[m, k][i, j] = D[m, k][j, i] = d
                    writer.writerow({"method": m, "pair_id": p["pair_id"], "i": i, "j": j,
                                     "class_i": p["class_i"], "class_j": p["class_j"], "dim": k, "distance": d})
            if (c + 1) % 1000 == 0:
                print(f"{c + 1} / {len(pairs)} pairs, {time.perf_counter() - t0:.1f} s", flush=True)
    print(f"saved {args.out}, total {time.perf_counter() - t0:.1f} s")

    # check against the CMD runs, and scores of the four distances
    R, _, _, _ = read_results(args.results, n)
    iu = np.triu_indices(n, 1)
    for k in DIMS:
        below = np.sum(R["cmd", k][iu] < np.maximum(D["t0", k][iu], D["t1", k][iu]) - 1e-12)
        print(f"H{k}: pairs with CMD lower bound below max(d(0), d(1)): {below} (expected 0)")
    print()
    print("degree  distance  bull's eye  one-shot")
    for k in DIMS:
        for name, M in (("t=0", D["t0", k]), ("t=1", D["t1", k]), ("MD", R["md", k]), ("CMD", R["cmd", k])):
            M = np.where(np.isnan(M), np.inf, M)
            os_acc, _, _ = one_shot(M, labels, n_classes)
            print(f"H{k}      {name:<8}  {bullseye(M, labels):.3f}       {os_acc:.2f}")


if __name__ == "__main__":
    main()
