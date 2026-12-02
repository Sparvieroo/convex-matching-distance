#!/usr/bin/env python3
"""
Section 7.1, step 3: convex matching distance with the subdivision procedure.

Reads the bifiltration files written by make_bifiltrations.py (the same files
given to Hera) and certifies
    cmd_k = max_{t in [0,1]} d(t),   d(t) = d_B(Dgm_k(F^t), Dgm_k(G^t)),
    F^t(sigma) = (1 - t) F_1(sigma) + t F_2(sigma),
up to relative error eps, with the bigrades combined simplex by simplex.

One evaluation of d consists of two persistence diagrams, computed over Z/2,
and one bottleneck distance, computed with gudhi.hera.bottleneck_distance with
relative error delta = 0.001 and divided by 1 + delta, as in Hera's matching
distance code.

Procedure (Section 7.1):
  - L = max_sigma |F_1 - F_2| + max_sigma |G_1 - G_2|, so that
    |d(s) - d(t)| <= L |s - t| (Remark 3);
  - on [s, t], d <= (d(s) + d(t) + L (t - s)) / 2;
  - evaluate d at t = 0 and t = 1; ell = largest value found so far;
  - at each step, discard every interval whose bound does not exceed
    (1 + eps) ell and halve the others, evaluating d at their midpoints;
  - stop when no interval is left, so that ell <= cmd_k <= (1 + eps) ell.
While ell = 0, no interval can be discarded, so every interval is halved;
since d is continuous, if cmd_k > 0 a value d > 0 is eventually found, and from
then on the procedure stops by the Lipschitz bound. If cmd_k = 0 and L > 0, this phase
never ends: it is stopped after ZERO_MAX_DEPTH halvings and the run is flagged
(status zero_lower_bound, guaranteed = 0, distance 0). If every bound is 0
(L = 0), d is identically 0 and cmd_k = 0 is certified. In the runs of
Section 7.1, ell > 0 already after t in {0, 1}.

Diagrams are computed with persistence_dim_max=True, so that degree k is
computed also when k is the top dimension of the complex, as for the cycle
graphs of Section 7.3; for the complexes of Section 7.1 nothing changes.

Output columns are the same as run_md.py.

Usage (from this folder, after make_bifiltrations.py):
  python run_cmd.py --pilot 2      # first 2 pairs of each dataset
  python run_cmd.py                # all pairs
"""
import argparse
import csv
import os
import time

import numpy as np
import gudhi as gd
import gudhi.hera

EPS = [0.5, 0.2, 0.1, 0.05]
DIMS = [0, 1]
DATASETS = ["synthetic", "attractors"]
HERA_DELTA = 0.001   # relative error of each bottleneck call, as hera_epsilon in Hera
MAX_DEPTH = 30       # safety cap on the number of halvings; hitting it gives guaranteed = 0
ZERO_MAX_DEPTH = 15  # cap on the number of halvings while ell = 0; hitting it gives guaranteed = 0

FIELDS = ["dataset", "pair_id", "type", "dim", "eps", "n_calls", "distance",
          "actual_error", "actual_max_depth", "time_ms", "guaranteed", "status"]


def read_phat_like(path):
    """Simplices (vertex tuples), F_1 and F_2 from a bifiltration_phat_like file."""
    with open(path) as fh:
        lines = [ln.strip() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    if lines[0] != "bifiltration_phat_like":
        raise ValueError(f"{path}: unexpected header {lines[0]!r}")
    n = int(lines[1])
    simplices, f1, f2 = [], np.empty(n), np.empty(n)
    n_vertices = 0
    for k, ln in enumerate(lines[2:2 + n]):
        tok = ln.split()
        dim = int(tok[0])
        f1[k], f2[k] = float(tok[1]), float(tok[2])
        if dim == 0:
            simplices.append((n_vertices,))
            n_vertices += 1
        else:
            boundary = [int(x) for x in tok[3:3 + dim + 1]]
            if max(boundary) >= k:
                raise ValueError(f"{path}: line {k} refers to a later simplex")
            simplices.append(tuple(sorted(set().union(*(simplices[b] for b in boundary)))))
    return simplices, f1, f2


class Bifiltration:
    def __init__(self, path):
        self.simplices, self.f1, self.f2 = read_phat_like(path)
        self.st = gd.SimplexTree()
        for s in self.simplices:          # faces come first in the file
            self.st.insert(list(s), 0.0)
        self.lip = float(np.max(np.abs(self.f1 - self.f2)))

    def diagram(self, t, dim):
        values = (1.0 - t) * self.f1 + t * self.f2
        for s, v in zip(self.simplices, values):
            self.st.assign_filtration(list(s), float(v))
        self.st.make_filtration_non_decreasing()
        self.st.persistence(homology_coeff_field=2, min_persistence=0.0, persistence_dim_max=True)
        dgm = self.st.persistence_intervals_in_dimension(dim)
        return np.asarray(dgm, dtype=float).reshape(-1, 2)


def bottleneck(a, b):
    # min_persistence = 0 keeps only points with death > birth, as required by gudhi.hera
    if len(a) == 0 and len(b) == 0:
        return 0.0
    return gudhi.hera.bottleneck_distance(a, b, delta=HERA_DELTA) / (1.0 + HERA_DELTA)


def certify(bif_a, bif_b, dim, eps):
    calls = 0
    values = {}

    def d(t):
        nonlocal calls
        calls += 1
        return bottleneck(bif_a.diagram(t, dim), bif_b.diagram(t, dim))

    L = bif_a.lip + bif_b.lip
    values[0.0], values[1.0] = d(0.0), d(1.0)
    ell = max(values.values())

    leaves, depth, guaranteed, pruned_upper = [(0.0, 1.0)], 0, 1, 0.0
    while leaves:
        bound = {iv: 0.5 * (values[iv[0]] + values[iv[1]] + L * (iv[1] - iv[0]))
                 for iv in leaves}
        to_split = [iv for iv in leaves if bound[iv] > (1.0 + eps) * ell]
        split_set = set(to_split)
        kept = [bound[iv] for iv in leaves if iv not in split_set]
        if kept:
            pruned_upper = max(pruned_upper, max(kept))
        if not to_split:
            break
        if depth == MAX_DEPTH or (ell <= 0.0 and depth == ZERO_MAX_DEPTH):
            guaranteed = 0
            pruned_upper = max(pruned_upper, max(bound[iv] for iv in to_split))
            break
        depth += 1
        new_leaves = []
        for s, t in to_split:
            m = 0.5 * (s + t)
            values[m] = d(m)
            ell = max(ell, values[m])
            new_leaves += [(s, m), (m, t)]
        leaves = new_leaves

    if ell <= 0.0:
        if guaranteed:   # every bound is 0: d is identically 0
            return {"n_calls": calls, "distance": 0.0, "actual_error": 0.0, "actual_max_depth": depth,
                    "guaranteed": 1, "status": "ok"}
        return {"n_calls": calls, "distance": 0.0, "actual_max_depth": depth,
                "guaranteed": 0, "status": "zero_lower_bound"}
    upper = max(ell, pruned_upper)
    return {"n_calls": calls, "distance": ell, "actual_error": (upper - ell) / ell,
            "actual_max_depth": depth, "guaranteed": guaranteed, "status": "ok"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_cost")
    ap.add_argument("--pilot", type=int, default=0, help="use only the first N pairs (0 = all)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = args.out or ("results_cmd_pilot.csv" if args.pilot else "results_cmd.csv")
    cache = {}

    def load(path):
        if path not in cache:
            cache[path] = Bifiltration(path)
        return cache[path]

    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for dataset in DATASETS:
            with open(os.path.join(args.data, f"pairs_{dataset}.csv")) as ph:
                pairs = list(csv.DictReader(ph))
            if args.pilot:
                pairs = pairs[:args.pilot]
            for p in pairs:
                bif_a, bif_b = load(p["file_i"]), load(p["file_j"])
                for dim in DIMS:
                    for eps in EPS:
                        t0 = time.perf_counter()
                        r = certify(bif_a, bif_b, dim, eps)
                        r["time_ms"] = 1000.0 * (time.perf_counter() - t0)
                        row = {"dataset": dataset, "pair_id": p["pair_id"], "type": p["type"],
                               "dim": dim, "eps": eps}
                        row.update(r)
                        writer.writerow(row)
                        fh.flush()
                        print(dataset, p["pair_id"], p["type"], f"H{dim}", eps,
                              r["n_calls"], r["distance"], r["status"],
                              "" if r["guaranteed"] else "NOT GUARANTEED")
    print("saved", out)


if __name__ == "__main__":
    main()
