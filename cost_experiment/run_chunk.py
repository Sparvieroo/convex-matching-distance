#!/usr/bin/env python3
"""
Section 7.1, full run: one chunk of pairs, CMD and MD (Hera) on the same node,
so that running times are comparable within each pair.

Pairs of both datasets are listed in the order of pairs_synthetic.csv and
pairs_attractors.csv and split round-robin: chunk k gets pairs k, k + N, ...
(N = number of chunks). For every pair, degree and eps it runs the procedure
of run_cmd.py and then Hera through run_md.py, with a time limit of 30 minutes
per Hera run.

Results go to <out-dir>/chunk_XXX.csv, one row per (method, pair, degree,
eps), with the node name. If the CSV already exists, rows already computed are
skipped, so a chunk killed by the walltime can simply be resubmitted.

Usage (from this folder, after make_bifiltrations.py; the paper uses 100
chunks, one core each, submitted with oar/submit_full.sh):
  python run_chunk.py --chunk 0 --n-chunks 100
"""
import argparse
import csv
import os
import socket
import time

from run_cmd import Bifiltration, certify            # imports gudhi before the
from run_md import run_one, EPS, DIMS, DATASETS, MAX_DEPTH   # environment is changed

HERA = "../hera-master/build/matching/matching_dist"
TIMEOUT = 1800  # seconds per Hera run

FIELDS = ["method", "dataset", "pair_id", "type", "dim", "eps", "n_calls", "distance",
          "actual_error", "actual_max_depth", "time_ms", "guaranteed", "status", "host"]


def all_pairs(data):
    pairs = []
    for dataset in DATASETS:
        with open(os.path.join(data, f"pairs_{dataset}.csv")) as fh:
            for p in csv.DictReader(fh):
                pairs.append((dataset, p))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--n-chunks", type=int, required=True)
    ap.add_argument("--data", default="data_cost")
    ap.add_argument("--hera", default=HERA)
    ap.add_argument("--timeout", type=int, default=TIMEOUT)
    ap.add_argument("--max-depth", type=int, default=MAX_DEPTH)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    # gudhi is already loaded: Hera is run without the LD_LIBRARY_PATH of the
    # conda environment, as in the runs of the paper
    os.environ.pop("LD_LIBRARY_PATH", None)

    mine = all_pairs(args.data)[args.chunk::args.n_chunks]
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"chunk_{args.chunk:03d}.csv")

    done = set()
    if os.path.exists(out):
        with open(out) as fh:
            for r in csv.DictReader(fh):
                done.add((r["method"], r["dataset"], r["pair_id"], r["dim"], r["eps"]))
    host = socket.gethostname()
    new_file = not os.path.exists(out) or os.path.getsize(out) == 0

    with open(out, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()

        def write(method, dataset, p, dim, eps, r):
            row = {"method": method, "dataset": dataset, "pair_id": p["pair_id"],
                   "type": p["type"], "dim": dim, "eps": eps, "host": host}
            row.update(r)
            writer.writerow(row)
            fh.flush()
            print(method, dataset, p["pair_id"], p["type"], f"H{dim}", eps,
                  r.get("n_calls", "-"), r.get("distance", "-"), r["status"],
                  "" if r.get("guaranteed", 1) else "NOT GUARANTEED", flush=True)

        for dataset, p in mine:
            # CMD first (seconds), then Hera
            bif_a, bif_b = Bifiltration(p["file_i"]), Bifiltration(p["file_j"])
            for dim in DIMS:
                for eps in EPS:
                    if ("cmd", dataset, p["pair_id"], str(dim), str(eps)) in done:
                        continue
                    t0 = time.perf_counter()
                    r = certify(bif_a, bif_b, dim, eps)
                    r["time_ms"] = 1000.0 * (time.perf_counter() - t0)
                    write("cmd", dataset, p, dim, eps, r)
            for dim in DIMS:
                for eps in EPS:
                    if ("md", dataset, p["pair_id"], str(dim), str(eps)) in done:
                        continue
                    r = run_one(args.hera, p["file_i"], p["file_j"], eps, dim,
                                args.max_depth, args.timeout)
                    write("md", dataset, p, dim, eps, r)
    print("saved", out)


if __name__ == "__main__":
    main()
