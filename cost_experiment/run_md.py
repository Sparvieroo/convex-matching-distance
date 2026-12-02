#!/usr/bin/env python3
"""
Section 7.1, step 2: matching distance with Hera.

For every pair, homology degree and relative precision eps, runs Hera's
`matching_dist` (algorithm of Kerber and Nigmetov, default bound
`local_combined` and traversal `BFS`) and records: distance (Hera returns the
lower bound), number of evaluations (one evaluation = two slice diagrams and
one bottleneck distance), actual relative error, deepest level reached, time,
and whether the guarantee held.

`matching_dist` prints the number of evaluations only when it is compiled with
-DMD_EXPERIMENTAL_TIMING (see README.md); without that flag it prints only the
distance and this script stops with an error.

When the maximal depth is not enough, Hera writes "error not guaranteed" on
stderr: those runs are kept and flagged with guaranteed = 0. Runs that exceed
the time limit (30 minutes) are recorded with status timeout.

Usage (from this folder, after make_bifiltrations.py):
  python run_md.py --hera ../hera-master/build/matching/matching_dist --pilot 5
  python run_md.py --hera ../hera-master/build/matching/matching_dist
"""
import argparse
import csv
import os
import subprocess

EPS = [0.5, 0.2, 0.1, 0.05]
DIMS = [0, 1]
DATASETS = ["synthetic", "attractors"]
# Lemma 11 (Kerber-Nigmetov): boxes of level 1 + ceil(log2((1+eps) 2C / (eps d_M)))
# are not subdivided. With C <= 1 (values in [0,1]), eps = 0.05 and d_M >= 0.01
# this gives 14. Runs that need more are flagged by guaranteed = 0.
MAX_DEPTH = 14
TIMEOUT = 1800  # seconds per single run

FIELDS = ["dataset", "pair_id", "type", "dim", "eps", "n_calls", "distance",
          "actual_error", "actual_max_depth", "time_ms", "guaranteed", "status"]


def run_one(hera, file_a, file_b, eps, dim, max_depth, timeout):
    cmd = [hera, "-e", str(eps), "-d", str(dim), "-m", str(max_depth), file_a, file_b]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    if res.returncode != 0:
        return {"status": f"error {res.returncode}: {res.stderr.strip()[-200:]}"}
    lines = [ln for ln in res.stdout.splitlines() if ln.count(";") >= 14]
    if not lines:
        raise RuntimeError("matching_dist did not print the experimental output line: "
                           "compile Hera with -DMD_EXPERIMENTAL_TIMING. Output was:\n"
                           + res.stdout)
    # file_a;file_b;bound;traverse;init_depth;n_hera_calls;savings_ratio;time_ms;
    # distance;actual_error;xyp;actual_max_depth;calls_on_max_depth;delta;dim
    f = lines[-1].split(";")
    return {"n_calls": int(f[5]), "time_ms": float(f[7]), "distance": float(f[8]),
            "actual_error": float(f[9]), "actual_max_depth": int(f[11]),
            "guaranteed": int("error not guaranteed" not in res.stderr),
            "status": "ok"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hera", required=True, help="path to matching_dist")
    ap.add_argument("--data", default="data_cost")
    ap.add_argument("--pilot", type=int, default=0, help="use only the first N pairs (0 = all)")
    ap.add_argument("--max-depth", type=int, default=MAX_DEPTH)
    ap.add_argument("--timeout", type=int, default=TIMEOUT)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = args.out or ("results_md_pilot.csv" if args.pilot else "results_md.csv")
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for dataset in DATASETS:
            with open(os.path.join(args.data, f"pairs_{dataset}.csv")) as ph:
                pairs = list(csv.DictReader(ph))
            if args.pilot:
                pairs = pairs[:args.pilot]
            for p in pairs:
                for dim in DIMS:
                    for eps in EPS:
                        r = run_one(args.hera, p["file_i"], p["file_j"], eps, dim,
                                    args.max_depth, args.timeout)
                        row = {"dataset": dataset, "pair_id": p["pair_id"], "type": p["type"],
                               "dim": dim, "eps": eps}
                        row.update(r)
                        writer.writerow(row)
                        fh.flush()
                        print(dataset, p["pair_id"], p["type"], f"H{dim}", eps,
                              r.get("n_calls", "-"), r.get("distance", "-"), r["status"],
                              "" if r.get("guaranteed", 1) else "NOT GUARANTEED")
    print("saved", out)


if __name__ == "__main__":
    main()
