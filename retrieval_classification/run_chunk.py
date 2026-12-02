#!/usr/bin/env python3
"""
Section 7.3, step 2: one chunk of pairs, CMD and MD (Hera) on the same node.

For every pair of data_retrieval/pairs.csv and every degree k in {0, 1}:
  - CMD: the procedure of Section 7.1 (certify in ../cost_experiment/run_cmd.py),
    relative precision eps = 0.1;
  - MD:  Hera's matching_dist, relative precision eps = 0.1, maximal depth as
    in ../cost_experiment/run_md.py, built with -DMD_EXPERIMENTAL_TIMING and
    with ../third_party/hera_time_limit.patch. Hera stops after 5 minutes and
    returns its current lower bound (status time_limit, guaranteed = 0); if it
    does not stop within one more minute it is killed (status killed, no value).
CMD and MD read the same bifiltration files.

Pairs are split round-robin: chunk k gets pairs k, k + N, ... (N = number of
chunks). Results go to <out-dir>/chunk_XXX.csv, one row per (method, pair,
degree), with the node name. Rows already in the file are skipped, so a chunk
interrupted by the walltime can be resubmitted.

Usage (from this folder, after make_bifiltrations.py; the paper uses 100
chunks, one core each, submitted with oar/submit_full.sh):
  python run_chunk.py --chunk 0 --n-chunks 100
"""
import argparse
import csv
import os
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cost_experiment"))
from run_cmd import Bifiltration, certify   # noqa: E402
from run_md import MAX_DEPTH                # noqa: E402

EPS = 0.1
DIMS = [0, 1]
HERA = "../hera-master/build/matching/matching_dist"
TIME_LIMIT = 300    # seconds per Hera run
KILL_MARGIN = 60    # seconds after the limit before Hera is killed

FIELDS = ["method", "pair_id", "i", "j", "class_i", "class_j", "dim", "n_calls", "distance", "actual_error",
          "actual_max_depth", "time_ms", "guaranteed", "status", "host"]


def run_md(hera, file_a, file_b, dim):
    env = dict(os.environ, HERA_MD_TIME_LIMIT=str(TIME_LIMIT))
    cmd = [hera, "-e", str(EPS), "-d", str(dim), "-m", str(MAX_DEPTH), file_a, file_b]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=TIME_LIMIT + KILL_MARGIN)
    except subprocess.TimeoutExpired:
        return {"status": "killed", "guaranteed": 0}
    if res.returncode != 0:
        return {"status": f"error {res.returncode}", "guaranteed": 0}
    lines = [ln for ln in res.stdout.splitlines() if ln.count(";") >= 14]
    if not lines:
        sys.exit("matching_dist did not print the experimental output line: "
                 "compile Hera with -DMD_EXPERIMENTAL_TIMING.\n" + res.stdout + res.stderr)
    # file_a;file_b;bound;traverse;init_depth;n_hera_calls;savings_ratio;time_ms;
    # distance;actual_error;xyp;actual_max_depth;calls_on_max_depth;delta;dim
    f = lines[-1].split(";")
    return {"n_calls": int(f[5]), "time_ms": float(f[7]), "distance": float(f[8]), "actual_error": float(f[9]),
            "actual_max_depth": int(f[11]), "guaranteed": int("error not guaranteed" not in res.stderr),
            "status": "time_limit" if "time limit reached" in res.stderr else "ok"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--n-chunks", type=int, required=True)
    ap.add_argument("--data", default="data_retrieval")
    ap.add_argument("--hera", default=HERA)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    if not os.path.isfile(args.hera):
        sys.exit(f"matching_dist not found: {args.hera}")

    with open(os.path.join(args.data, "pairs.csv")) as fh:
        mine = list(csv.DictReader(fh))[args.chunk::args.n_chunks]
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"chunk_{args.chunk:03d}.csv")
    done = set()
    if os.path.exists(out) and os.path.getsize(out) > 0:
        with open(out) as fh:
            done = {(r["method"], r["pair_id"], r["dim"]) for r in csv.DictReader(fh)}
    new_file = not os.path.exists(out) or os.path.getsize(out) == 0
    host = socket.gethostname()

    with open(out, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()

        def write(method, p, dim, r):
            row = {k: p[k] for k in ("pair_id", "i", "j", "class_i", "class_j")}
            row.update(method=method, dim=dim, host=host, **r)
            writer.writerow(row)
            fh.flush()
            print(method, p["pair_id"], f"H{dim}", r.get("n_calls", "-"), r.get("distance", "-"), r["status"],
                  flush=True)

        for p in mine:
            todo = [(m, k) for m in ("cmd", "md") for k in DIMS if (m, p["pair_id"], str(k)) not in done]
            if any(m == "cmd" for m, _ in todo):
                bif_a, bif_b = Bifiltration(p["file_i"]), Bifiltration(p["file_j"])
            for m, k in todo:
                if m == "cmd":
                    t0 = time.perf_counter()
                    r = certify(bif_a, bif_b, k, EPS)
                    r["time_ms"] = 1000.0 * (time.perf_counter() - t0)
                else:
                    r = run_md(args.hera, p["file_i"], p["file_j"], k)
                write(m, p, k, r)
    print("saved", out)


if __name__ == "__main__":
    main()
