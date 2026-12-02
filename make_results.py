#!/usr/bin/env python3
"""
Section 7.3, step 3: table, figure and numbers.

Input: retrieval_results.csv, the concatenation of results/chunk_XXX.csv
written by run_chunk.py, and data_retrieval/ (class names and contours).

For each method (MD, CMD) and degree k, the distance between two shapes is the
certified lower bound ell, and the 200 shapes are evaluated with:
  bull's eye  for every shape, the 40 closest shapes (itself included) are
              taken and the shapes of its class among them are counted (at
              most 20); score = total / (20 x 200). Shapes tied at the 40th
              distance count in proportion.
  one-shot    10 runs: the image numbers 1..20 are split at random (seed 0)
              into 10 pairs (training image, test image), the same for every
              class; every test shape gets the class of the closest training
              shape, and ties among m classes count 1/m.
MD runs without a value (status killed) are placed at +infinity.

Outputs (in --out-dir):
  retrieval_table.tex      bull's eye, one-shot accuracy, median number of
                           evaluations, MD runs not certified, per degree
  retrieval_examples.pdf   one contour (image 1) of each class
and the numbers quoted in Section 7.3, printed on screen.

Usage (from this folder):
  python make_results.py ../results/retrieval_results.csv --data data_retrieval --out-dir ../results
"""
import argparse
import csv
import os
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ["md", "cmd"]
LABEL = {"md": "MD", "cmd": "CMD"}
DIMS = [0, 1]
N_IMAGES = 20
RANK = 2 * N_IMAGES
N_RUNS = 10
SEED = 0
TIME_LIMIT_MIN = 5
SAVE_KW = dict(bbox_inches="tight", dpi=300)


def bullseye(D, labels):
    """Same-class shapes among the RANK closest to each shape, itself included."""
    out = np.zeros(len(labels))
    for q in range(len(labels)):
        d = D[q].copy()
        d[q] = -np.inf
        thr = np.sort(d)[RANK - 1]
        same, below, tied = labels == labels[q], d < thr, d == thr
        out[q] = np.sum(same & below) + (RANK - below.sum()) * np.sum(same & tied) / tied.sum()
    return out.sum() / (N_IMAGES * len(labels))


def one_shot(D, labels, n_classes):
    """Accuracy over the N_RUNS runs, and number of test shapes classified correctly without ties."""
    perm = np.random.default_rng(SEED).permutation(np.arange(1, N_IMAGES + 1))
    score, strict = [], 0
    for r in range(N_RUNS):
        tr, te = int(perm[2 * r]), int(perm[2 * r + 1])
        train = [c * N_IMAGES + tr - 1 for c in range(n_classes)]
        for c in range(n_classes):
            d = D[c * N_IMAGES + te - 1, train]
            tied = {labels[train[i]] for i in np.flatnonzero(d == d.min())}
            score.append((c in tied) / len(tied))
            strict += tied == {c}
    return float(np.mean(score)), strict, len(score)


def read_results(path, n):
    D, calls, time_s, status = {}, {}, {}, {}
    for m in METHODS:
        for k in DIMS:
            D[m, k] = np.full((n, n), np.nan)
            np.fill_diagonal(D[m, k], 0.0)
            calls[m, k], time_s[m, k], status[m, k] = [], [], Counter()
    with open(path) as fh:
        for r in csv.DictReader(fh):
            m, k, i, j = r["method"], int(r["dim"]), int(r["i"]), int(r["j"])
            status[m, k][r["status"]] += 1
            if r["distance"]:
                D[m, k][i, j] = D[m, k][j, i] = float(r["distance"])
            if r["n_calls"]:
                calls[m, k].append(int(r["n_calls"]))
            if r["time_ms"]:
                time_s[m, k].append(float(r["time_ms"]) / 1000.0)
    return D, calls, time_s, status


def num(v):
    return f"{int(v)}" if float(v).is_integer() else f"{v:.1f}"


def latex_table(rows, out_dir):
    L = [r"\begin{table}[ht]", r"\centering",
         r"\caption{Bull's eye score and one-shot accuracy of $\mathrm{MD}$ and $\mathrm{CMD}$ on the contours of "
         r"10 classes of MPEG-7 CE-Shape-1, 20 contours per class, and number of evaluations (two persistence "
         r"diagrams and one bottleneck distance each) needed to certify each distance up to relative precision "
         r"$\varepsilon=0.1$, median over the 19900 pairs. Not certified: number of MD runs not certified within "
         rf"{TIME_LIMIT_MIN} minutes.}}",
         r"\label{tab:retrieval}",
         r"\begin{tabular}{c|cc|cc|cc|c}", r"\toprule",
         r" & \multicolumn{2}{c|}{Bull's eye} & \multicolumn{2}{c|}{One-shot} & \multicolumn{2}{c|}{Evaluations} "
         r"& Not certified \\",
         r"Degree & MD & CMD & MD & CMD & MD & CMD & MD \\", r"\midrule"]
    for k, r in rows:
        L.append(f"$H_{k}$ & {r['be_md']:.3f} & {r['be_cmd']:.3f} & {r['os_md']:.2f} & {r['os_cmd']:.2f} & "
                 f"{num(r['calls_md'])} & {num(r['calls_cmd'])} & {r['nc_md']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(out_dir, "retrieval_table.tex"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def examples_figure(shapes, out_dir):
    first = [s for s in shapes if int(s["image"]) == 1]
    fig, axes = plt.subplots(2, (len(first) + 1) // 2, figsize=(10, 4.4))
    for ax, s in zip(axes.flat, first):
        with open(s["file"]) as fh:
            lines = [ln.split() for ln in fh]
        n = int(lines[1][0]) // 2
        Q = np.array([[float(t[1]), float(t[2])] for t in lines[2:2 + n]])
        Q = np.vstack([Q, Q[:1]])
        ax.plot(Q[:, 0], Q[:, 1], color="k", lw=0.8)
        ax.set_title(s["name"], fontsize=10)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect("equal")
        ax.axis("off")
    for ax in axes.flat[len(first):]:
        ax.axis("off")
    fig.savefig(os.path.join(out_dir, "retrieval_examples.pdf"), **SAVE_KW)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--data", default="data_retrieval")
    ap.add_argument("--out-dir", default="../results")
    args = ap.parse_args()
    with open(os.path.join(args.data, "shapes.csv")) as fh:
        shapes = list(csv.DictReader(fh))
    labels = np.array([int(s["class"]) for s in shapes])
    n, n_classes = len(shapes), labels.max() + 1
    n_pairs = n * (n - 1) // 2
    D, calls, time_s, status = read_results(args.results, n)

    rows = []
    for k in DIMS:
        r = {}
        for m in METHODS:
            got = sum(status[m, k].values())
            if got != n_pairs:
                raise SystemExit(f"{LABEL[m]}, H{k}: {got} rows instead of {n_pairs}")
            Dm = np.where(np.isnan(D[m, k]), np.inf, D[m, k])
            r["be_" + m] = bullseye(Dm, labels)
            r["os_" + m], r["strict_" + m], r["trials"] = one_shot(Dm, labels, n_classes)
            r["calls_" + m] = float(np.median(calls[m, k]))
            r["hours_" + m] = sum(time_s[m, k]) / 3600.0
        r["nc_md"] = n_pairs - status["md", k]["ok"]
        rows.append((k, r))

    os.makedirs(args.out_dir, exist_ok=True)
    latex_table(rows, args.out_dir)
    examples_figure(shapes, args.out_dir)

    print(f"{n} shapes in {n_classes} classes ({', '.join(sorted({s['name'] for s in shapes}))}), {n_pairs} pairs")
    for k, r in rows:
        print(f"H{k}: bull's eye MD {r['be_md']:.4f}, CMD {r['be_cmd']:.4f}; "
              f"one-shot MD {r['os_md']:.2f}, CMD {r['os_cmd']:.2f} "
              f"(correct without ties: MD {r['strict_md']}/{r['trials']}, CMD {r['strict_cmd']}/{r['trials']})")
        print(f"    median evaluations MD {num(r['calls_md'])}, CMD {num(r['calls_cmd'])}; "
              f"MD runs not certified within {TIME_LIMIT_MIN} minutes: {r['nc_md']} of {n_pairs}; "
              f"total time MD {r['hours_md']:.1f} h, CMD {r['hours_cmd']:.2f} h")
    print(f"saved in {args.out_dir}: retrieval_table.tex, retrieval_examples.pdf")


if __name__ == "__main__":
    main()
