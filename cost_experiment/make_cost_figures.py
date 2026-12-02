#!/usr/bin/env python3
"""
Section 7.1, step 4: Figure 9 and summary statistics.

Input: all_results.csv, i.e. the concatenation of results/chunk_XXX.csv
written by run_chunk.py (see README.md).

All statistics on calls and times are computed, for each dataset, degree and
eps, on the pairs whose MD run was certified within the time limit (paired
comparison, same pairs for MD and CMD). The MD runs not certified within the
limit -- the slowest ones -- are counted separately.

Outputs (in --out-dir):
  cost_calls.pdf / cost_calls.png   Figure 9: median number of evaluations vs
                                    eps, bars from the first to the third quartile
  cost_summary.csv                  the statistics behind the figure
  cost_table.tex                    the same statistics as a LaTeX table
and a summary printed on screen with the numbers quoted in Section 7.1
(certified runs, ratios, total running times).

Usage (from this folder):
  python make_cost_figures.py ../results/all_results.csv --out-dir ../results
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

EPS = [0.5, 0.2, 0.1, 0.05]
DIMS = [0, 1]
DATASETS = ["synthetic", "attractors"]
NAMES = {"synthetic": "Synthetic", "attractors": "Attractors"}
TIME_LIMIT_MIN = 30

STYLE = {"cmd": dict(color="#1f77b4", marker="o", label="CMD"),
         "md": dict(color="#ff7f0e", marker="s", label="MD")}
SAVE_KW = dict(bbox_inches="tight", dpi=300)


def paired(df):
    """One row per (dataset, pair, degree, eps) with the CMD and MD columns side by side."""
    key = ["dataset", "pair_id", "type", "dim", "eps"]
    cmd = df[df.method == "cmd"].set_index(key)
    md = df[df.method == "md"].set_index(key)
    if len(cmd) != len(md):
        raise ValueError(f"{len(cmd)} CMD rows but {len(md)} MD rows")
    j = cmd.join(md, lsuffix="_cmd", rsuffix="_md", how="inner").reset_index()
    if (j.status_cmd != "ok").any() or (j.guaranteed_cmd != 1).any():
        raise ValueError("some CMD runs are not certified")
    bad = (j.status_md == "ok") & (j.guaranteed_md != 1)
    if bad.any():
        raise ValueError("some MD runs ended without guarantee")
    return j


def summary_table(j):
    rows = []
    for ds in DATASETS:
        for dim in DIMS:
            for eps in EPS:
                x = j[(j.dataset == ds) & (j.dim == dim) & (j.eps == eps)]
                ok = x[x.status_md == "ok"]
                rows.append({
                    "dataset": ds, "dim": dim, "eps": eps,
                    "n_pairs": len(x), "n_certified_md": len(ok),
                    "n_not_certified_md": int((x.status_md == "timeout").sum()),
                    "md_calls_med": ok.n_calls_md.median(),
                    "md_calls_q1": ok.n_calls_md.quantile(0.25),
                    "md_calls_q3": ok.n_calls_md.quantile(0.75),
                    "cmd_calls_med": ok.n_calls_cmd.median(),
                    "cmd_calls_q1": ok.n_calls_cmd.quantile(0.25),
                    "cmd_calls_q3": ok.n_calls_cmd.quantile(0.75),
                    "ratio_med": (ok.n_calls_md / ok.n_calls_cmd).median(),
                    "md_time_med_s": ok.time_ms_md.median() / 1000.0,
                    "cmd_time_med_s": ok.time_ms_cmd.median() / 1000.0,
                    "spearman": spearmanr(ok.distance_cmd, ok.distance_md)[0],
                    "frac_cmd_below_md": (ok.distance_cmd < ok.distance_md).mean(),
                })
    return pd.DataFrame(rows)


def plot_calls(tab, out_dir):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharex=True, sharey=True)
    for r, ds in enumerate(DATASETS):
        for c, dim in enumerate(DIMS):
            ax = axes[2 * r + c]
            t = tab[(tab.dataset == ds) & (tab.dim == dim)].set_index("eps").loc[EPS]
            for m in ["md", "cmd"]:
                med = t[f"{m}_calls_med"].to_numpy()
                lo = med - t[f"{m}_calls_q1"].to_numpy()
                hi = t[f"{m}_calls_q3"].to_numpy() - med
                ax.errorbar(EPS, med, yerr=[lo, hi], capsize=3, linewidth=1.5, **STYLE[m])
            for eps, k, q3 in zip(EPS, t.n_not_certified_md, t.md_calls_q3):
                if k > 0:
                    ax.annotate(f"{k} n.c.", (eps, q3), textcoords="offset points",
                                xytext=(0, 6), ha="center", fontsize=8, color=STYLE["md"]["color"])
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(EPS)
            ax.set_xticklabels([str(e) for e in EPS])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_title(f"{NAMES[ds]} — $H_{dim}$", fontsize=13)
            ax.grid(alpha=0.3)
    axes[0].invert_xaxis()      # shared x: higher precision to the right
    axes[0].set_ylim(3, 1e5)    # shared y: room for the "n.c." labels
    for ax in axes:
        ax.set_xlabel(r"Relative precision $\varepsilon$", fontsize=12)
    for ax in axes[:1]:
        ax.set_ylabel("Number of evaluations", fontsize=12)
    axes[0].legend(fontsize=10, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "cost_calls.pdf"), **SAVE_KW)
    plt.savefig(os.path.join(out_dir, "cost_calls.png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def num(v, nd=0):
    """Integer if it is one, otherwise nd decimals (medians of an even number of values)."""
    if float(v).is_integer():
        return f"{int(v)}"
    return f"{v:.{max(nd, 1)}f}"


def latex_table(tab, out_dir):
    L = []
    L.append(r"\begin{table}[ht]")
    L.append(r"\centering")
    L.append(r"\caption{Number of evaluations (two persistence diagrams and one bottleneck distance each) "
             r"needed to certify $\mathrm{MD}$ and $\mathrm{CMD}$ up to relative precision $\varepsilon$, "
             r"and running time per distance. Medians over the pairs for which the MD run was certified "
             rf"within {TIME_LIMIT_MIN} minutes; the number of MD runs not certified within this limit "
             r"(out of 100 pairs) is reported separately. Ratio: median over pairs of the ratio between "
             r"the numbers of evaluations of MD and CMD.}")
    L.append(r"\label{tab:cost}")
    L.append(r"\resizebox{\textwidth}{!}{%")
    L.append(r"\begin{tabular}{ccc|cc|c|c|cc}")
    L.append(r"\toprule")
    L.append(r" & & & \multicolumn{2}{c|}{Evaluations} & Ratio & Not certified & "
             r"\multicolumn{2}{c}{Time (s)} \\")
    L.append(r"Dataset & Degree & $\varepsilon$ & MD & CMD & MD/CMD & MD & MD & CMD \\")
    L.append(r"\midrule")
    for i, ds in enumerate(DATASETS):
        for dim in DIMS:
            t = tab[(tab.dataset == ds) & (tab.dim == dim)].set_index("eps").loc[EPS]
            for r, eps in enumerate(EPS):
                row = t.loc[eps]
                first = (r == 0)
                L.append(
                    f"{NAMES[ds] if (first and dim == DIMS[0]) else ''} & "
                    f"{('$H_' + str(dim) + '$') if first else ''} & {eps} & "
                    f"{num(row.md_calls_med)} & {num(row.cmd_calls_med)} & "
                    f"{row.ratio_med:.1f} & {int(row.n_not_certified_md)} & "
                    f"{row.md_time_med_s:.1f} & {row.cmd_time_med_s:.2f} \\\\")
            if dim != DIMS[-1]:
                L.append(r"\cmidrule{2-9}")
        if i != len(DATASETS) - 1:
            L.append(r"\midrule")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}%")
    L.append(r"}")
    L.append(r"\end{table}")
    with open(os.path.join(out_dir, "cost_table.tex"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out-dir", default="figures_cost")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    j = paired(df)
    tab = summary_table(j)
    tab.to_csv(os.path.join(args.out_dir, "cost_summary.csv"), index=False)
    plot_calls(tab, args.out_dir)
    latex_table(tab, args.out_dir)

    ok = j[j.status_md == "ok"]
    ratio = ok.n_calls_md / ok.n_calls_cmd
    pd.set_option("display.width", 200)
    print(tab[["dataset", "dim", "eps", "n_not_certified_md", "md_calls_med", "cmd_calls_med",
               "ratio_med", "md_time_med_s", "cmd_time_med_s", "spearman",
               "frac_cmd_below_md"]].round(3).to_string(index=False))
    print(f"\nruns: {len(j)} per method; MD certified {len(ok)}, "
          f"not certified within {TIME_LIMIT_MIN} min {int((j.status_md == 'timeout').sum())}")
    print(f"ratio MD/CMD evaluations over certified runs: min {ratio.min():.1f}, "
          f"median {ratio.median():.1f}, max {ratio.max():.1f}")
    print(f"CMD evaluations: median {j.n_calls_cmd.median():.0f}, max {j.n_calls_cmd.max():.0f}")
    md_hours = j.time_ms_md.where(j.status_md == "ok", TIME_LIMIT_MIN * 60 * 1000).sum() / 3.6e6
    print(f"total time: MD {md_hours:.1f} h (runs not certified counted as {TIME_LIMIT_MIN} min), "
          f"CMD {j.time_ms_cmd.sum() / 3.6e6:.2f} h")
    print(f"saved in {args.out_dir}: cost_calls.pdf, cost_calls.png, cost_table.tex, cost_summary.csv")


if __name__ == "__main__":
    main()
