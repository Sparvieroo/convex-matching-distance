#!/usr/bin/env python3
"""
Section 7.2, Figure 10 (paragraph "Where the distance is attained").

Family of Section 6.1: phi = (x, z) on S^2 and psi = a*phi + (b, b). The
diagrams have only essential points, so
    degree 0: d(t) = |(a - 1) nu(t) - b|,     degree 2: d(t) = |(1 - a) nu(t) - b|,
    nu(t) = sqrt(2 t^2 - 2 t + 1),   L = (1 + a) sqrt 2.

The figure shows the procedure of Section 7.1 while it is still running, one
panel for each requested step: the profile d (black), the current lower bound
ell (dotted) and threshold (1 + eps) ell (dashed), and the bounds
min(d(s) + L (t - s), d(u) + L (u - t)) on the intervals [s, u] that the
procedure is about to halve (red), whose union is also marked in red on the
t-axis. The discarded intervals are not drawn. The red dot is the exact
maximum, computed on the special set.

With --L the bounds use an illustrative Lipschitz constant instead of
(1 + a) sqrt 2, so that they are readable; the figure is then not to scale.
The value must be at least |a - 1|, the Lipschitz constant of d, so that the
bounds stay above d.

Usage (Figure 10 of the paper, from this folder):
  python plot_tents.py --a 6/5 --b 43/250 --eps 0.05 --steps 4,5,6 --L 0.5 --out tents.pdf
Options: --k 0|2 (homological degree, default 0).
"""
import argparse
import math
from fractions import Fraction

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from example_exact_vs_procedure import special_set


def nu(t):
    return np.sqrt(2 * t * t - 2 * t + 1)


def snapshots(d, eps, L, steps):
    """For each step in `steps`: the intervals halved at that step, the values of
    d computed so far, ell, the number of evaluations, and the set of t where the
    maximum may still lie, i.e. where the tent of some current interval
    (still to halve or already discarded) is at least ell."""
    vals = {0.0: d(0.0), 1.0: d(1.0)}
    ell = max(vals.values())
    leaves, discarded, k, out = [(0.0, 1.0)], [], 0, {}
    bound = lambda s, u: 0.5 * (vals[s] + vals[u] + L * (u - s))
    while leaves:
        split = [(s, u) for s, u in leaves if bound(s, u) > (1 + eps) * ell]
        discarded += [iv for iv in leaves if iv not in split]
        if not split:
            break
        k += 1
        if k in steps:
            region = []
            for s, u in sorted(split + discarded):
                lo, hi = s + (ell - vals[s]) / L, u - (ell - vals[u]) / L
                if lo <= hi:
                    region.append((max(lo, s), min(hi, u)))
            out[k] = (split, dict(vals), ell, len(vals), region)
        new = []
        for s, u in split:
            m = 0.5 * (s + u)
            vals[m] = d(m)
            ell = max(ell, vals[m])
            new += [(s, m), (m, u)]
        leaves = new
    return out, len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="6/5")
    ap.add_argument("--b", default="43/250")
    ap.add_argument("--k", type=int, default=0, choices=[0, 2])
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--steps", default="4,5,6", help="comma-separated steps to draw")
    ap.add_argument("--out", default="tents.pdf")
    ap.add_argument("--L", type=float, default=None,
                    help="illustrative Lipschitz constant (not to scale); default: (1 + a) sqrt 2")
    args = ap.parse_args()
    a, b = Fraction(args.a), Fraction(args.b)
    steps = [int(x) for x in args.steps.split(",")]

    Sp = special_set(a, b)
    if Sp is None:
        raise SystemExit("an equation of condition 2 holds identically: Sp is infinite")
    sgn = 1.0 if args.k == 0 else -1.0
    d = lambda t: abs(sgn * float(a - 1) * nu(t) - float(b))
    L = (1 + float(a)) * math.sqrt(2)
    if args.L is not None:
        lip = abs(float(a - 1))          # true Lipschitz constant of d, since |nu'| <= 1
        if args.L < lip:
            raise SystemExit(f"--L must be at least {lip}, otherwise the tents fall below d")
        print(f"illustrative L = {args.L} instead of {L:.4f}: the figure is not to scale")
        L = args.L
    cmd = max(d(t) for t in Sp)
    tmax = [t for t in Sp if abs(d(t) - cmd) < 1e-12]

    snap, n_total = snapshots(d, args.eps, L, set(steps))
    steps = [k for k in steps if k in snap]
    if not steps:
        raise SystemExit("the procedure stops before all the requested steps")

    fig, axes = plt.subplots(1, len(steps), figsize=(4 * len(steps), 3), sharey=True, squeeze=False)
    ts = np.linspace(0, 1, 2001)
    for ax, k in zip(axes[0], steps):
        split, vals, ell, n, region = snap[k]
        for lo, hi in split:
            ax.plot([lo, hi], [0, 0], color="C3", lw=4, solid_capstyle="butt", clip_on=False, zorder=6)
        for s, u in split:
            tt = np.linspace(s, u, 100)
            ax.plot(tt, np.minimum(vals[s] + L * (tt - s), vals[u] + L * (u - tt)), color="C3", lw=0.9)
        ax.plot(ts, d(ts), "k", lw=1.6)
        ax.axhline(ell, color="0.3", ls=":", lw=1)
        ax.axhline((1 + args.eps) * ell, color="0.3", ls="--", lw=1)
        ax.plot(tmax, [cmd] * len(tmax), "o", color="C3", ms=6, zorder=5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.6 * cmd)
        ax.set_xlabel(r"$t$")
    axes[0][0].set_yticks([0, cmd])
    axes[0][0].set_yticklabels(["0", rf"$\mathrm{{cmd}}_{args.k}$"])
    plt.tight_layout()
    plt.savefig(args.out, bbox_inches="tight")
    print(f"a = {a}, b = {b}, k = {args.k}, eps = {args.eps}, steps {steps}: "
          f"{n_total} evaluations in total, cmd = {cmd:.6f} at t = {tmax}, saved {args.out}")


if __name__ == "__main__":
    main()
