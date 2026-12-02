#!/usr/bin/env python3
"""
Section 7.2: special values versus the subdivision procedure of Section 7.1.

Family of Section 6.1: phi = (x, z) on S^2 and psi = a*phi + (b, b). By (14)
the persistence diagrams have only essential points, so in degree 0
    d(t) = d_{B,0}(phi^t, psi^t) = |m_phi - m_psi| = |(a - 1) nu(t) - b|,
    nu(t) = sqrt(2 t^2 - 2 t + 1).

Special set, as in Section 6.1:
  - condition 1: t in {0, 1};
  - condition 3: t = 1/2 (a != 1);
  - condition 2: d1 = +-c d2, c in {1/2, 1}, for two distinct pairs among the
    six differences (16) of the values (14); each equation is affine in
    s = nu(t), with s in [1/sqrt 2, 1]; an equation that holds identically
    means that the special set is infinite, and the script stops.

Procedure of Section 7.1 (same rule as cost_experiment/run_cmd.py): evaluate d
at 0 and 1, ell = largest value found; at each step halve every interval
[s, u] with (d(s) + d(u) + L (u - s)) / 2 > (1 + eps) ell; stop when none is
left. L = ||phi_1 - phi_2|| + ||psi_1 - psi_2|| = (1 + a) sqrt 2 on S^2.

For each eps the script also prints where the maximum of d may still lie when
the procedure stops: the union of the discarded intervals whose bound is at
least ell. Outside this set d < ell, so the maximum cannot be there.

With --widths, the procedure also discards every interval whose interior does
not meet S, the union of {0, 1} and of the intervals [t - w/3, t + 2w/3]
around the interior special values t (paragraph "Enclosing the special set").

Usage (numbers of Section 7.2):
  python example_exact_vs_procedure.py --a 11/10 --b 3/20
      paragraph "Exact computation"
  python example_exact_vs_procedure.py --a 6/5 --b 43/250
      paragraph "Where the distance is attained"
  python example_exact_vs_procedure.py --a 6/5 --b 43/250 --widths 0.1,0.05,0.01
      paragraph "Enclosing the special set", Table 1
  python example_exact_vs_procedure.py --a 3 --b 1
      special set (17) of Section 6.1
"""
import argparse
import itertools
import math
from fractions import Fraction

import numpy as np


def nu(t):
    return math.sqrt(2 * t * t - 2 * t + 1)


def special_set(a, b):
    """Special values of Section 6.1; None if some equation holds identically."""
    # differences (16) of the values (14), as (coefficient of s, constant)
    D = [(2, 0), (2 * a, 0), (1 - a, -b), (1 + a, -b), (-(1 + a), -b), (a - 1, -b)]
    s_roots = set()
    for i, j in itertools.permutations(range(6), 2):
        for c in (Fraction(1, 2), Fraction(1)):
            for sign in (1, -1):
                p = D[i][0] - sign * c * D[j][0]
                q = D[i][1] - sign * c * D[j][1]
                if p == 0:
                    if q == 0:
                        return None
                    continue
                s = -q / p
                if 0 < s <= 1 and 2 * s * s >= 1:       # s in [1/sqrt 2, 1]
                    s_roots.add(s)
    T = {0.0, 0.5, 1.0}
    for s in s_roots:                                    # nu(t) = s
        r = math.sqrt(max(2 * float(s) ** 2 - 1, 0.0))
        T.update({(1 - r) / 2, (1 + r) / 2})
    return sorted(T)


def procedure(d, eps, L, S=None):
    """Number of evaluations, lower bound ell, and the set where the maximum may
    still lie: the discarded intervals whose bound is at least ell (merged).
    If S (a list of intervals containing the special set) is given, an interval
    is also discarded when its interior does not meet S."""
    vals = {0.0: d(0.0), 1.0: d(1.0)}
    ell = max(vals.values())
    leaves, discarded = [(0.0, 1.0)], []
    bound = lambda s, u: 0.5 * (vals[s] + vals[u] + L * (u - s))
    meets = (lambda s, u: True) if S is None else (lambda s, u: any(x < u and y > s for x, y in S))
    while leaves:
        split = [(s, u) for s, u in leaves if meets(s, u) and bound(s, u) > (1 + eps) * ell]
        discarded += [iv for iv in leaves if iv not in split]
        new = []
        for s, u in split:
            m = 0.5 * (s + u)
            vals[m] = d(m)
            ell = max(ell, vals[m])
            new += [(s, m), (m, u)]
        leaves = new
    where = []
    for s, u in sorted(iv for iv in discarded if bound(*iv) >= ell):
        if where and where[-1][1] == s:
            where[-1] = (where[-1][0], u)
        else:
            where.append((s, u))
    return len(vals), ell, where


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="11/10")
    ap.add_argument("--b", default="3/20")
    ap.add_argument("--widths", default=None,
                    help="comma-separated widths w: run the procedure also with S, the union of "
                         "{0, 1} and the intervals [t - w/3, t + 2w/3] around the interior "
                         "special values t")
    args = ap.parse_args()
    a, b = Fraction(args.a), Fraction(args.b)

    Sp = special_set(a, b)
    if Sp is None:
        raise SystemExit("an equation of condition 2 holds identically: Sp is infinite")
    d = lambda t: abs(float(a - 1) * nu(t) - float(b))
    L = (1 + float(a)) * math.sqrt(2)

    cmd = max(d(t) for t in Sp)
    print(f"a = {a}, b = {b}, L = {L:.4f}")
    print("special set:", [round(t, 6) for t in Sp])
    print(f"cmd_0 = {cmd:.6f}, attained at t =", [round(t, 6) for t in Sp if abs(d(t) - cmd) < 1e-12])
    print(f"evaluations at the special values: {len(Sp)}")
    for eps in (0.5, 0.2, 0.1, 0.05, 0.01):
        n, ell, where = procedure(d, eps, L)
        print(f"procedure, eps = {eps}: {n} evaluations, ell = {ell:.6f}")
        print("    the maximum may still lie in:", " U ".join(f"[{s:.3f}, {u:.3f}]" for s, u in where))
    if args.widths:
        inner = [t for t in Sp if 0 < t < 1]
        for w in [float(x) for x in args.widths.split(",")]:
            S = [(t - w / 3, t + 2 * w / 3) for t in inner]
            row = []
            for eps in (0.5, 0.2, 0.1, 0.05, 0.01):
                n, ell, _ = procedure(d, eps, L, S)
                assert ell <= cmd + 1e-15 and cmd <= (1 + eps) * ell + 1e-15
                row.append(f"eps = {eps}: {n}")
            print(f"procedure restricted to S, w = {w}:", ", ".join(row))


if __name__ == "__main__":
    main()
