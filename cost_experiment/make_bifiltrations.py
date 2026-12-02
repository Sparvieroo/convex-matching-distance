#!/usr/bin/env python3
"""
Section 7.1, step 1: samples, pairs and bifiltration files.

Generates the samples, selects the pairs and writes, for every sample that
appears in a pair, its 1-critical bifiltration in Hera's
`bifiltration_phat_like` format. run_cmd.py reads the same files, so the two
distances are computed on exactly the same input (critical values are written
with 17 significant digits, which round-trips doubles).

Datasets (40 samples per class, 5 classes, n = 500 points per sample):
  synthetic  : circle, sphere, torus, three clusters, two concentric circles,
               Gaussian noise sigma = 0.03 on each coordinate. Bigrade on the
               alpha complex: lower-star extensions of the codensity
               (distance to the 15-th neighbour) and of the eccentricity,
               both min-max normalised per sample.
  attractors : Lorenz, Roessler, Thomas, Sprott, Four-Wing, no noise, one seed
               per sample (42 + 1000 * class + index). Bigrade: sqrt(alpha)
               per simplex, clipped at 0.15 and divided by 0.15, and the
               lower-star extension of the eccentricity, min-max normalised
               per sample.

Pairs: 50 within-class and 50 between-class pairs per dataset, drawn with a
fixed seed and then shuffled, so that the first rows (used by --pilot in
run_cmd.py and run_md.py) mix both types.

Output (in --out):
  synthetic/sXXX.bif, attractors/sXXX.bif   bifiltrations
  pairs_synthetic.csv, pairs_attractors.csv  pairs, with paths to the files

Usage (from this folder):
  python make_bifiltrations.py --out data_cost
"""
import argparse
import csv
import os

import numpy as np
import gudhi as gd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import pairwise_distances as pdist_sklearn
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------- parameters
N_PTS = 500
N_EX = 40                # samples per class
N_CLASSES = 5
K_NEIGHBORS = 15         # codensity: distance to the 15-th neighbour
ALPHA_CLIP = 0.15        # clipping of sqrt(alpha) for the attractors
SIGMA_SYNTH = 0.03
SIGMA_ATTR = 0.0
N_PAIRS_WITHIN = 50
N_PAIRS_BETWEEN = 50
SEED_SYNTH_DATA = 42     # global numpy seed for the synthetic samples
SEED_PAIRS = 0


# ------------------------------------------------------- synthetic generators
def generate_circle(n, noise=0.0):
    """Circle in xz-plane, center (0.5, 0.5, 0.5), radius 0.4."""
    theta = np.random.uniform(0, 2 * np.pi, n)
    pts = np.column_stack([0.5 + 0.4 * np.cos(theta),
                           0.5 * np.ones(n),
                           0.5 + 0.4 * np.sin(theta)])
    if noise > 0: pts += np.random.normal(0, noise, pts.shape)
    return pts

def generate_sphere(n, noise=0.0):
    """Sphere surface, center (0.5, 0.5, 0.5), radius 0.4."""
    phi = np.random.uniform(0, 2 * np.pi, n)
    cos_theta = np.random.uniform(-1, 1, n)
    sin_theta = np.sqrt(1 - cos_theta**2)
    pts = np.column_stack([0.5 + 0.4 * sin_theta * np.cos(phi),
                           0.5 + 0.4 * sin_theta * np.sin(phi),
                           0.5 + 0.4 * cos_theta])
    if noise > 0: pts += np.random.normal(0, noise, pts.shape)
    return pts

def generate_torus(n, noise=0.0):
    """Torus, center (0.5, 0.5, 0.5), R=0.3, r=0.1."""
    R, r = 0.3, 0.1
    theta = np.random.uniform(0, 2 * np.pi, n)
    phi = np.random.uniform(0, 2 * np.pi, n)
    pts = np.column_stack([0.5 + (R + r*np.cos(phi)) * np.cos(theta),
                           0.5 + (R + r*np.cos(phi)) * np.sin(theta),
                           0.5 + r * np.sin(phi)])
    if noise > 0: pts += np.random.normal(0, noise, pts.shape)
    return pts

def generate_three_clusters(n, noise=0.0):
    """3 clusters, centers in unit cube, std=0.06."""
    centers = np.array([[0.25, 0.25, 0.5], [0.75, 0.25, 0.5], [0.5, 0.75, 0.5]])
    n_per = n // 3
    parts = [c + np.random.normal(0, 0.06, (n_per if i < 2 else n - 2*n_per, 3))
             for i, c in enumerate(centers)]
    pts = np.vstack(parts)
    if noise > 0: pts += np.random.normal(0, noise, pts.shape)
    return pts

def generate_two_circles(n, noise=0.0):
    """2 concentric circles in xy-plane, center (0.5, 0.5, 0.5), radii 0.2 and 0.4."""
    n1 = n // 2; n2 = n - n1
    t1 = np.random.uniform(0, 2 * np.pi, n1)
    t2 = np.random.uniform(0, 2 * np.pi, n2)
    pts = np.vstack([
        np.column_stack([0.5 + 0.2*np.cos(t1), 0.5 + 0.2*np.sin(t1), 0.5*np.ones(n1)]),
        np.column_stack([0.5 + 0.4*np.cos(t2), 0.5 + 0.4*np.sin(t2), 0.5*np.ones(n2)])
    ])
    if noise > 0: pts += np.random.normal(0, noise, pts.shape)
    return pts

synthetic_generators = [generate_circle, generate_sphere, generate_torus,
                        generate_three_clusters, generate_two_circles]


# ---------------------------------------------------------- attractor generator
def lorenz_rhs(t, s):
    x, y, z = s
    sigma, rho, beta = 10.0, 28.0, 8.0/3.0
    return [sigma*(y - x), x*(rho - z) - y, x*y - beta*z]

def rossler_rhs(t, s):
    x, y, z = s
    a, b, c = 0.2, 0.2, 5.7
    return [-(y + z), x + a*y, b + z*(x - c)]

def thomas_rhs(t, s):
    x, y, z = s
    b = 0.208186
    return [np.sin(y) - b*x, np.sin(z) - b*y, np.sin(x) - b*z]

def sprott_rhs(t, s):
    x, y, z = s
    a, b = 2.07, 1.79
    return [y + a*x*y + x*z, 1.0 - b*x**2 + y*z, x - x**2 - y**2]

def fourwing_rhs(t, s):
    x, y, z = s
    a, b, c = 0.2, 0.01, -0.4
    return [a*x + y*z, b*x + c*y - x*z, -z - x*y]

# (rhs, t_burn, t_run, x0_scale)
attractor_configs = [
    (lorenz_rhs,   20,  100, 5.0),
    (rossler_rhs,  50,  200, 1.0),
    (thomas_rhs,  100,  500, 1.0),
    (sprott_rhs,   50,  200, 0.5),
    (fourwing_rhs, 50,  300, 0.1),
]

def generate_attractor(cls_idx, n_pts=500, noise=0.0, seed=None):
    """Integrate a chaotic ODE and return n_pts subsampled 3D points."""
    rhs, t_burn, t_run, x0_scale = attractor_configs[cls_idx]
    rng = np.random.RandomState(seed)
    x0 = rng.uniform(-x0_scale, x0_scale, 3)

    # burn-in
    sol0 = solve_ivp(rhs, [0, t_burn], x0,
                     rtol=1e-8, atol=1e-8, dense_output=True)
    y0 = sol0.y[:, -1]

    # main integration
    n_dense = max(10000, 20*n_pts)
    t_eval = np.linspace(0, t_run, n_dense)
    sol = solve_ivp(rhs, [0, t_run], y0,
                    t_eval=t_eval, rtol=1e-8, atol=1e-8)
    traj = sol.y.T  # (n_dense, 3)

    # subsample uniformly
    idx = np.linspace(0, len(traj)-1, n_pts, dtype=int)
    pts = traj[idx].copy()

    pmin, pmax = pts.min(axis=0), pts.max(axis=0)
    span = pmax - pmin
    span[span < 1e-12] = 1.0
    pts = (pts - pmin) / span

    # additive noise
    if noise > 0:
        pts += rng.normal(0, noise, pts.shape)
    return pts


# ------------------------------------------------------------- vertex functions
def compute_codensity(points, k):
    nn = NearestNeighbors(n_neighbors=k+1).fit(points)
    dists, _ = nn.kneighbors(points)
    return dists[:, -1]

def compute_eccentricity(points):
    return np.max(pdist_sklearn(points), axis=1)

def minmax(f):
    fmin, fmax = f.min(), f.max()
    return (f - fmin) / (fmax - fmin) if fmax > fmin else f


# ---------------------------------------------------------------- bigrades
def alpha_complex(points):
    """Simplices (sorted vertex tuples) and alpha filtration values (squared radii)."""
    st = gd.AlphaComplex(points=points).create_simplex_tree()
    simplices, alpha2 = [], []
    for s, filt in st.get_filtration():
        simplices.append(tuple(sorted(s)))
        alpha2.append(filt)
    return simplices, np.asarray(alpha2, dtype=float)

def lower_star(simplices, f):
    return np.array([max(f[v] for v in s) for s in simplices], dtype=float)

def synthetic_bigrade(points):
    cod = minmax(compute_codensity(points, K_NEIGHBORS))
    ecc = minmax(compute_eccentricity(points))
    simplices, _ = alpha_complex(points)
    return simplices, lower_star(simplices, cod), lower_star(simplices, ecc)

def attractor_bigrade(points):
    ecc = minmax(compute_eccentricity(points))
    simplices, alpha2 = alpha_complex(points)
    f1 = np.minimum(np.sqrt(np.maximum(alpha2, 0.0)), ALPHA_CLIP) / ALPHA_CLIP
    return simplices, f1, lower_star(simplices, ecc)


# ------------------------------------------------------------- Hera format
def write_phat_like(path, simplices, f1, f2):
    """Write a 1-critical bifiltration as `bifiltration_phat_like`.

    Simplices are written by increasing dimension, so every face precedes its
    cofaces; each line is `dim x y boundary`, boundary = indices of the facets.
    Raises if some face has a larger critical value than its coface.
    """
    old_index = {s: i for i, s in enumerate(simplices)}
    order = sorted(range(len(simplices)), key=lambda i: (len(simplices[i]), simplices[i]))
    new_index = {simplices[i]: k for k, i in enumerate(order)}
    lines = ["bifiltration_phat_like", str(len(order))]
    for i in order:
        s = simplices[i]
        x = format(float(f1[i]), ".17g")
        y = format(float(f2[i]), ".17g")
        if len(s) == 1:
            lines.append(f"0 {x} {y}")
            continue
        facets = [s[:j] + s[j + 1:] for j in range(len(s))]
        for fc in facets:
            k = old_index[fc]
            if f1[k] > f1[i] or f2[k] > f2[i]:
                raise ValueError(f"{path}: face {fc} enters after its coface {s}")
        lines.append(f"{len(s) - 1} {x} {y} " + " ".join(str(new_index[fc]) for fc in facets))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ pairs
def choose_pairs(rng):
    """Pairs of sample indices; sample i has class i // N_EX."""
    by_class = [np.arange(c * N_EX, (c + 1) * N_EX) for c in range(N_CLASSES)]
    seen, within, between = set(), [], []
    while len(within) < N_PAIRS_WITHIN:
        c = int(rng.integers(N_CLASSES))
        i, j = sorted(int(v) for v in rng.choice(by_class[c], 2, replace=False))
        if (i, j) not in seen:
            seen.add((i, j)); within.append((i, j, "within"))
    while len(between) < N_PAIRS_BETWEEN:
        c1, c2 = rng.choice(N_CLASSES, 2, replace=False)
        i = int(rng.choice(by_class[c1])); j = int(rng.choice(by_class[c2]))
        i, j = min(i, j), max(i, j)
        if (i, j) not in seen:
            seen.add((i, j)); between.append((i, j, "between"))
    pairs = within + between
    perm = rng.permutation(len(pairs))
    return [pairs[k] for k in perm]


def write_pairs(path, pairs, folder):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "i", "j", "class_i", "class_j", "type", "file_i", "file_j"])
        for pid, (i, j, kind) in enumerate(pairs):
            w.writerow([pid, i, j, i // N_EX, j // N_EX, kind,
                        os.path.join(folder, f"s{i:03d}.bif"),
                        os.path.join(folder, f"s{j:03d}.bif")])


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_cost")
    args = ap.parse_args()

    rng_pairs = np.random.default_rng(SEED_PAIRS)
    pairs_synth = choose_pairs(rng_pairs)
    pairs_attr = choose_pairs(rng_pairs)

    # synthetic: the global RNG is sequential, so all samples are drawn in order
    folder = os.path.join(args.out, "synthetic")
    os.makedirs(folder, exist_ok=True)
    needed = sorted({k for i, j, _ in pairs_synth for k in (i, j)})
    np.random.seed(SEED_SYNTH_DATA)
    data = []
    for gen in synthetic_generators:
        for _ in range(N_EX):
            data.append(gen(N_PTS, noise=SIGMA_SYNTH))
    for k in needed:
        simplices, f1, f2 = synthetic_bigrade(data[k])
        write_phat_like(os.path.join(folder, f"s{k:03d}.bif"), simplices, f1, f2)
    write_pairs(os.path.join(args.out, "pairs_synthetic.csv"), pairs_synth, folder)
    print(f"synthetic: {len(needed)} bifiltrations, {len(pairs_synth)} pairs")

    # attractors: one seed per sample, so only the needed samples are generated
    folder = os.path.join(args.out, "attractors")
    os.makedirs(folder, exist_ok=True)
    needed = sorted({k for i, j, _ in pairs_attr for k in (i, j)})
    for k in needed:
        c, j = divmod(k, N_EX)
        pts = generate_attractor(c, n_pts=N_PTS, noise=SIGMA_ATTR, seed=42 + c * 1000 + j)
        simplices, f1, f2 = attractor_bigrade(pts)
        write_phat_like(os.path.join(folder, f"s{k:03d}.bif"), simplices, f1, f2)
    write_pairs(os.path.join(args.out, "pairs_attractors.csv"), pairs_attr, folder)
    print(f"attractors: {len(needed)} bifiltrations, {len(pairs_attr)} pairs")


if __name__ == "__main__":
    main()
