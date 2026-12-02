#!/usr/bin/env python3
"""
Section 7.3, step 1: classes, contours, bifiltration files and pairs.

Dataset: MPEG-7 CE-Shape-1 Part B (Latecki, Lakaemper, Eckhardt, CVPR 2000),
1400 binary silhouettes in 70 classes of 20 images (mpeg7shapeB.tar.gz).

  1. Contour. For every image the foreground is the set of pixels whose grey
     value differs by more than 64 from the most frequent value on the image
     border. Its boundary is traced with marching squares at level 1/2
     (contourpy) and the contour is the closed curve enclosing the largest
     area. Coordinates: x = column, y = -row; the contour is translated and
     scaled so that its bounding box starts at (0, 0) and its larger side is 1.
  2. Classes. The Modified Hausdorff Distance (MHD, Dubuisson and Jain 1994)
     between two contours is computed on 100 points equally spaced in arc
     length. For classes c, c':
       W(c)     = mean MHD over the 190 pairs of distinct images of c,
       B(c, c') = mean MHD over the 400 pairs (image of c, image of c').
     Class c is admissible if W(c) < B(c, c') for every c' != c. Among the
     admissible classes, 10 are chosen by farthest-point (maxmin) selection on
     B: the first one at random (seed 0), then each time the class whose
     smallest B to the classes already chosen is largest.
  3. Bifiltration. Every contour of the chosen classes is resampled with
     ceil(length / h) points equally spaced in arc length, h = 0.01, so that
     consecutive points are at distance at most h. The closed polygon is a
     cycle graph with the 1-critical bifiltration given by the coordinates:
     every vertex has (x, y), every edge the componentwise maximum of its
     endpoints. It is written in Hera's bifiltration_phat_like format and
     read back.
  4. Pairs: all the unordered pairs of distinct shapes.

Shapes are numbered class by class (classes in alphabetical order), image 1
to 20 within each class: shape s = 20 c + image - 1.

Output (in --out, which must be new or empty):
  bif/sSSS.bif   the 200 bifiltrations
  shapes.csv     shape, class, name, image, vertices, file
  pairs.csv      pair_id, i, j, class_i, class_j, file_i, file_j

Usage (from this folder):
  python make_bifiltrations.py --archive mpeg7shapeB.tar.gz --out data_retrieval
"""
import argparse
import csv
import io
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import contourpy
from PIL import Image

N_IMAGES = 20
N_CLASSES = 10
N_MHD = 100
H = 0.01
SEED = 0


def read_archive(path):
    """{class: {image number: bytes}} for the files named class-number."""
    data = defaultdict(dict)
    with tarfile.open(path, "r:*") as tf:
        for m in tf:
            g = re.match(r"^(.*)-(\d+)$", Path(m.name).stem)
            if m.isfile() and g and "/._" not in m.name:
                data[g.group(1).lower()][int(g.group(2))] = tf.extractfile(m).read()
    return data


def contour(raw):
    """Outer contour, closed, first point not repeated, normalised."""
    a = np.asarray(Image.open(io.BytesIO(raw)).convert("L"))
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = Counter(border.tolist()).most_common(1)[0][0]
    mask = np.abs(a.astype(int) - int(bg)) > 64
    lines = contourpy.contour_generator(z=np.pad(mask.astype(float), 1)).lines(0.5)
    curves = [np.column_stack([L[:, 0] - 1, -(L[:, 1] - 1)]) for L in map(np.asarray, lines) if len(L) >= 4]
    C = max(curves, key=lambda C: abs(np.dot(C[:, 0], np.roll(C[:, 1], -1)) - np.dot(C[:, 1], np.roll(C[:, 0], -1))))
    if np.array_equal(C[0], C[-1]):
        C = C[:-1]
    lo = C.min(axis=0)
    return (C - lo) / (C.max(axis=0) - lo).max()


def resample_closed(C, n):
    """n points equally spaced in arc length along the closed polygon C."""
    P = np.vstack([C, C[:1]])
    s = np.concatenate([[0.0], np.cumsum(np.sqrt((np.diff(P, axis=0) ** 2).sum(axis=1)))])
    u = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])]), float(s[-1])


def mhd_mean(A, B):
    """Mean MHD over all the pairs (contour of A, contour of B); A, B: (images, N_MHD, 2)."""
    D = np.sqrt(((A[:, None, :, None, :] - B[None, :, None, :, :]) ** 2).sum(axis=-1))
    return np.maximum(D.min(axis=3).mean(axis=2), D.min(axis=2).mean(axis=2))


def choose_classes(C, names):
    """Admissible classes and the 10 chosen ones (indices into names), with W and B."""
    S = np.stack([np.stack([resample_closed(C[(c, i)], N_MHD)[0] for i in range(1, N_IMAGES + 1)])
                  for c in names])
    m = len(names)
    B = np.zeros((m, m))
    for a in range(m):
        for b in range(a, m):
            blk = mhd_mean(S[a], S[b])
            B[a, b] = B[b, a] = blk[~np.eye(N_IMAGES, dtype=bool)].mean() if a == b else blk.mean()
    W = np.diag(B).copy()
    admissible = [a for a in range(m) if all(W[a] < B[a, b] for b in range(m) if b != a)]
    if len(admissible) < N_CLASSES:
        sys.exit(f"only {len(admissible)} admissible classes")
    chosen = [admissible[int(np.random.default_rng(SEED).integers(len(admissible)))]]
    while len(chosen) < N_CLASSES:
        cand = [a for a in admissible if a not in chosen]
        chosen.append(max(cand, key=lambda a: (min(B[a, b] for b in chosen), -a)))
    return admissible, sorted(chosen)


def write_cycle_bif(path, Q):
    n = len(Q)
    lines = ["bifiltration_phat_like", str(2 * n)]
    lines += ["0 %r %r" % (float(x), float(y)) for x, y in Q]
    for i in range(n):
        j = (i + 1) % n
        lines.append("1 %r %r %d %d" % (float(max(Q[i, 0], Q[j, 0])), float(max(Q[i, 1], Q[j, 1])),
                                        min(i, j), max(i, j)))
    Path(path).write_text("\n".join(lines) + "\n")


def check_cycle_bif(path, Q):
    lines = [ln.split() for ln in Path(path).read_text().splitlines()]
    n = len(Q)
    if lines[0] != ["bifiltration_phat_like"] or int(lines[1][0]) != 2 * n or len(lines) != 2 * n + 2:
        return False
    V = np.array([[float(t[1]), float(t[2])] for t in lines[2:2 + n]])
    if not (all(t[0] == "0" for t in lines[2:2 + n]) and np.array_equal(V, Q)):
        return False
    edges = set()
    for t in lines[2 + n:]:
        a, b = int(t[3]), int(t[4])
        if t[0] != "1" or not np.array_equal([float(t[1]), float(t[2])], np.maximum(V[a], V[b])):
            return False
        edges.add((a, b))
    return edges == {(min(i, (i + 1) % n), max(i, (i + 1) % n)) for i in range(n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True, help="mpeg7shapeB.tar.gz")
    ap.add_argument("--out", default="data_retrieval")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")

    data = read_archive(args.archive)
    names = sorted(c for c, d in data.items() if sorted(d) == list(range(1, N_IMAGES + 1)))
    print(f"classes with images 1..{N_IMAGES}: {len(names)}", flush=True)
    C = {(c, i): contour(data[c][i]) for c in names for i in range(1, N_IMAGES + 1)}

    print("MHD between classes (a few minutes)", flush=True)
    admissible, chosen = choose_classes(C, names)
    classes = [names[a] for a in chosen]
    print(f"admissible classes: {len(admissible)}; chosen: {', '.join(classes)}", flush=True)

    (out / "bif").mkdir(parents=True, exist_ok=True)
    shapes = []
    for c, name in enumerate(classes):
        for i in range(1, N_IMAGES + 1):
            length = resample_closed(C[(name, i)], len(C[(name, i)]))[1]
            Q, _ = resample_closed(C[(name, i)], int(np.ceil(length / H)))
            path = out / "bif" / ("s%03d.bif" % len(shapes))
            write_cycle_bif(path, Q)
            if not check_cycle_bif(path, Q):
                sys.exit(f"read-back check failed for {path}")
            shapes.append({"shape": len(shapes), "class": c, "name": name, "image": i, "vertices": len(Q),
                           "file": str(path)})
    with open(out / "shapes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(shapes[0]))
        w.writeheader()
        w.writerows(shapes)
    with open(out / "pairs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "i", "j", "class_i", "class_j", "file_i", "file_j"])
        pid = 0
        for a in range(len(shapes)):
            for b in range(a + 1, len(shapes)):
                w.writerow([pid, a, b, shapes[a]["class"], shapes[b]["class"], shapes[a]["file"], shapes[b]["file"]])
                pid += 1
    nv = [s["vertices"] for s in shapes]
    print(f"{len(shapes)} bifiltrations written and read back, vertices from {min(nv)} to {max(nv)}; "
          f"{pid} pairs; output in {out}")


if __name__ == "__main__":
    main()
