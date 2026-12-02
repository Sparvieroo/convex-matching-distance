# The Convex Matching Distance in Multiparameter Persistence: code and results

Code and results of the experiments of Section 7 of

> F. Conti, P. Frosini, U. Fugacci, E. Mosig García, N. Quercioli, S. Scaramuccia, F. Tombari,
> *The Convex Matching Distance in Multiparameter Persistence*, arXiv:2512.02944.

Section, equation, figure and table numbers below refer to the paper.

## Contents

| Folder | Paper | What it does |
|---|---|---|
| `cost_experiment/` | Section 7.1, Figure 9 | Approximates the convex matching distance (CMD) with the subdivision procedure and the matching distance (MD) with the algorithm of Kerber and Nigmetov in Hera, at the same relative precision, on synthetic shapes and chaotic attractors. |
| `special_set_examples/` | Section 7.2, Figure 10, Table 1 | Compares the special values with the subdivision procedure on the family $\psi = a\varphi + (b,b)$ of Section 6.1. |
| `retrieval_classification/` | Section 7.3 | Compares CMD and MD in retrieval (bull's eye) and one-shot classification of the contours of MPEG-7 silhouettes. |
| `results/` | Figures 9 and 10, Section 7.3 | Raw results of Sections 7.1 and 7.3 and the figures and tables of the paper. |
| `third_party/` | | Snapshot of Hera used for the MD runs and the time-limit patch of Section 7.3 (see `third_party/README.md`). |

```
cost_experiment/
  make_bifiltrations.py   step 1: samples, pairs, bifiltration files
  run_md.py               step 2: MD with Hera
  run_cmd.py              step 3: CMD with the subdivision procedure
  run_chunk.py            steps 2 and 3 together, on one chunk of pairs (full run)
  make_cost_figures.py    step 4: Figure 9 and the numbers quoted in Section 7.1
  oar/                    job scripts for Grid'5000 (OAR scheduler)
special_set_examples/
  example_exact_vs_procedure.py   numbers of Section 7.2 and Table 1
  plot_tents.py                   Figure 10
retrieval_classification/
  make_bifiltrations.py   step 1: classes, contours, bifiltration files, pairs
  run_chunk.py            step 2: CMD and MD on one chunk of pairs
  make_results.py         step 3: table, figure and numbers of Section 7.3
  run_baselines.py        one-parameter baselines t = 0 and t = 1 of Section 7.3
  oar/                    job scripts for Grid'5000 (OAR scheduler)
results/
  all_results.csv         one row per (method, pair, degree, precision): 3200 rows
  cost_summary.csv        statistics behind Figure 9
  cost_table.tex          the same statistics as a LaTeX table
  cost_calls.pdf, .png    Figure 9
  tents.pdf               Figure 10
  retrieval_results.csv   Section 7.3, one row per (method, pair, degree): 79600 rows
  retrieval_baselines.csv baselines t = 0 and t = 1 of Section 7.3
  retrieval_table.tex     table of Section 7.3
  retrieval_examples.pdf  one contour of each class of Section 7.3
```

## Requirements

Python 3 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The runs of the paper used GUDHI 3.10.1. The persistence diagrams of the CMD are computed with GUDHI, the bottleneck distances with `gudhi.hera`.

Only the MD runs need Hera, compiled with the flag `MD_EXPERIMENTAL_TIMING`, which makes `matching_dist` print the number of evaluations. Hera requires a C++14 compiler, CMake, Boost and TBB. From the root of this repository:

```bash
unzip third_party/hera-master.zip
cd hera-master
mkdir build && cd build
cmake .. -DHERA_BUILD_EXAMPLES=ON -DCMAKE_CXX_FLAGS="-DMD_EXPERIMENTAL_TIMING"
make -j8 matching_dist
```

The executable is `hera-master/build/matching/matching_dist`, which is the default path used by `cost_experiment/run_chunk.py`.

## Section 7.1: CMD versus MD (Figure 9)

All commands run from `cost_experiment/`.

**Step 1: data.** Generates 40 samples per class for each dataset, with fixed seeds, draws 50 within-class and 50 between-class pairs per dataset, and writes the bifiltrations in Hera's `bifiltration_phat_like` format to `data_cost/`. CMD and MD read the same files.

```bash
python make_bifiltrations.py --out data_cost
```

**Steps 2 and 3: runs.** For each pair, homological degree $k\in\{0,1\}$ and relative precision $\varepsilon\in\{0.5,0.2,0.1,0.05\}$, `run_chunk.py` certifies the CMD and then the MD, on the same node and a single core, with a time limit of 30 minutes per MD run. In both methods one evaluation consists of two persistence diagrams and one bottleneck distance. The 200 pairs are split into chunks; the paper uses 100 chunks of 2 pairs, one job each:

```bash
bash oar/submit_full.sh          # on Grid'5000; edit queue and conda environment first
```

or, on any machine, one chunk at a time:

```bash
python run_chunk.py --chunk 0 --n-chunks 100
```

Each chunk writes `results/chunk_XXX.csv`; a chunk interrupted by the walltime can be resubmitted and resumes where it stopped. `run_cmd.py` and `run_md.py` run one method alone on all pairs, and with `--pilot N` on the first `N` pairs of each dataset.

In the paper, the CMD runs took 0.63 hours in total and the MD runs about 118 hours, counting each MD run not certified within the time limit at 30 minutes. The CMD is implemented in Python, the MD in C++ (Hera).

**Step 4: figure and numbers.** Merge the chunks and run the analysis:

```bash
awk 'FNR == 1 && NR != 1 {next} {print}' results/chunk_*.csv > ../results/all_results.csv
python make_cost_figures.py ../results/all_results.csv --out-dir ../results
```

On `results/all_results.csv` as provided, the script writes Figure 9 and prints the numbers of Section 7.1: 1535 MD runs certified out of 1600, 65 not certified, ratio of evaluations MD/CMD between 10.5 and 2506.9 with median 91.1, at most 123 CMD evaluations per run, total time 117.7 h for MD and 0.63 h for CMD.

Columns of `all_results.csv`: `method` (cmd or md), `dataset`, `pair_id`, `type` (within or between), `dim` (homological degree), `eps`, `n_calls` (number of evaluations), `distance` (certified lower bound $\ell$), `actual_error` (relative error certified at the end of the run), `actual_max_depth` (number of subdivision levels), `time_ms`, `guaranteed` (1 if the relative precision is certified), `status` (ok or timeout), `host` (Grid'5000 node).

## Section 7.3: retrieval and classification

All commands run from `retrieval_classification/`.

**Data.** MPEG-7 CE-Shape-1 Part B (Latecki, Lakämper, Eckhardt, CVPR 2000): 1400 binary silhouettes in 70 classes of 20 images, archive `mpeg7shapeB.tar.gz` from http://www.cis.temple.edu/~latecki/TestData/mpeg7shapeB.tar.gz, to be placed in this folder.

**Step 1: classes and bifiltrations.** The outer contour of every silhouette is traced with marching squares and scaled so that its bounding box starts at $(0,0)$ with larger side $1$. A class is admissible if the mean Modified Hausdorff Distance (MHD) between its own contours is smaller than the mean MHD to the contours of every other class; 10 admissible classes are chosen by farthest-point (maxmin) selection on the mean MHD between classes, starting from a class drawn with seed 0. Every contour of the chosen classes is resampled with consecutive points at distance at most $h=0.01$ and written to `data_retrieval/` as a cycle graph with the 1-critical bifiltration given by the coordinates $(x,y)$. All the $\binom{200}{2}=19900$ pairs of shapes are compared.

```bash
python make_bifiltrations.py --archive mpeg7shapeB.tar.gz --out data_retrieval
```

On Grid'5000 the same command runs on a node with `oarsub -S ./oar/prepare.sh`.

**Step 2: runs.** For each pair and homological degree $k\in\{0,1\}$, `run_chunk.py` certifies the CMD with the procedure of Section 7.1 (`cost_experiment/run_cmd.py`) and the MD with Hera, both at relative precision $\varepsilon=0.1$. Hera is built as above after applying the time-limit patch; each MD run stops after 5 minutes and returns its current lower bound, flagged as not certified. From the root of this repository, before the `cmake` command above:

```bash
cd hera-master && patch -p1 < ../third_party/hera_time_limit.patch
```

Then, from `retrieval_classification/`:

```bash
bash oar/submit_full.sh          # on Grid'5000, 100 jobs; edit queue, conda environment and Hera path first
```

or, on any machine, one chunk at a time:

```bash
python run_chunk.py --chunk 0 --n-chunks 100
```

Each chunk writes `results/chunk_XXX.csv` and resumes where it stopped if resubmitted.

**Step 3: table, figure and numbers.**

```bash
awk 'FNR == 1 && NR != 1 {next} {print}' results/chunk_*.csv > ../results/retrieval_results.csv
python make_results.py ../results/retrieval_results.csv --data data_retrieval --out-dir ../results
```

For each method and degree, the script computes the bull's eye score (for every shape, the shapes of its class among the 40 closest, itself included, over $20\times200$) and the accuracy of 10 one-shot runs (one training and one test image per class, the same image numbers for all classes), writes the table and the figure of Section 7.3 and prints the numbers quoted in the text.

Columns of `retrieval_results.csv`: `method` (cmd or md), `pair_id`, `i` and `j` (shapes, $s = 20c + \text{image} - 1$), `class_i` and `class_j`, `dim`, `n_calls`, `distance` (certified lower bound $\ell$), `actual_error`, `actual_max_depth`, `time_ms`, `guaranteed`, `status` (ok, time_limit for MD runs stopped after 5 minutes, zero_lower_bound as in Section 7.1), `host`.

## Section 7.2: special values (Figure 10, Table 1)

All commands run from `special_set_examples/` and take a few seconds; they need only NumPy and Matplotlib.

```bash
python example_exact_vs_procedure.py --a 11/10 --b 3/20                           # "Exact computation"
python example_exact_vs_procedure.py --a 6/5 --b 43/250                           # "Where the distance is attained"
python example_exact_vs_procedure.py --a 6/5 --b 43/250 --widths 0.1,0.05,0.01    # "Enclosing the special set", Table 1
python example_exact_vs_procedure.py --a 3 --b 1                                  # special set (17) of Section 6.1
python plot_tents.py --a 6/5 --b 43/250 --eps 0.05 --steps 4,5,6 --L 0.5 --out tents.pdf   # Figure 10
```

Figure 10 uses the illustrative constant $L=0.5$ instead of $(1+a)\sqrt2$, so it is not to scale, as stated in its caption.

## Citation

See `CITATION.cff`.

## License

The code of this repository is released under the MIT License (`LICENSE`). Hera in `third_party/` keeps its own license, GPLv3 (see `third_party/README.md`).
