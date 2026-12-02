#!/bin/bash
# Section 7.1, step 1 as an OAR job (Grid'5000): generates data_cost/.
# Submit from cost_experiment/:   oarsub -S ./oar/prepare.sh
# Edit the queue, the conda installation and the environment name below.
#OAR -n cmd_cost_prepare
#OAR -q abaca
#OAR -l host=1/core=4,walltime=1:00:00
#OAR -O prepare_%jobid%.out
#OAR -E prepare_%jobid%.err

CONDA_SH=$HOME/miniconda3/etc/profile.d/conda.sh
CONDA_ENV=cmd

source "$CONDA_SH"
conda activate "$CONDA_ENV"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}

python make_bifiltrations.py --out data_cost
